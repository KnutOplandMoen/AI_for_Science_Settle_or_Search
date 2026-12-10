"""OpenRouter client: one stateless chat-completion call, its price, and a spending guard.

Three outcomes of a call are kept strictly apart, so that an outage can never be recorded as
the model's behaviour:

    transient failure   rate limit (429), server error (5xx), timeout, connection error, a
                        response without choices, with an error in place of a message, with
                        `finish_reason` "error" (the provider gave up on the call), or with
                        content that is not text (text may come as a string or as a list of
                        text parts; anything else cannot be read as a reply).
                        Waited out and retried; never handed to the caller as a reply. If
                        such a response reports tokens or a cost, whatever its status,
                        the caller is told (`Failure`), so that the spending is recorded.
                        The same holds when a request was sent and its response never
                        arrived (read timeout, broken connection) or arrived with status
                        200 and a body that is not JSON: the provider may have served and
                        billed it, at a cost nobody reported.
    fatal failure       bad key (401), no credit (402), forbidden (403), unknown model or no
                        endpoint with the requested settings (404), any other refusal of the
                        request itself. Raises `FatalAPIError`; the run stops.
    model reply         whatever the model returned, including refusals, replies stopped by
                        a content filter (`finish_reason` "content_filter"), truncated text
                        and nonsense. Handed back as a `Reply`; it is data.

A reply can still show that the call was not served as asked: by another provider or model,
or with reasoning although reasoning was switched off. `check_reply` raises `FatalAPIError`
for those; the runner calls it after the call has been logged, so that every paid call is on
record.

Spending is counted from what the API reports for each call (`usage.cost`). A response that
reports no positive cost cannot be counted: `Reply.cost_known` is then false (for a failure,
`Failure.cost` is None), and the runner books the amount it had reserved for the call.

The request (`request_body`) is one user message with two text blocks, the fixed part of the
prompt first. There is no system message and there are no tools: the logged request is the
model's complete context.

The API key is read from the environment variable `Openrouter` and is never printed, logged
or stored. Requests carry no application or user identification. Of a response only the
fields listed in `scrub` are logged, and of a failure only its category (`Failure.why`), never
the text of an error message, which can name the key or the account.

A configuration can instead name a subscription backend (`backend = "claude-cli"` or
`"codex-cli"` in `models.toml`). Its calls go through the vendor's command-line program
(`pipeline.cli`) and come back as the same `Reply`, so everything downstream is unchanged;
they are not billed, and the program's response is logged as it records it (`pipeline.cli`).
Every configuration of the paper is of that kind; the OpenRouter path is not used by any of
them and needs no key unless a configuration of `backend = "openrouter"` is added.
"""
from __future__ import annotations

import datetime
import email.utils
import hashlib
import math
import os
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import httpx

from .plan import Model

URL = "https://openrouter.ai/api/v1"
KEY_VARIABLE = "Openrouter"
CHARS_PER_TOKEN = 2.5  # rough size of a token in prompts that are mostly numbers; estimates only
MAX_BACKOFF_S = 300.0
TIMEOUT_S = 120.0  # longest wait for the response of a call without reasoning
REASONING_TIMEOUT_S = 900.0  # the same when the model thinks before it answers
COST_TOLERANCE = 1.5  # a call may cost this many times its list price before the run stops
REASONING_OFF_FORMS = {"effort-none": {"effort": "none"}, "disabled": {"enabled": False}}


class FatalAPIError(RuntimeError):
    """The run must stop: continuing would waste money or corrupt the data."""


class BudgetExceeded(FatalAPIError):
    """The next call could take the arm above its budget."""


class GaveUp(RuntimeError):
    """Transient failures outlasted the patience limit. The run can be resumed later."""


# --------------------------------------------------------------------------------------
# Key
# --------------------------------------------------------------------------------------


def _user_environment(name: str) -> str | None:
    """A user environment variable from the Windows registry.

    A variable set after the current shell started is in the registry but not in the
    process environment.
    """
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return str(winreg.QueryValueEx(key, name)[0])
    except OSError:
        return None


def api_key() -> str:
    """The OpenRouter key from the environment variable `Openrouter`."""
    key = os.environ.get(KEY_VARIABLE)
    if not key and os.name == "nt":
        key = _user_environment(KEY_VARIABLE)
    if not key or not key.strip():
        raise FatalAPIError(f"environment variable {KEY_VARIABLE!r} is not set")
    return key.strip()


# --------------------------------------------------------------------------------------
# Request
# --------------------------------------------------------------------------------------


def request_body(model: Model, prefix: str, state: str, context: str = "") -> dict:
    """The complete request for one call of a configuration.

    `prefix` is the fixed part of the prompt and `state` the part that changes; they are sent
    as two text blocks of one user message, so that the provider can cache the first.
    `context`, if not empty, is a third block between them: text that is fixed for a round
    but not for the participant (the record of earlier grids of a memory arm). It is cached
    like the prefix. The model reads the blocks as one text, in this order.

    A configuration with a subscription backend gets the same message in the form its
    command-line program is given (`pipeline.cli.request_body`).
    """
    if model.subscription:
        from . import cli

        return cli.request_body(model, prefix, state, context)
    first: dict = {"type": "text", "text": prefix}
    if model.cache == "marker":
        first["cache_control"] = {"type": "ephemeral"}
    content = [first]
    if context:
        middle: dict = {"type": "text", "text": context}
        if model.cache == "marker":
            middle["cache_control"] = {"type": "ephemeral"}
        content.append(middle)
    content.append({"type": "text", "text": state})
    reasoning = {"effort": model.reasoning} if model.reasons else REASONING_OFF_FORMS[model.reasoning_off]
    body: dict = {
        "model": model.slug,
        "messages": [{"role": "user", "content": content}],
        "provider": {"order": [model.provider], "allow_fallbacks": False, "require_parameters": True},
        "reasoning": dict(reasoning),
        "max_tokens": model.max_tokens,
        "usage": {"include": True},
    }
    if model.cache_key:
        body["prompt_cache_key"] = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]
    body.update(model.sampling)
    return body


def request_settings(model: Model) -> dict:
    """Everything of a request that does not depend on the prompt (the body without messages)."""
    body = request_body(model, "", "")
    del body["messages"]
    body.pop("prompt_cache_key", None)
    body["cache"] = model.cache
    body["cache_key"] = model.cache_key
    return body


# --------------------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------------------


class Budget:
    """Spending guard of one arm, shared by all threads of a run.

    Before a call an amount is reserved for it; after it the reserved amount is released
    and the cost reported by the API is booked. A reservation is refused when
    `spent + reserved + amount` would exceed the cap, so parallel calls stay within the cap
    as long as no call costs more than was reserved for it. The budget does not know what a
    call can cost: the caller reserves an upper bound (`pipeline.run.reservation`) and stops
    the run if a call ever costs more than its reservation or if `overdrawn` says that the
    cap was passed.

    A budget can have a `parent` (the project's budget, shared by all arms of a process):
    every reservation and booking is then made in both, and either can refuse.
    """

    def __init__(self, cap: float, spent: float = 0.0, parent: Budget | None = None,
                 label: str = "budget") -> None:
        self.cap = float(cap)
        self.spent = float(spent)
        self.reserved = 0.0
        self.parent = parent
        self.label = label
        self._lock = threading.Lock()

    def reserve(self, amount: float) -> None:
        if self.parent is not None:
            self.parent.reserve(amount)
        with self._lock:
            refused = self.spent + self.reserved + amount > self.cap + 1e-12
            if not refused:
                self.reserved += amount
        if refused:
            if self.parent is not None:
                self.parent.commit(amount, 0.0)
            raise BudgetExceeded(
                f"{self.label} reached: ${self.spent:.4f} spent and ${self.reserved:.4f} reserved "
                f"of ${self.cap:.2f}; the next call may cost ${amount:.4f}")

    def commit(self, reserved: float, cost: float) -> None:
        """Release a reservation and book what the call cost (0 if it never happened)."""
        with self._lock:
            self.reserved -= reserved
            self.spent += cost
        if self.parent is not None:
            self.parent.commit(reserved, cost)

    @property
    def remaining(self) -> float:
        with self._lock:
            return self.cap - self.spent - self.reserved

    def overdrawn(self) -> str | None:
        """A sentence saying which cap has been passed by what was booked (this budget's or
        its parent's), or None if none has."""
        with self._lock:
            over = self.spent > self.cap + 1e-9
            said = f"{self.label} passed: ${self.spent:.4f} spent of ${self.cap:.2f}"
        if over:
            return said
        return self.parent.overdrawn() if self.parent is not None else None


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reply:
    """A model reply with the accounting the API reported for it."""

    text: str
    raw: dict  # the response body as received
    provider: str
    model: str  # the model the API says it used
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int  # part of the prompt read from the provider's cache
    output_tokens: int  # reasoning included
    reasoning_tokens: int
    reasoning_text: bool  # the message carries reasoning text
    cost: float  # dollars, as billed; 0 if the response reports none
    seconds: float
    retries: tuple[str, ...] = field(default=())  # transient failures before this reply
    tool_use: bool = False  # the reply called a tool (possible only where tools cannot be removed)
    stop: str | None = None  # a reason to stop the run after this reply is logged (usage cap)

    @property
    def cost_known(self) -> bool:
        """True if the response reports a positive cost. Every call sends a prompt, so a
        response without usage, without a cost or with a cost of zero has not said what the
        call cost."""
        return self.cost > 0


@dataclass(frozen=True)
class Failure:
    """A request that did not end in a model reply."""

    why: str  # a fixed category, e.g. "HTTP 503"; never text from the response
    raw: dict  # the response body as received; empty if none arrived or it was not JSON
    cost: float | None  # dollars the response reports (0: nothing billed as far as known);
    # None: billed, or possibly billed, at a cost nobody reported


def _json(response: httpx.Response) -> dict | None:
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _error_message(response: httpx.Response) -> str:
    error = (_json(response) or {}).get("error")
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])[:300]
    return response.text[:300]


def _retry_after(value: str | None) -> float | None:
    """Seconds to wait as a `Retry-After` header asks: a number of seconds or an HTTP date.
    None if the header is absent, unreadable or not in the future; never above the longest
    backoff."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=datetime.timezone.utc)
        seconds = (when - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return min(seconds, MAX_BACKOFF_S)


def timeout_for(model: Model) -> float:
    """Seconds to wait for a response: longer when the configuration reasons, because the
    response then arrives only after the thinking, and giving up on a call that is still
    being served pays for it without getting the reply."""
    return REASONING_TIMEOUT_S if model.reasons else TIMEOUT_S


# Transport errors after which the request has reached the provider and may have been served.
_SENT = (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError)


def _backoff(attempt: int) -> float:
    """Exponential backoff with full jitter: uniform on [0, min(300, 2 * 2^attempt)] seconds."""
    return random.uniform(0.0, min(MAX_BACKOFF_S, 2.0 * 2.0**attempt))


def _not_a_reply(data: dict | None) -> str | None:
    """Why a 200 response is not a model reply, or None if it is one."""
    if not data or data.get("error") or not data.get("choices"):
        return "HTTP 200 without a model message"
    choice = data["choices"][0]
    if not isinstance(choice, dict) or choice.get("error") or not isinstance(choice.get("message"), dict):
        return "HTTP 200 without a model message"
    if choice.get("finish_reason") == "error" or choice.get("native_finish_reason") == "error":
        return "HTTP 200 with finish_reason error"
    if content_text(choice["message"].get("content")) is None:
        return "HTTP 200 with content that is not text"
    return None


def content_text(content: object) -> str | None:
    """The text of a message's `content`: the string itself; for a list of text parts
    (`[{"type": "text", "text": ...}, ...]`, as some providers send it) the parts joined; an
    empty string for no content at all. None for anything else: content that is not text
    cannot be read as a reply and is not taken for one."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type") in ("text", "output_text") and isinstance(part.get("text"), str)
            for part in content):
        return "".join(part["text"] for part in content)
    return None


def _number(value: object) -> float:
    """A usage field as a number; 0 if it is absent or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(value)


def _billed(data: dict | None) -> float | None:
    """What a response that is not a reply was billed: the cost it reports, 0 if it reports
    neither cost nor tokens, None if it reports tokens without a positive cost."""
    usage = (data or {}).get("usage")
    if not isinstance(usage, dict):
        return 0.0
    cost = _number(usage.get("cost"))
    if cost > 0:
        return cost
    tokens = _number(usage.get("prompt_tokens")) + _number(usage.get("completion_tokens"))
    return None if tokens > 0 else 0.0


def read_reply(data: dict, seconds: float = 0.0, retries: Sequence[str] = ()) -> Reply:
    """The reply in a response body (as received, or as logged without account-bound fields).

    Nothing in the body can make this fail: a part that is absent or of the wrong type reads
    as empty text or as zero.
    """

    def table(value: object) -> dict:
        return value if isinstance(value, dict) else {}

    choices = data.get("choices")
    choice = table(choices[0]) if isinstance(choices, list) and choices else {}
    message = table(choice.get("message"))
    usage = table(data.get("usage"))
    return Reply(
        text=content_text(message.get("content")) or "",
        raw=data,
        provider=str(data.get("provider") or ""),
        model=str(data.get("model") or ""),
        finish_reason=str(choice.get("finish_reason")),
        prompt_tokens=int(_number(usage.get("prompt_tokens"))),
        cached_tokens=int(_number(table(usage.get("prompt_tokens_details")).get("cached_tokens"))),
        output_tokens=int(_number(usage.get("completion_tokens"))),
        reasoning_tokens=int(_number(table(usage.get("completion_tokens_details")).get("reasoning_tokens"))),
        reasoning_text=bool(message.get("reasoning") or message.get("reasoning_details")),
        cost=_number(usage.get("cost")),
        seconds=seconds,
        retries=tuple(retries),
    )


class Client:
    """Sends requests to OpenRouter and sorts what comes back into the three outcomes."""

    def __init__(self, key: str | None = None, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep, patience_s: float = 3600.0,
                 timeout_s: float = TIMEOUT_S) -> None:
        """`transport` and `sleep` are replaced in tests; `patience_s` is the longest total
        wait on transient failures of one call before `GaveUp`; `timeout_s` applies to calls
        that give no timeout of their own."""
        self._headers = {"Authorization": f"Bearer {key or api_key()}"}
        self._http = httpx.Client(timeout=timeout_s, transport=transport)
        self._sleep = sleep
        self.patience_s = patience_s

    def complete(self, body: dict, on_failure: Callable[[Failure], None] | None = None,
                 timeout_s: float | None = None, on_send: Callable[[], None] | None = None) -> Reply:
        """One chat completion. Returns the model's reply, retrying transient failures.

        `on_send` is called before every request that is sent, and `on_failure` after every
        request that did not end in a reply, before the retry or the error: with the cost
        the failed response reports, 0 if nothing was billed as far as can be known, None if
        it was or may have been billed at a cost nobody reported (`Failure`). Between the two
        calls a request is in flight; the caller keeps the books. `timeout_s` is the longest
        wait for this call's response (`timeout_for`).
        """
        timeout = httpx.USE_CLIENT_DEFAULT if timeout_s is None else timeout_s
        on_send = on_send or (lambda: None)
        on_failure = on_failure or (lambda failure: None)
        retries: list[str] = []
        waited = 0.0
        while True:
            started = time.monotonic()
            wait: float | None = None
            on_send()
            try:
                response = self._http.post(f"{URL}/chat/completions", headers=self._headers, json=body,
                                           timeout=timeout)
            except httpx.TransportError as error:
                sent = isinstance(error, _SENT)
                why = f"transport: {type(error).__name__}" + (" after the request was sent" if sent else "")
                on_failure(Failure(why, {}, None if sent else 0.0))
            else:
                status = response.status_code
                data = _json(response)
                if status == 200 and data is None:
                    why = "HTTP 200 without a JSON body"  # served, and billed for all we know
                    on_failure(Failure(why, {}, None))
                elif status == 200:
                    why = _not_a_reply(data)
                    if why is None:
                        return read_reply(data, time.monotonic() - started, retries)
                    on_failure(Failure(why, data, _billed(data)))
                else:
                    why = f"HTTP {status}"
                    on_failure(Failure(why, data or {}, _billed(data)))
                    if not (status in (408, 429) or status >= 500):
                        raise FatalAPIError(f"HTTP {status}: {_error_message(response)}")
                    wait = _retry_after(response.headers.get("Retry-After"))
            wait = _backoff(len(retries)) if wait is None else wait
            retries.append(why)
            if waited + wait > self.patience_s:
                raise GaveUp(f"no usable response after {len(retries)} tries; last: {why}")
            waited += wait
            self._sleep(wait)


def client_for(model: Model):
    """The client that reaches a configuration: OpenRouter, or the vendor's program."""
    if model.subscription:
        from . import cli

        return cli.CLIClient(model.backend)
    return Client()


def _norm(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


# What a provider may append to the requested model id when it names the model it used: a
# date (`-20261001`, `-2026-10-01`), a short build number (`-0613`) or a version (`-v2`).
_MODEL_SUFFIX = re.compile(r"-(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8}|[0-9]{6}|[0-9]{3,4}|v[0-9]+(?:\.[0-9]+)*)")


def check_reply(model: Model, reply: Reply, provider_name: str) -> None:
    """Raise `FatalAPIError` if the reply was not served as the configuration asks.

    `provider_name` is the name of the pinned endpoint's provider in the catalogue
    (`catalogue_entry(...)["provider_name"]`); the response must name exactly that provider
    (letters and digits compared, case ignored). The model it names must be the requested id,
    alone or followed by a date, build number or version. An empty name is never accepted.
    A reply that called a tool is never accepted: a participant has no tools.
    """
    if reply.tool_use:
        raise FatalAPIError(f"{model.name}: the reply called a tool; a participant has no tools")
    if not _norm(provider_name) or _norm(reply.provider) != _norm(provider_name):
        raise FatalAPIError(f"{model.name}: served by {reply.provider!r}, expected {provider_name!r}")
    named, slug = reply.model.lower(), model.slug.lower()
    if not slug or not (named == slug or named.startswith(slug) and _MODEL_SUFFIX.fullmatch(named[len(slug):])):
        raise FatalAPIError(f"{model.name}: asked for {model.slug}, the response names {reply.model!r}")
    if not model.reasons and (reply.reasoning_tokens > 0 or reply.reasoning_text):
        raise FatalAPIError(f"{model.name}: the reply contains reasoning ({reply.reasoning_tokens} "
                            f"tokens) although reasoning is switched off")


# --------------------------------------------------------------------------------------
# Catalogue and prices
# --------------------------------------------------------------------------------------


def catalogue_entry(slug: str, provider: str, transport: httpx.BaseTransport | None = None) -> dict:
    """The public listing of the pinned endpoint of a model.

    Returns its prices in dollars per token (`pricing`: `prompt`, `completion`, and where the
    endpoint lists them `input_cache_read` and `input_cache_write`), quantisation, context
    length, output limit and the request parameters it supports. A model's headline price is
    that of its cheapest endpoint, which need not be the pinned one. No key is sent.
    """
    with httpx.Client(timeout=60.0, transport=transport) as http:
        try:
            response = http.get(f"{URL}/models/{slug}/endpoints")
        except httpx.TransportError as error:
            raise FatalAPIError(f"could not reach the catalogue: {type(error).__name__}") from error
    data = _json(response) if response.status_code == 200 else None
    endpoints = ((data or {}).get("data") or {}).get("endpoints")
    if not isinstance(endpoints, list):
        raise FatalAPIError(f"model {slug!r} is not in the OpenRouter catalogue (HTTP {response.status_code})")
    chosen = [e for e in endpoints if e.get("tag") == provider]
    chosen = chosen or [e for e in endpoints if _norm(str(e.get("provider_name"))) == _norm(provider)]
    if len(chosen) != 1:
        tags = ", ".join(str(e.get("tag")) for e in endpoints)
        raise FatalAPIError(f"{slug}: {len(chosen)} endpoints match provider {provider!r} (listed: {tags})")
    endpoint = chosen[0]
    pricing = {}
    for key, value in (endpoint.get("pricing") or {}).items():
        try:
            pricing[key] = float(value)
        except (TypeError, ValueError):
            continue
    if "prompt" not in pricing or "completion" not in pricing:
        raise FatalAPIError(f"{slug} at {provider}: the catalogue lists no token prices")
    return {
        "slug": slug,
        "provider": provider,
        "tag": endpoint.get("tag"),
        "provider_name": endpoint.get("provider_name"),
        "quantization": endpoint.get("quantization"),
        "context_length": endpoint.get("context_length"),
        "max_completion_tokens": endpoint.get("max_completion_tokens"),
        "supported_parameters": sorted(endpoint.get("supported_parameters") or []),
        "pricing": pricing,
    }


def settings_problems(model: Model, entry: dict) -> list[str]:
    """Where a configuration disagrees with what its endpoint accepts, as sentences."""
    supported = set(entry["supported_parameters"])
    problems = []
    for parameter, status in model.sampling_status.items():
        if status == "not-settable" and parameter in supported:
            problems.append(f"{parameter} is recorded as not settable, but the endpoint accepts it")
        if status in ("sent", "default") and parameter not in supported:
            problems.append(f"{parameter} is recorded as {status}, but the endpoint does not accept it")
    for parameter in ("max_tokens", *(["reasoning"] if model.reasons else [])):
        if parameter not in supported:
            problems.append(f"the endpoint does not accept {parameter}")
    return problems


def estimate_tokens(text: str) -> int:
    """A rough token count of a prompt text, for cost estimates before any call."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def list_price(entry: dict, prompt_tokens: int, output_tokens: int) -> float:
    """Upper bound on the price of a call: every prompt token at the dearer of the plain and
    the cache-writing price, every output token at the output price."""
    pricing = entry["pricing"]
    prompt_price = max(pricing["prompt"], pricing.get("input_cache_write", 0.0))
    return prompt_tokens * prompt_price + output_tokens * pricing["completion"]


def expected_price(entry: dict, model: Model, prefix_tokens: int, state_tokens: int,
                   output_tokens: int) -> float:
    """Expected price of a call after the first of a participant: the fixed part at the
    cache-reading price when the configuration caches it, the rest at the plain price."""
    pricing = entry["pricing"]
    cached = model.cache != "none" and "input_cache_read" in pricing
    prefix_price = pricing["input_cache_read"] if cached else pricing["prompt"]
    return (prefix_tokens * prefix_price + state_tokens * pricing["prompt"]
            + output_tokens * pricing["completion"])


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------


def scrub(response: dict) -> dict:
    """What is logged of a response body: the fields listed here and nothing else.

    A response is written into the repository's run folders, so only what the analysis and
    the verification need is kept, and whatever else a provider sends (ids of the generation,
    the request, the account or the organisation, fingerprints, annotations, encrypted
    reasoning, signatures) never reaches a file:

        model, provider    as named by the response (strings)
        created            a number
        choices[]          finish_reason, native_finish_reason; of the message: role, content
                           (a string, or text parts reduced to type and text), refusal,
                           reasoning (text), and of each reasoning item its type, text and
                           summary
        usage              its numbers, at any depth (token counts, cost, cost details)

    The model's own text is kept as written; it is the data.
    """

    def text(value: object) -> str | None:
        return value if isinstance(value, str) else None

    def numbers(value: object) -> object:
        if isinstance(value, dict):
            kept = {key: numbers(item) for key, item in value.items()}
            return {key: item for key, item in kept.items() if item is not None}
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    def parts(content: object) -> object:
        if isinstance(content, list):
            return [{key: part[key] for key in ("type", "text") if isinstance(part.get(key), str)}
                    for part in content if isinstance(part, dict)]
        return text(content)

    def message(value: object) -> dict:
        value = value if isinstance(value, dict) else {}
        kept = {"role": text(value.get("role")), "content": parts(value.get("content")),
                "refusal": text(value.get("refusal")), "reasoning": text(value.get("reasoning"))}
        if isinstance(value.get("reasoning_details"), list):
            kept["reasoning_details"] = [
                {key: item[key] for key in ("type", "text", "summary") if isinstance(item.get(key), str)}
                for item in value["reasoning_details"] if isinstance(item, dict)]
        return {key: item for key, item in kept.items() if item is not None or key == "content"}

    out: dict = {}
    for key in ("model", "provider"):
        if isinstance(response.get(key), str):
            out[key] = response[key]
    if isinstance(response.get("created"), (int, float)) and not isinstance(response.get("created"), bool):
        out["created"] = response["created"]
    if isinstance(response.get("choices"), list):
        out["choices"] = [
            {"finish_reason": text(choice.get("finish_reason")),
             "native_finish_reason": text(choice.get("native_finish_reason")), "message": message(choice.get("message"))}
            for choice in response["choices"] if isinstance(choice, dict)]
    if isinstance(response.get("usage"), dict):
        out["usage"] = numbers(response["usage"])
    return out
