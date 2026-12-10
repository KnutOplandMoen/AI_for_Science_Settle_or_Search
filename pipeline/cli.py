"""Subscription backends: the same stateless call, made through a vendor's command-line program.

    claude-cli   Claude Code in print mode (`claude -p`), on the account the program is logged
                 in with
    codex-cli    Codex in non-interactive mode (`codex exec`), on the ChatGPT account the
                 program is logged in with

A configuration selects one with `backend = "claude-cli"` or `"codex-cli"` in
`experiment/models.toml`; `slug` is then the vendor's own model id (`claude-sonnet-5-5`,
`gpt-6-luna`). Calls are covered by the subscription and are not billed, so their cost is
logged as 0 dollars; what the program reports as the list price of a call is kept as
`notional_cost` in the logged response. `CLIClient.complete` returns the same `llm.Reply` as
the OpenRouter client, and the runner, the guards, the logs, resume and verification work
unchanged.

What the model is sent. One call is one new process in an empty temporary folder, with the
prompt on standard input: the fixed part, the context if any, and the state, joined as they
are. The programs are agents for writing code and put text of their own around a prompt.
Everything that can be switched off is switched off (`claude_command`, `codex_command`):

    claude-cli   no tools, no system prompt of ours, no settings, memory files, skills or
                 plugins, a clean environment. What remains and cannot be removed: one system
                 line ("You are a Claude agent, built on Anthropic's Claude Agent SDK."), a
                 note with the e-mail address of the account, and a block with the temporary
                 folder, the operating system, the model's name and the date.
    codex-cli    our own instruction file in place of the agent instructions (one neutral
                 line, `INSTRUCTIONS`), no environment, permission, skill, plugin or
                 multi-agent text, code execution switched off, the sandbox read-only. What
                 remains: one line added by the service ("You are an AI assistant accessed via
                 an API.") and the definitions of a few tools that cannot be removed. A reply
                 that calls a tool is void (`Reply.tool_use`), never data.

`python -m pipeline.cli context <configuration>` shows exactly what a program would send for
a configuration, without calling a model: the program is pointed at a local server that
records the request and refuses it. Run it after every update of a program.

Reasoning. An effort (`low` .. `max`) lets the model decide how much to think, up to that
effort; the reasoning tokens of every call are logged, and they are the dose. Codex also
takes `reasoning = "none"` (`model_reasoning_effort = "none"`); a reply with reasoning tokens
is then void as for any backend. Claude Code has no such setting that holds: with
`CLAUDE_CODE_DISABLE_THINKING=1` the request carries no thinking parameter, and Haiku 5.5
and Sonnet 5.5 still reason on the prompts of this task (checked on 2026-12-03). A
`claude-cli` configuration therefore must name an effort; `low` is the least it offers.

Not controllable on this route: sampling parameters, prompt caching, and for Codex the output
limit and the name of the model that answered (the program does not report it).

Usage. A subscription has usage windows in place of a price. Claude Code reports them with
every call; the run stops (after the call is logged, to be resumed later) when the five-hour
window reaches `FIVE_HOUR_CAP` or the weekly window `SEVEN_DAY_CAP`, or when the account
starts to draw on paid extra usage. The environment variables `PIPELINE_FIVE_HOUR_CAP` and
`PIPELINE_SEVEN_DAY_CAP` override the two shares. Codex reports no usage with a call; a
refusal for a reached limit stops the run, and `python -m pipeline.cli usage codex-cli` reads
the meter.

Nothing account-bound is logged: no session ids, no folder paths, and e-mail addresses are
removed from every reply text before it is parsed or stored. Messages of the programs
themselves (failures that were tried again, notices) are logged without paths and ids too.

The programs run with their default login: variables that point them elsewhere
(`CLAUDE_CONFIG_DIR`, `CODEX_HOME`) are among the hidden ones. The model is shown the
temporary folder of the call; if that path contains a user name (Windows), set
`PIPELINE_WORK_DIR` to a neutral folder outside the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import llm
from .plan import CLI_BACKENDS, Model

ROOT = Path(__file__).resolve().parent.parent
PROVIDERS = {"claude-cli": "anthropic", "codex-cli": "openai"}
PROGRAMS = {"claude-cli": "claude", "codex-cli": "codex"}
BINARY_VARIABLES = {"claude-cli": "PIPELINE_CLAUDE_BIN", "codex-cli": "PIPELINE_CODEX_BIN"}
EXTENSIONS = {"claude-cli": "anthropic.claude-code-*/resources/native-binary/claude*",
              "codex-cli": "openai.chatgpt-*/bin/*/codex*"}
FIVE_HOUR_CAP = 0.70  # share of the five-hour usage window at which a run stops
SEVEN_DAY_CAP = 0.90  # share of the weekly usage window at which a run stops
TIMEOUT_S = 600.0  # one call
PATIENCE_S = 900.0  # total wait on transient failures of one call
INSTRUCTIONS = "You are a participant in a study.\n"
"""The whole instruction file given to Codex in place of its agent instructions. Codex needs
a file with some text; this line says no more than the first sentence of the task does."""

HIDDEN_VARIABLES = ("CLAUDE", "ANTHROPIC", "CODEX", "OPENAI", "VSCODE", "ELECTRON", "MCP_")
"""Environment variables whose names start like this are not passed on: a program started
from an editor or from another agent inherits settings that change what it sends."""

CODEX_OFF = ("apps", "plugins", "shell_tool", "skill_search", "tool_suggest", "image_generation",
             "view_image", "goals", "sleep_tool", "unified_exec", "browser_use", "computer_use", "hooks",
             "code_mode_host", "multi_agent", "collaboration_modes")
CODEX_SETTINGS = (
    "include_environment_context=false",
    "include_permissions_instructions=false",
    "include_apps_instructions=false",
    "include_collaboration_mode_instructions=false",
    "skills.bundled.enabled=false",
    "skills.include_instructions=false",
    "features.multi_agent_v2.usage_hint_enabled=false",
    'features.multi_agent_v2.root_agent_usage_hint_text=""',
    'features.multi_agent_v2.multi_agent_mode_hint_text=""',
    'web_search="disabled"',
)
CODEX_ITEMS = ("agent_message", "reasoning", "error")  # anything else in a turn is a tool call

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|~?/)(?:[^\s\"'<>|:*?]+[\\/])+[^\s\"'<>|:*?]*")
_ID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_LIMIT = re.compile(r"usage limit|hit your .{0,40}limit|out of (?:extra )?usage|quota|credit balance|"
                    r"purchase more|upgrade (?:your|to)", re.IGNORECASE)
_REFUSED = re.compile(r"unsupported value|not supported|invalid_request|unrecognized|unknown model|"
                      r"does not exist|not logged in|please log in|authentication|unauthorized", re.IGNORECASE)
_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


# --------------------------------------------------------------------------------------
# Programs
# --------------------------------------------------------------------------------------


def binary(backend: str) -> str:
    """The path of the backend's program.

    Taken from the environment variable `PIPELINE_CLAUDE_BIN` or `PIPELINE_CODEX_BIN` if it
    is set, else from the search path, else from the newest editor extension that ships it.
    """
    if backend not in CLI_BACKENDS:
        raise ValueError(f"{backend!r} is not a subscription backend")
    given = os.environ.get(BINARY_VARIABLES[backend])
    if given:
        return given
    found = shutil.which(PROGRAMS[backend])
    if found:
        return found
    name = PROGRAMS[backend]
    shipped = [path for path in (Path.home() / ".vscode" / "extensions").glob(EXTENSIONS[backend])
               if path.is_file() and path.name in (name, f"{name}.exe")]
    if not shipped:
        raise llm.FatalAPIError(f"the program {name!r} of backend {backend} was not found; install it or set "
                                f"{BINARY_VARIABLES[backend]}")
    return str(max(shipped, key=lambda path: path.stat().st_mtime))


def version(backend: str, program: str | None = None) -> str:
    """What the program prints for `--version` (one line)."""
    try:
        done = subprocess.run([program or binary(backend), "--version"], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=60, env=clean_environment())
    except (OSError, subprocess.TimeoutExpired) as error:
        raise llm.FatalAPIError(f"backend {backend}: the program does not start ({type(error).__name__})") from error
    printed = (done.stdout.strip() or done.stderr.strip()).splitlines()
    return printed[0] if printed else ""


def clean_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment a program is started with: the current one without the variables
    named in `HIDDEN_VARIABLES`, plus `extra`."""
    kept = {name: value for name, value in os.environ.items() if not name.upper().startswith(HIDDEN_VARIABLES)}
    kept.update(extra or {})
    return kept


def claude_command(model: Model) -> tuple[list[str], dict[str, str]]:
    """The arguments (after the program) and the extra environment of a Claude Code call."""
    arguments = ["-p", "--system-prompt", "", "--tools", "", "--output-format", "stream-json", "--verbose",
                 "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands",
                 "--setting-sources", "", "--model", model.slug]
    if not model.reasons:
        raise ValueError(f"{model.name}: Claude Code cannot switch reasoning off; the configuration needs an effort")
    arguments += ["--effort", model.reasoning]
    return arguments, {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(model.max_tokens)}


def codex_command(model: Model, instructions: str = "<instructions file>") -> tuple[list[str], dict[str, str]]:
    """The arguments (after the program) and the extra environment of a Codex call.

    `instructions` is the path of the file that holds `INSTRUCTIONS`.
    """
    arguments = ["exec", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
                 "--strict-config", "-s", "read-only", "-m", model.slug,
                 "-c", f"model_instructions_file={json.dumps(instructions)}",
                 "-c", f"model_reasoning_effort={json.dumps(model.reasoning)}"]
    for setting in CODEX_SETTINGS:
        arguments += ["-c", setting]
    for feature in CODEX_OFF:
        arguments += ["--disable", feature]
    return arguments + ["--json", "-"], {}


def command(model: Model, instructions: str = "<instructions file>") -> tuple[list[str], dict[str, str]]:
    if model.backend == "claude-cli":
        return claude_command(model)
    return codex_command(model, instructions)


def request_body(model: Model, prefix: str, state: str, context: str = "") -> dict:
    """The complete request of one call, in the form that is logged.

    `messages` has the shape of the OpenRouter request (one user message, text blocks), so
    that the fixed parts are stored and compared the same way. `arguments` and `environment`
    record how the program is started; paths of this machine are not part of them.
    """
    arguments, environment = command(model)
    content = [{"type": "text", "text": prefix}]
    if context:
        content.append({"type": "text", "text": context})
    content.append({"type": "text", "text": state})
    return {
        "backend": model.backend,
        "model": model.slug,
        "reasoning": model.reasoning,
        "max_tokens": model.max_tokens,
        "arguments": arguments,
        "environment": environment,
        "instructions": INSTRUCTIONS if model.backend == "codex-cli" else "",
        "messages": [{"role": "user", "content": content}],
    }


def prompt_text(body: dict) -> str:
    """The text the program is given on standard input: the blocks of the message, joined."""
    (message,) = body["messages"]
    return "".join(block["text"] for block in message["content"])


def entry(model: Model) -> dict:
    """The record that stands in for a catalogue entry: the program, its version, how it is
    started, and prices of zero (a subscription call is not billed)."""
    program = binary(model.backend)
    arguments, environment = command(model)
    return {
        "slug": model.slug,
        "provider": model.provider,
        "provider_name": PROVIDERS[model.backend],
        "backend": model.backend,
        "program": PROGRAMS[model.backend],
        "program_version": version(model.backend, program),
        "arguments": arguments,
        "environment": environment,
        "hidden_variables": list(HIDDEN_VARIABLES),
        "supported_parameters": ["reasoning"] + (["max_tokens"] if model.backend == "claude-cli" else []),
        "pricing": {"prompt": 0.0, "completion": 0.0},
        "billing": "subscription: calls are not billed; the cost of a call is logged as 0",
    }


# --------------------------------------------------------------------------------------
# Reading what a program prints
# --------------------------------------------------------------------------------------


class Failed(Exception):
    """A call that produced no model reply. `fatal` says whether trying again can help."""

    def __init__(self, why: str, fatal: bool = False) -> None:
        super().__init__(why)
        self.fatal = fatal


def _events(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def scrub_text(text: str) -> str:
    """A text without e-mail addresses."""
    return _EMAIL.sub("<email>", text)


def scrub_message(text: str, limit: int = 200) -> str:
    """A message of a program (not of a model) as it may be logged: without e-mail
    addresses, file paths and session ids, and cut to `limit` characters."""
    return _ID.sub("<id>", _PATH.sub("<path>", scrub_text(str(text))))[:limit]


def _classify(message: str, status: object = None) -> Failed:
    """The failure for an error message of a program. A rate limit that asks to try again
    shortly is transient; a used-up usage window is not."""
    message = scrub_message(message, 300)
    if _LIMIT.search(message):
        return Failed(f"usage limit of the subscription: {message}", fatal=True)
    if _REFUSED.search(message) or status in (400, 401, 403, 404):
        return Failed(f"the request was refused: {message}", fatal=True)
    return Failed(message or "no reply")


def windows(info: dict | None) -> dict:
    """The usage windows of a Claude Code rate-limit record: shares, status and overage."""
    info = info or {}
    out = {"status": info.get("status"), "overage": bool(info.get("isUsingOverage"))}
    for name, window in (info.get("unifiedWindows") or {}).items():
        if isinstance(window, dict) and window.get("utilization") is not None:
            out[name] = float(window["utilization"])
    return out


def _cap(variable: str, default: float) -> float:
    try:
        return float(os.environ.get(variable, default))
    except ValueError:
        return default


def usage_stop(usage: dict) -> str | None:
    """The reason to stop a run at this usage of the account, if there is one."""
    five, seven = _cap("PIPELINE_FIVE_HOUR_CAP", FIVE_HOUR_CAP), _cap("PIPELINE_SEVEN_DAY_CAP", SEVEN_DAY_CAP)
    if usage.get("overage"):
        return "the account is drawing on paid extra usage"
    if usage.get("status") not in (None, "allowed", "allowed_warning"):
        return f"the account's usage status is {usage.get('status')!r}"
    if usage.get("five_hour", 0.0) >= five:
        return f"the five-hour usage window is {usage['five_hour']:.0%} full (the run stops at {five:.0%})"
    if usage.get("seven_day", 0.0) >= seven:
        return f"the weekly usage window is {usage['seven_day']:.0%} full (the run stops at {seven:.0%})"
    return None


def read_claude(output: str, seconds: float) -> llm.Reply:
    """The reply in the stream of events Claude Code prints (`--output-format stream-json`)."""
    events = _events(output)
    result = next((event for event in reversed(events) if event.get("type") == "result"), None)
    if result is None:
        raise Failed("the program printed no result")
    if result.get("is_error") or result.get("subtype") not in (None, "success"):
        raise _classify(result.get("result") or result.get("subtype") or "", result.get("api_error_status"))
    blocks: list[dict] = []
    model = ""
    for event in events:
        if event.get("type") == "assistant" and isinstance(event.get("message"), dict):
            model = str(event["message"].get("model") or model)
            blocks += [block for block in event["message"].get("content") or [] if isinstance(block, dict)]
    usage = result.get("usage") or {}
    details = usage.get("output_tokens_details") or {}
    rate = next((event.get("rate_limit_info") for event in reversed(events)
                 if event.get("type") == "rate_limit_event"), None)
    text = scrub_text(result.get("result") if isinstance(result.get("result"), str) else "")
    finish = _FINISH.get(str(result.get("stop_reason")), str(result.get("stop_reason")))
    counts = {key: int(usage.get(key) or 0) for key in
              ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    account = windows(rate)
    raw = {
        "backend": "claude-cli",
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {**counts, "thinking_tokens": int(details.get("thinking_tokens") or 0)},
        "blocks": [str(block.get("type")) for block in blocks],
        "notional_cost": float(result.get("total_cost_usd") or 0.0),
        "models_used": sorted((result.get("modelUsage") or {}).keys()),
        "turns": result.get("num_turns"),
        "account_usage": account,
    }
    return llm.Reply(
        text=text, raw=raw, provider=PROVIDERS["claude-cli"], model=model, finish_reason=finish,
        prompt_tokens=counts["input_tokens"] + counts["cache_creation_input_tokens"] + counts["cache_read_input_tokens"],
        cached_tokens=counts["cache_read_input_tokens"], output_tokens=counts["output_tokens"],
        reasoning_tokens=raw["usage"]["thinking_tokens"], reasoning_text=False, cost=0.0, seconds=seconds,
        tool_use=any(str(block.get("type")).endswith("tool_use") for block in blocks),
        stop=usage_stop(account),
    )


def read_codex(output: str, seconds: float, model: str) -> llm.Reply:
    """The reply in the stream of events Codex prints (`--json`)."""
    events = _events(output)
    # The turn's own failure says why it ended; `error` events before it can be passing notices.
    failed = next((event for event in reversed(events) if event.get("type") == "turn.failed"), None) or next(
        (event for event in reversed(events) if event.get("type") == "error"), None)
    done = next((event for event in reversed(events) if event.get("type") == "turn.completed"), None)
    items = [event["item"] for event in events
             if event.get("type") in ("item.started", "item.completed") and isinstance(event.get("item"), dict)]
    if done is None:
        message = ""
        if failed is not None:
            error = failed.get("error")
            message = error.get("message", "") if isinstance(error, dict) else failed.get("message", "")
        raise _classify(message or "the program printed no completed turn")
    texts = [str(item.get("text") or "") for item in items if item.get("type") == "agent_message"]
    text = scrub_text(texts[-1] if texts else "")
    usage = done.get("usage") or {}
    counts = {key: int(usage.get(key) or 0) for key in
              ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")}
    kinds = [str(item.get("type")) for item in items]
    raw = {
        "backend": "codex-cli",
        "model": model,
        "model_reported": False,
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": counts,
        "blocks": sorted(set(kinds)),
        "notices": [scrub_message(item.get("message") or "") for item in items if item.get("type") == "error"],
    }
    return llm.Reply(
        text=text, raw=raw, provider=PROVIDERS["codex-cli"], model=model, finish_reason="stop",
        prompt_tokens=counts["input_tokens"], cached_tokens=counts["cached_input_tokens"],
        output_tokens=counts["output_tokens"], reasoning_tokens=counts["reasoning_output_tokens"],
        reasoning_text=False, cost=0.0, seconds=seconds,
        tool_use=any(kind not in CODEX_ITEMS for kind in kinds),
    )


def _tokens(response: dict) -> dict[str, int]:
    """Token counts in the pipeline's terms from the usage a program reported."""
    usage = response.get("usage") or {}
    count = {key: int(value) for key, value in usage.items() if isinstance(value, int) and not isinstance(value, bool)}
    if response.get("backend") == "claude-cli":
        return {"prompt": count.get("input_tokens", 0) + count.get("cache_creation_input_tokens", 0)
                + count.get("cache_read_input_tokens", 0), "cached": count.get("cache_read_input_tokens", 0),
                "output": count.get("output_tokens", 0), "reasoning": count.get("thinking_tokens", 0)}
    return {"prompt": count.get("input_tokens", 0), "cached": count.get("cached_input_tokens", 0),
            "output": count.get("output_tokens", 0), "reasoning": count.get("reasoning_output_tokens", 0)}


def logged_reply(response: dict, seconds: float = 0.0, retries: Sequence[str] = ()) -> llm.Reply:
    """The reply as `read_claude` or `read_codex` made it, rebuilt from the response they
    recorded (the logged response of a subscription call)."""
    backend = response.get("backend")
    if backend not in CLI_BACKENDS:
        raise ValueError("not the response of a subscription backend")
    choice = (response.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    tokens = _tokens(response)
    blocks = [str(block) for block in response.get("blocks") or []]
    if backend == "claude-cli":
        tool_use = any(block.endswith("tool_use") for block in blocks)
        stop = usage_stop(response.get("account_usage") or {})
    else:
        tool_use = any(block not in CODEX_ITEMS for block in blocks)
        stop = None
    return llm.Reply(
        text=text, raw=response, provider=PROVIDERS[backend], model=str(response.get("model") or ""),
        finish_reason=str(choice.get("finish_reason")), prompt_tokens=tokens["prompt"],
        cached_tokens=tokens["cached"], output_tokens=tokens["output"], reasoning_tokens=tokens["reasoning"],
        reasoning_text=False, cost=0.0, seconds=seconds, retries=tuple(retries), tool_use=tool_use, stop=stop)


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------


class CLIClient:
    """Makes the calls of one backend. Has the one method of `llm.Client`: `complete(body)`.

    Every call is a new process of the program in an empty temporary folder that belongs to
    this client, with a clean environment and the prompt on standard input. `program` is the
    program's command (default: found by `binary`); tests put a stand-in there.
    """

    def __init__(self, backend: str, program: Sequence[str] | None = None,
                 sleep: Callable[[float], None] = time.sleep, patience_s: float = PATIENCE_S,
                 timeout_s: float = TIMEOUT_S) -> None:
        if backend not in CLI_BACKENDS:
            raise ValueError(f"{backend!r} is not a subscription backend")
        self.backend = backend
        self.program = list(program) if program is not None else [binary(backend)]
        # The program shows the folder to the model. Where the default temporary folder has a
        # user name in its path (Windows), PIPELINE_WORK_DIR names a neutral place for it.
        self.folder = Path(tempfile.mkdtemp(prefix="participant-", dir=os.environ.get("PIPELINE_WORK_DIR") or None))
        if ROOT in self.folder.resolve().parents:
            raise llm.FatalAPIError("the participant's folder must lie outside the repository")
        self.instructions = self.folder.parent / f"{self.folder.name}-instructions.txt"
        if backend == "codex-cli":
            self.instructions.write_text(INSTRUCTIONS, encoding="utf-8")
        self._sleep = sleep
        self.patience_s = patience_s
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._stop: str | None = None  # set when the account's usage reached a cap
        self.usage: dict = {}  # the account's usage as last reported

    def _arguments(self, body: dict) -> tuple[list[str], dict[str, str]]:
        """The arguments and environment logged in `body`, with this client's own paths."""
        arguments = list(body["arguments"])
        if self.backend == "codex-cli":
            placeholder = f"model_instructions_file={json.dumps('<instructions file>')}"
            arguments = [f"model_instructions_file={json.dumps(str(self.instructions))}" if a == placeholder else a
                         for a in arguments]
        return arguments, dict(body["environment"])

    def _run(self, body: dict) -> llm.Reply:
        arguments, environment = self._arguments(body)
        started = time.monotonic()
        try:
            # Bytes in and out: in text mode Windows would turn every line end of the prompt into two characters.
            done = subprocess.run([*self.program, *arguments], input=prompt_text(body).encode("utf-8"),
                                  capture_output=True, cwd=self.folder, timeout=self.timeout_s,
                                  env=clean_environment(environment))
        except subprocess.TimeoutExpired:
            raise Failed(f"no reply within {self.timeout_s:.0f} seconds") from None
        except OSError as error:
            raise Failed(f"the program does not start ({type(error).__name__})", fatal=True) from error
        seconds = time.monotonic() - started
        output = done.stdout.decode("utf-8", errors="replace")
        try:
            if self.backend == "claude-cli":
                return read_claude(output, seconds)
            return read_codex(output, seconds, body["model"])
        except Failed as failure:
            if not failure.fatal and str(failure) in ("the program printed no result",
                                                      "the program printed no completed turn"):
                # What the program wrote to standard error says why; its standard output is not
                # quoted (it can hold session ids and folders).
                lines = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
                said = _classify(lines[-1] if lines else "")
                raise Failed(f"{failure} (exit code {done.returncode}): {said}", fatal=said.fatal) from None
            raise

    def complete(self, body: dict, on_failure: Callable[[llm.Failure], None] | None = None,
                 timeout_s: float | None = None, on_send: Callable[[], None] | None = None) -> llm.Reply:
        """One call. Returns the model's reply; transient failures are waited out and tried
        again, anything else raises `FatalAPIError` (a reached usage limit included).

        Takes the hooks of `llm.Client.complete`: `on_send` before every start of the program,
        `on_failure` after every start that did not end in a reply, always at a cost of 0 (a
        subscription call is not billed). `timeout_s` is ignored: a program is given
        `TIMEOUT_S`, whatever the configuration."""
        on_send = on_send or (lambda: None)
        on_failure = on_failure or (lambda failure: None)
        with self._lock:
            stop = self._stop
        if stop is not None:
            raise llm.FatalAPIError(f"{self.backend}: {stop}")
        retries: list[str] = []
        waited = 0.0  # seconds spent on failed tries and on the waits between them
        while True:
            tried = time.monotonic()
            on_send()
            try:
                reply = self._run(body)
            except Failed as failure:
                on_failure(llm.Failure(scrub_message(str(failure), 120), {}, 0.0))
                if failure.fatal:
                    raise llm.FatalAPIError(f"{self.backend}: {failure}") from None
                why = str(failure)
            else:
                if reply.raw.get("account_usage"):
                    with self._lock:
                        self.usage = reply.raw["account_usage"]
                        self._stop = self._stop or reply.stop
                return reply if not retries else _with_retries(reply, retries)
            waited += time.monotonic() - tried
            wait = llm._backoff(len(retries))
            retries.append(why)
            if waited + wait > self.patience_s:
                raise llm.GaveUp(f"no usable reply after {len(retries)} tries; last: {why}")
            waited += wait
            self._sleep(wait)


def _with_retries(reply: llm.Reply, retries: list[str]) -> llm.Reply:
    import dataclasses

    return dataclasses.replace(reply, retries=tuple(retries))


def settings_problems(model: Model) -> list[str]:
    """Where a configuration asks for something its program cannot do, as sentences."""
    problems = []
    for parameter, status in model.sampling_status.items():
        if status in ("sent", "default"):
            problems.append(f"{parameter} is recorded as {status}, but {model.backend} cannot set or report it; "
                            f"record it as not-settable")
    if model.provider != PROVIDERS[model.backend]:
        problems.append(f"provider must be {PROVIDERS[model.backend]!r} for backend {model.backend}")
    return problems


# --------------------------------------------------------------------------------------
# Diagnostics: what a program sends, and how much of the subscription is used
# --------------------------------------------------------------------------------------


class _Recorder(BaseHTTPRequestHandler):
    """Records the JSON bodies of the requests it gets (never their headers) and refuses them."""

    bodies: list

    def log_message(self, *args) -> None:  # silence the default logging to stderr
        return

    def _handle(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        type(self).bodies.append({"path": self.path, "body": body})
        self.send_response(400)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"type":"error","error":{"type":"invalid_request_error","message":"recorded, not sent"}}')

    do_POST = do_GET = _handle


def _blocks(content: object) -> list[str]:
    if isinstance(content, str):
        return [content]
    return [str(block.get("text") or "") for block in content or [] if isinstance(block, dict)]


def sent_context(model: Model, marker: str = "<<THE PROMPT OF THE PIPELINE>>", wait_s: float = 25.0) -> dict:
    """What the program of a configuration would send to the model for a prompt, without
    sending it: the program is pointed at a server on this machine that records the request
    and refuses it. Returns the texts by role, the names of the tools, and request settings.

    For Codex the request goes through a stand-in provider, so what the service itself adds
    (one system line, and tool definitions for the ChatGPT account) is not in the record.
    E-mail addresses and the temporary folder are replaced by placeholders.
    """
    class Handler(_Recorder):
        bodies: list = []

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = CLIClient(model.backend)
    body = request_body(model, marker, "")
    arguments, environment = client._arguments(body)
    if model.backend == "claude-cli":
        environment["ANTHROPIC_BASE_URL"] = address
    else:
        provider = ('model_providers.recorder={name="recorder",base_url="' + address + '/v1",wire_api="responses",'
                    'env_key="PIPELINE_RECORDER_KEY",request_max_retries=0,stream_max_retries=0}')
        arguments = arguments[:-2] + ["-c", 'model_provider="recorder"', "-c", provider] + arguments[-2:]
        environment["PIPELINE_RECORDER_KEY"] = "none"
    try:
        process = subprocess.Popen([*client.program, *arguments], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, cwd=client.folder, env=clean_environment(environment))
        try:
            process.communicate(marker.encode("utf-8"), timeout=wait_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
    finally:
        server.shutdown()
    folder = str(client.folder)

    def clean(text: str) -> str:
        text = scrub_text(text)
        for path in (str(client.folder.resolve()), folder):
            text = text.replace(path, "<temporary folder>")
        return text

    requests = [record["body"] for record in Handler.bodies
                if isinstance(record["body"], dict) and ("messages" in record["body"] or "input" in record["body"])]
    with_prompt = [body for body in requests if marker in json.dumps(body)]
    if not with_prompt:
        raise llm.FatalAPIError(f"{model.backend}: the program sent no request that carries the prompt")
    sent = with_prompt[0]
    texts: list[dict] = []
    if "messages" in sent:  # Anthropic messages
        system = sent.get("system")
        for text in _blocks(system if not isinstance(system, str) else [{"text": system}]):
            texts.append({"role": "system", "text": clean(text)})
        for message in sent["messages"]:
            for text in _blocks(message.get("content")):
                texts.append({"role": str(message.get("role")), "text": clean(text)})
    else:  # OpenAI responses
        if sent.get("instructions"):
            texts.append({"role": "instructions", "text": clean(str(sent["instructions"]))})
        for item in sent["input"]:
            for text in _blocks(item.get("content")):
                texts.append({"role": str(item.get("role")), "text": clean(text)})
    return {
        "backend": model.backend,
        "program_version": version(model.backend, client.program[0]),
        "requests_with_the_prompt": len({json.dumps(body, sort_keys=True) for body in with_prompt}),
        "other_model_requests": len(requests) - len(with_prompt),
        "texts": texts,
        "tools": [str(tool.get("name") or tool.get("type")) for tool in sent.get("tools") or []],
        "settings": {key: sent.get(key) for key in ("model", "max_tokens", "thinking", "output_config", "reasoning",
                                                     "temperature", "text") if key in sent},
    }


def context_record(model: Model) -> dict:
    """What the program of a configuration adds to the prompt (`sent_context`: e-mail
    addresses and folders removed) with the SHA-256 of that record. `run.checked_entry` puts
    it into the entry of every run started from the command line, so the `config.json` of
    each run folder keeps what its program added at the time."""
    record = sent_context(model)
    blob = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**record, "sha256": hashlib.sha256(blob).hexdigest()}


def claude_usage(model_slug: str = "claude-haiku-5-5") -> dict:
    """The usage windows of the Claude account, from one very small call."""
    model = Model(name="usage", slug=model_slug, provider="anthropic", reasoning="low", reasoning_off="effort-none",
                  max_tokens=2000, cache="none", cache_key=False, sampling={}, sampling_status={},
                  backend="claude-cli")
    client = CLIClient("claude-cli")
    client.complete(request_body(model, "", "Reply with the single word: ok"))
    return client.usage


def codex_usage(model_slug: str = "gpt-6-luna") -> dict:
    """The usage of the ChatGPT account as Codex records it, from one very small call.

    Codex writes the account's rate limits into the session file of a call that is not
    ephemeral. This makes such a call and reads the newest record of that file.
    """
    model = Model(name="usage", slug=model_slug, provider="openai", reasoning="none", reasoning_off="effort-none",
                  max_tokens=200, cache="none", cache_key=False, sampling={}, sampling_status={},
                  backend="codex-cli")
    client = CLIClient("codex-cli")
    arguments, environment = client._arguments(request_body(model, "", ""))
    arguments = [argument for argument in arguments if argument != "--ephemeral"]
    done = subprocess.run([*client.program, *arguments], input=b"Reply with the single word: ok",
                          capture_output=True, cwd=client.folder, timeout=TIMEOUT_S,
                          env=clean_environment(environment))
    printed = done.stdout.decode("utf-8", errors="replace")
    thread = next((event.get("thread_id") for event in _events(printed) if event.get("type") == "thread.started"), None)
    home = Path.home() / ".codex"  # the program's default: CODEX_HOME is among the hidden variables
    files = sorted((home / "sessions").rglob(f"*{thread}*")) if thread else []
    limits = None
    for path in files:
        for event in _events(path.read_text(encoding="utf-8", errors="replace")):
            found = _find(event, "rate_limits")
            limits = found if isinstance(found, dict) else limits
    if limits is None:
        raise llm.FatalAPIError("codex-cli: no usage record in the session file of the call")
    out = {"plan": limits.get("plan_type")}
    for name in ("primary", "secondary"):
        window = limits.get(name)
        if isinstance(window, dict):
            out[name] = {"used_percent": window.get("used_percent"), "window_minutes": window.get("window_minutes"),
                         "resets_at": window.get("resets_at")}
    return out


def _find(value: object, key: str) -> object:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = _find(child, key)
            if found is not None:
                return found
    return None


def main(argv: Sequence[str] | None = None) -> None:
    from .plan import load_models

    parser = argparse.ArgumentParser(description="Diagnostics of the subscription backends.")
    commands = parser.add_subparsers(dest="command", required=True)
    context = commands.add_parser("context", help="what the program of a configuration sends; no model is called")
    context.add_argument("configuration", help="a configuration name of experiment/models.toml")
    usage = commands.add_parser("usage", help="how much of the subscription is used; makes one very small call")
    usage.add_argument("backend", choices=CLI_BACKENDS)
    args = parser.parse_args(argv)
    try:
        if args.command == "usage":
            print(json.dumps(claude_usage() if args.backend == "claude-cli" else codex_usage(), indent=2))
            return
        models = load_models()
        if args.configuration not in models or not models[args.configuration].subscription:
            sys.exit(f"{args.configuration!r} is not a configuration with a subscription backend")
        record = sent_context(models[args.configuration])
    except (llm.FatalAPIError, llm.GaveUp) as error:
        sys.exit(str(error))
    print(f"{record['backend']}, {record['program_version']}: {record['requests_with_the_prompt']} distinct request(s) "
          f"with the prompt, {record['other_model_requests']} other model request(s)")
    print(f"settings: {json.dumps(record['settings'])}")
    print(f"tools: {', '.join(record['tools']) or 'none'}")
    for block in record["texts"]:
        print(f"--- {block['role']} ({len(block['text'])} characters)\n{block['text']}")


if __name__ == "__main__":
    main()
