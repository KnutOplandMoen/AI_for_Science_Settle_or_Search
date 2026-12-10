"""The client: request bodies, the three outcomes of a call, budget, catalogue, scrubbing.

No test touches the network: every client gets a fake transport.
"""
import dataclasses
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tomllib

import httpx
import pytest

from pipeline import llm, plan

GOLDEN = json.loads((Path(__file__).parent / "golden_prompt.json").read_text())
# OpenRouter configurations, used here to test the API client; the paper's configurations
# (experiment/models.toml) go through the subscription programs instead (tests/test_cli.py).
OPENROUTER_MODELS = """
["haiku-5.5"]
slug = "anthropic/claude-haiku-5.5"
provider = "anthropic"
reasoning = "none"
max_tokens = 200
cache = "marker"
cache_key = false
sampling = { temperature = "unchecked" }

["luna"]
slug = "openai/gpt-6-luna"
provider = "openai"
reasoning = "none"
max_tokens = 200
cache = "marker"
cache_key = true
sampling = { temperature = "unchecked" }

["terra"]
slug = "openai/gpt-6.1-terra"
provider = "openai"
reasoning = "none"
max_tokens = 200
cache = "marker"
cache_key = true
sampling = { temperature = "unchecked" }

["haiku-5.5-medium"]
slug = "anthropic/claude-haiku-5.5"
provider = "anthropic"
reasoning = "medium"
max_tokens = 4000
cache = "marker"
cache_key = false
sampling = { temperature = "unchecked" }
"""
MODELS = {name: plan._model(name, table) for name, table in tomllib.loads(OPENROUTER_MODELS).items()}
CANDIDATES = ("haiku-5.5", "luna", "terra", "haiku-5.5-medium")
KEY = "sk-test-0123456789"


def response(text="ANSWER: (1, 1)", model="anthropic/claude-haiku-5.5", provider="Anthropic", **usage):
    usage = {"prompt_tokens": 100, "completion_tokens": 8, "cost": 0.0001,
             "prompt_tokens_details": {"cached_tokens": 60}, **usage}
    return {"id": "gen-123", "model": model, "provider": provider,
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage}


def scripted(*steps):
    """A transport that answers call n with step n (the last step repeats).

    A step is a status code, an exception, or a response body.
    """
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        step = steps[min(len(calls), len(steps)) - 1]
        if isinstance(step, Exception):
            raise step
        if isinstance(step, int):
            return httpx.Response(step, json={"error": {"message": f"status {step}"}})
        if isinstance(step, httpx.Response):
            return step
        return httpx.Response(200, json=step)

    return httpx.MockTransport(handler), calls


def client(transport, **kwargs):
    waits = []
    made = llm.Client(key=KEY, transport=transport, sleep=waits.append, **kwargs)
    return made, waits


BODY = llm.request_body(MODELS["haiku-5.5"], "fixed", "state")


# --------------------------------------------------------------------------------------
# Request bodies
# --------------------------------------------------------------------------------------


def test_request_is_one_user_message_with_the_fixed_part_first():
    body = llm.request_body(MODELS["haiku-5.5"], "fixed part\n\n", "state part")
    assert [m["role"] for m in body["messages"]] == ["user"]
    first, second = body["messages"][0]["content"]
    assert first == {"type": "text", "text": "fixed part\n\n", "cache_control": {"type": "ephemeral"}}
    assert second == {"type": "text", "text": "state part"}
    assert body["provider"] == {"order": ["anthropic"], "allow_fallbacks": False, "require_parameters": True}
    assert body["reasoning"] == {"effort": "none"}
    assert body["max_tokens"] == 200 and body["usage"] == {"include": True}
    assert set(body) == {"model", "messages", "provider", "reasoning", "max_tokens", "usage"}
    assert "tools" not in body and "system" not in body


def test_cache_key_reasoning_and_sampling_follow_the_configuration(tmp_path):
    luna = llm.request_body(MODELS["luna"], "fixed", "state")
    assert luna["prompt_cache_key"] == hashlib.sha256(b"fixed").hexdigest()[:16]
    assert luna["prompt_cache_key"] != llm.request_body(MODELS["luna"], "other", "state")["prompt_cache_key"]
    assert llm.request_body(MODELS["haiku-5.5-medium"], "fixed", "state")["reasoning"] == {"effort": "medium"}
    assert llm.request_body(MODELS["haiku-5.5-medium"], "fixed", "state")["max_tokens"] == 4000

    (tmp_path / "models.toml").write_text(
        '[a]\nslug = "v/a"\nprovider = "v"\nreasoning = "none"\nreasoning_off = "disabled"\n'
        'max_tokens = 50\ncache = "implicit"\ncache_key = false\n'
        'sampling = { temperature = { sent = 0.7 }, top_p = "default", top_k = "not-settable" }\n',
        encoding="utf-8")
    body = llm.request_body(plan.load_models(tmp_path / "models.toml")["a"], "fixed", "state")
    assert body["reasoning"] == {"enabled": False}
    assert body["temperature"] == 0.7 and "top_p" not in body and "top_k" not in body
    assert "cache_control" not in body["messages"][0]["content"][0] and "prompt_cache_key" not in body


@pytest.mark.parametrize("name", CANDIDATES)
def test_request_bodies_of_the_candidates_are_pinned(name):
    body = llm.request_body(MODELS[name], "fixed part\n\n", "state part")
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    assert digest == GOLDEN["request_bodies"][name]


def test_request_settings_do_not_depend_on_the_prompt():
    settings = llm.request_settings(MODELS["luna"])
    assert "messages" not in settings and "prompt_cache_key" not in settings
    assert settings["cache"] == "marker" and settings["cache_key"] is True
    assert settings != llm.request_settings(MODELS["haiku-5.5"])


# --------------------------------------------------------------------------------------
# Key
# --------------------------------------------------------------------------------------


def test_key_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv(llm.KEY_VARIABLE, f"  {KEY}\n")
    assert llm.api_key() == KEY
    monkeypatch.delenv(llm.KEY_VARIABLE)
    monkeypatch.setattr(llm, "_user_environment", lambda name: None)
    monkeypatch.setattr(llm.os, "name", "posix")
    with pytest.raises(llm.FatalAPIError, match="is not set"):
        llm.api_key()


def test_key_falls_back_to_the_user_environment_on_windows(monkeypatch):
    monkeypatch.delenv(llm.KEY_VARIABLE, raising=False)
    monkeypatch.setattr(llm.os, "name", "nt")
    monkeypatch.setattr(llm, "_user_environment", lambda name: KEY if name == "Openrouter" else None)
    assert llm.api_key() == KEY


def test_key_is_sent_as_a_header_only():
    transport, calls = scripted(response())
    made, _ = client(transport)
    made.complete(BODY)
    assert calls[0].headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in calls[0].content.decode()
    assert str(calls[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert "HTTP-Referer" not in calls[0].headers and "X-Title" not in calls[0].headers


# --------------------------------------------------------------------------------------
# The three outcomes
# --------------------------------------------------------------------------------------


def test_a_reply_carries_text_and_accounting():
    transport, _ = scripted(response(completion_tokens_details={"reasoning_tokens": 0}))
    reply = client(transport)[0].complete(BODY)
    assert reply.text == "ANSWER: (1, 1)" and reply.finish_reason == "stop"
    assert (reply.provider, reply.model) == ("Anthropic", "anthropic/claude-haiku-5.5")
    assert (reply.prompt_tokens, reply.cached_tokens, reply.output_tokens, reply.reasoning_tokens) == (100, 60, 8, 0)
    assert reply.cost == 0.0001 and reply.retries == () and not reply.reasoning_text
    assert reply.cost_known
    for usage in ({"cost": 0}, {"cost": None}, {"cost": -1}, {"cost": "0.01"}):
        assert not llm.read_reply(response(**usage)).cost_known
    silent = response()
    del silent["usage"]
    assert not llm.read_reply(silent).cost_known


@pytest.mark.parametrize("failure", [
    429, 500, 502, 503, 529, 408,
    httpx.ReadTimeout("slow"), httpx.ConnectError("down"),
    {"choices": []},
    {"error": {"message": "upstream"}, "choices": []},
    {"choices": [{"error": {"message": "upstream"}, "message": {"content": ""}}]},
    httpx.Response(200, text="<html>bad gateway</html>"),
])
def test_transient_failures_are_retried_and_never_returned(failure):
    transport, calls = scripted(failure, failure, response())
    made, waits = client(transport)
    reply = made.complete(BODY)
    assert reply.text == "ANSWER: (1, 1)"
    assert len(calls) == 3 and len(reply.retries) == 2 and len(waits) == 2
    assert all(0 <= wait <= 4.0 for wait in waits)


def test_backoff_grows_and_has_jitter(monkeypatch):
    assert all(0 <= llm._backoff(0) <= 2.0 for _ in range(50))
    assert all(0 <= llm._backoff(20) <= llm.MAX_BACKOFF_S for _ in range(50))
    assert len({llm._backoff(5) for _ in range(10)}) > 1
    monkeypatch.setattr(llm.random, "uniform", lambda low, high: high)
    assert [llm._backoff(n) for n in range(4)] == [2.0, 4.0, 8.0, 16.0]


def test_retry_after_is_honoured():
    limited = httpx.Response(429, headers={"Retry-After": "7"}, json={"error": {"message": "slow down"}})
    transport, _ = scripted(limited, response())
    made, waits = client(transport)
    assert made.complete(BODY).retries == ("HTTP 429",)  # the category only, never text from the response
    assert waits == [7.0]


@pytest.mark.parametrize("header, wait", [
    ("0", None), ("-5", None), ("soon", None), ("nan", None), ("1e9", 300.0), ("12.5", 12.5),
    ("Wed, 21 Oct 2015 07:28:00 GMT", None),  # a date in the past
])
def test_retry_after_is_read_as_seconds_or_date_and_never_fails(header, wait, monkeypatch):
    monkeypatch.setattr(llm.random, "uniform", lambda low, high: 1.5)
    limited = httpx.Response(429, headers={"Retry-After": header}, json={"error": {"message": "slow down"}})
    made, waits = client(scripted(limited, response())[0])
    assert made.complete(BODY).text == "ANSWER: (1, 1)"
    assert waits == [1.5 if wait is None else wait]  # without a usable header: the usual backoff


def test_retry_after_as_a_date_in_the_future():
    import datetime
    import email.utils

    when = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=40)
    assert 30 < llm._retry_after(email.utils.format_datetime(when, usegmt=True)) <= 40
    far = when + datetime.timedelta(days=2)
    assert llm._retry_after(email.utils.format_datetime(far, usegmt=True)) == llm.MAX_BACKOFF_S
    assert llm._retry_after(None) is None and llm._retry_after("") is None


def test_a_request_whose_response_never_arrived_may_have_been_billed():
    for error in (httpx.ReadTimeout("slow"), httpx.ReadError("reset"), httpx.RemoteProtocolError("cut")):
        failures = []
        reply = client(scripted(error, response())[0])[0].complete(BODY, on_failure=failures.append)
        assert reply.text == "ANSWER: (1, 1)" and len(reply.retries) == 1
        assert [(f.raw, f.cost) for f in failures] == [({}, None)]
        assert failures[0].why == f"transport: {type(error).__name__} after the request was sent"
    for error in (httpx.ConnectError("down"), httpx.ConnectTimeout("slow"), httpx.PoolTimeout("busy")):
        failures = []
        client(scripted(error, response())[0])[0].complete(BODY, on_failure=failures.append)
        assert [(f.why, f.cost) for f in failures] == [(f"transport: {type(error).__name__}", 0.0)]  # never left


def test_every_request_is_announced_and_every_failure_is_reported_with_what_it_may_have_cost():
    billed_502 = httpx.Response(502, json={"error": {"message": "upstream"}, "usage": {"prompt_tokens": 900, "cost": 0.0042}})
    tokens_429 = httpx.Response(429, json={"usage": {"prompt_tokens": 900}})
    not_json = httpx.Response(200, text="<html>bad gateway</html>")
    events = []
    transport, calls = scripted(503, billed_502, tokens_429, not_json, httpx.ConnectError("down"), response())
    reply = client(transport)[0].complete(BODY, on_send=lambda: events.append("send"),
                                          on_failure=lambda failure: events.append((failure.why, failure.cost)))
    assert events == ["send", ("HTTP 503", 0.0), "send", ("HTTP 502", 0.0042), "send", ("HTTP 429", None),
                      "send", ("HTTP 200 without a JSON body", None), "send", ("transport: ConnectError", 0.0), "send"]
    assert len(calls) == 6 and reply.retries == tuple(why for why, _ in events[1::2])
    # A refusal ends the request too, before the error is raised, and can report a cost.
    for body, cost in (({"error": {"message": "no credit"}}, 0.0),
                       ({"error": {"message": "too long"}, "usage": {"cost": 0.001}}, 0.001)):
        events = []
        with pytest.raises(llm.FatalAPIError, match="HTTP 400: "):
            client(scripted(httpx.Response(400, json=body))[0])[0].complete(
                BODY, on_send=lambda: events.append("send"), on_failure=lambda f: events.append((f.why, f.cost)))
        assert events == ["send", ("HTTP 400", cost)]


def test_reasoning_configurations_wait_longer_for_a_response():
    assert llm.timeout_for(MODELS["haiku-5.5"]) == 120.0 and llm.timeout_for(MODELS["haiku-5.5-medium"]) == 900.0
    transport, calls = scripted(response())
    made = client(transport)[0]
    made.complete(BODY)
    made.complete(BODY, timeout_s=900.0)
    assert [call.extensions["timeout"]["read"] for call in calls] == [120.0, 900.0]


def test_patience_ends_in_gave_up_not_in_a_reply():
    transport, calls = scripted(httpx.Response(503, headers={"Retry-After": "40"}, json={}))
    made, waits = client(transport, patience_s=100.0)
    with pytest.raises(llm.GaveUp, match="no usable response after 3 tries"):
        made.complete(BODY)
    assert waits == [40.0, 40.0] and len(calls) == 3
    assert not issubclass(llm.GaveUp, llm.FatalAPIError)


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 422])
def test_fatal_statuses_stop_at_once(status):
    transport, calls = scripted(status)
    made, waits = client(transport)
    with pytest.raises(llm.FatalAPIError, match=f"HTTP {status}: status {status}"):
        made.complete(BODY)
    assert len(calls) == 1 and waits == []


@pytest.mark.parametrize("text, finish", [
    ("I can't help with that.", "stop"),
    ("The best tile is probably in the", "length"),
    ("", "stop"),
    ("%%%%", "content_filter"),
])
def test_whatever_the_model_says_is_data(text, finish):
    body = response(text)
    body["choices"][0]["finish_reason"] = finish
    transport, calls = scripted(body)
    reply = client(transport)[0].complete(BODY)
    assert (reply.text, reply.finish_reason) == (text, finish) and len(calls) == 1


def errored(**usage):
    body = response("", **usage)
    body["choices"][0].update(finish_reason="error", native_finish_reason="error")
    return body


def test_a_call_the_provider_gave_up_on_is_a_failure_not_a_reply():
    transport, calls = scripted(errored(), errored(), response())
    failures = []
    reply = client(transport)[0].complete(BODY, on_failure=failures.append)
    assert reply.text == "ANSWER: (1, 1)" and len(calls) == 3
    assert reply.retries == ("HTTP 200 with finish_reason error",) * 2
    # Each failed response reported a cost: the caller is told, with the body as received.
    assert [(f.why, f.cost) for f in failures] == [("HTTP 200 with finish_reason error", 0.0001)] * 2
    assert failures[0].raw["choices"][0]["finish_reason"] == "error"


def test_failures_that_cost_nothing_are_only_retried():
    free = errored(cost=0, prompt_tokens=0, completion_tokens=0)
    no_usage = {"error": {"message": "upstream"}, "choices": []}
    native = response("")
    native["choices"][0]["native_finish_reason"] = "error"
    native["usage"].pop("cost")
    transport, calls = scripted(free, no_usage, response())
    failures = []
    reply = client(transport)[0].complete(BODY, on_failure=failures.append)
    assert len(calls) == 3 and len(reply.retries) == 2 and [f.cost for f in failures] == [0.0, 0.0]
    del failures[:]
    billed_without_message = {"error": {"message": "upstream"}, "choices": [], "usage": {"cost": 0.002}}
    client(scripted(billed_without_message, response())[0])[0].complete(BODY, on_failure=failures.append)
    assert [(f.why, f.cost) for f in failures] == [("HTTP 200 without a model message", 0.002)]
    client(scripted(billed_without_message, response())[0])[0].complete(BODY)  # no listener: still retried
    # Tokens without a cost: billed, amount unknown.
    del failures[:]
    client(scripted(native, response())[0])[0].complete(BODY, on_failure=failures.append)
    assert [f.cost for f in failures] == [None]


def test_a_reply_is_read_from_any_body():
    for body in ({}, {"choices": "x", "usage": 3}, {"choices": [None]}, {"choices": [{"message": "x"}]},
                 {"choices": [{"message": {"content": 5}}], "usage": {"prompt_tokens": "n/a", "cost": "free",
                                                                     "prompt_tokens_details": [1]}},
                 {"usage": {"prompt_tokens": True, "cost": float("nan"), "completion_tokens": None}}):
        reply = llm.read_reply(body)
        assert reply.text == "" and reply.cost == 0.0
        assert (reply.prompt_tokens, reply.cached_tokens, reply.output_tokens, reply.reasoning_tokens) == (0, 0, 0, 0)
    odd = response(prompt_tokens="n/a")
    assert client(scripted(odd)[0])[0].complete(BODY).prompt_tokens == 0


@pytest.mark.parametrize("content, text", [
    ("ANSWER: (1, 1)", "ANSWER: (1, 1)"),
    ([{"type": "text", "text": "ANSWER: (1, 1)"}], "ANSWER: (1, 1)"),
    ([{"type": "text", "text": "I think.\n"}, {"type": "output_text", "text": "ANSWER: (1, 1)"}], "I think.\nANSWER: (1, 1)"),
    ([], ""),
    (None, ""),
    ([{"type": "image_url", "image_url": {"url": "x"}}], None),
    ([{"type": "text", "text": "a"}, "b"], None),
    ([{"type": "text", "text": 5}], None),
    ({"text": "ANSWER: (1, 1)"}, None),
    (17, None),
])
def test_content_is_text_as_a_string_or_as_text_parts(content, text):
    assert llm.content_text(content) == text
    body = response()
    body["choices"][0]["message"]["content"] = content
    if text is None:
        failures = []
        client(scripted(body, response())[0])[0].complete(BODY, on_failure=failures.append)
        assert [(f.why, f.cost) for f in failures] == [("HTTP 200 with content that is not text", 0.0001)]
    else:
        transport, calls = scripted(body)
        assert client(transport)[0].complete(BODY).text == text and len(calls) == 1


def test_null_content_is_an_empty_reply():
    body = response()
    body["choices"][0]["message"]["content"] = None
    assert client(scripted(body)[0])[0].complete(BODY).text == ""


# --------------------------------------------------------------------------------------
# Served as asked
# --------------------------------------------------------------------------------------


def reply_of(body):
    return client(scripted(body)[0])[0].complete(BODY)


@pytest.mark.parametrize("named", ["anthropic/claude-haiku-5.5", "Anthropic/Claude-Haiku-5.5",
                                   "anthropic/claude-haiku-5.5-20261001", "anthropic/claude-haiku-5.5-2026-10-01",
                                   "anthropic/claude-haiku-5.5-0613", "anthropic/claude-haiku-5.5-v2"])
def test_reply_served_as_asked_passes(named):
    llm.check_reply(MODELS["haiku-5.5"], reply_of(response(model=named)), "Anthropic")
    llm.check_reply(MODELS["haiku-5.5"], reply_of(response(model=named, provider="anthropic")), "Anthropic")
    thinking = response(completion_tokens_details={"reasoning_tokens": 300})
    thinking["choices"][0]["message"]["reasoning"] = "The start tile is low, so ..."
    llm.check_reply(MODELS["haiku-5.5-medium"], reply_of(thinking), "Anthropic")


@pytest.mark.parametrize("served, listed", [
    ("Amazon Bedrock", "Anthropic"), ("Anthropic Vertex", "Anthropic"), ("Azure OpenAI", "OpenAI"),
    ("OpenAI", "Azure OpenAI"), ("", "Anthropic"), ("Anthropic", ""), ("", ""),
])
def test_wrong_provider_is_fatal(served, listed):
    with pytest.raises(llm.FatalAPIError, match=f"served by '{served}', expected '{listed}'"):
        llm.check_reply(MODELS["haiku-5.5"], reply_of(response(provider=served)), listed)


@pytest.mark.parametrize("named", ["anthropic/claude-sonnet-5", "anthropic/claude-haiku-5.5-mini",
                                   "anthropic/claude-haiku-5.5-mini-preview", "anthropic/claude-haiku-5.50",
                                   "anthropic/claude-haiku-5.5:thinking", "anthropic/claude-haiku-5", "",
                                   "anthropic/claude-haiku-5.5-20261001-preview", "anthropic/claude-haiku-5.5-0613x",
                                   "anthropic/claude-haiku-5.5-v2-mini", "anthropic/claude-haiku-5.5-12",
                                   "anthropic/claude-haiku-5.5-2026-10-011"])
def test_wrong_model_is_fatal(named):
    with pytest.raises(llm.FatalAPIError, match=f"the response names '{named}'"):
        llm.check_reply(MODELS["haiku-5.5"], reply_of(response(model=named)), "Anthropic")


def test_reasoning_when_switched_off_is_fatal():
    counted = response(completion_tokens_details={"reasoning_tokens": 40})
    with pytest.raises(llm.FatalAPIError, match="reasoning .40 tokens. although"):
        llm.check_reply(MODELS["haiku-5.5"], reply_of(counted), "Anthropic")
    texted = response()
    texted["choices"][0]["message"]["reasoning"] = "Let me think."
    with pytest.raises(llm.FatalAPIError, match="although reasoning is switched off"):
        llm.check_reply(MODELS["haiku-5.5"], reply_of(texted), "Anthropic")


# --------------------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------------------


def test_budget_reserves_then_books():
    budget = llm.Budget(1.0, spent=0.25)
    budget.reserve(0.5)
    assert budget.remaining == pytest.approx(0.25)
    with pytest.raises(llm.BudgetExceeded, match="budget reached"):
        budget.reserve(0.3)
    budget.commit(0.5, 0.1)
    assert (budget.spent, budget.reserved) == (pytest.approx(0.35), pytest.approx(0.0))
    budget.reserve(0.65)
    with pytest.raises(llm.BudgetExceeded):
        budget.reserve(0.01)
    assert issubclass(llm.BudgetExceeded, llm.FatalAPIError)


def test_budget_says_when_a_cap_has_been_passed():
    project = llm.Budget(1.0, label="project limit")
    arm = llm.Budget(0.5, parent=project, label="budget of arm x")
    arm.reserve(0.1)
    arm.commit(0.1, 0.45)  # a call may cost more than was reserved for it: the budget books it all the same
    assert arm.overdrawn() is None
    arm.commit(0.0, 0.1)
    assert arm.overdrawn() == "budget of arm x passed: $0.5500 spent of $0.50" and project.overdrawn() is None
    other = llm.Budget(5.0, parent=project, label="budget of arm y")
    other.commit(0.0, 0.5)
    assert other.overdrawn() == "project limit passed: $1.0500 spent of $1.00"


def test_budget_is_exact_under_threads():
    budget = llm.Budget(1.0)
    refused = []
    lock = threading.Lock()

    def one_call(_):
        try:
            budget.reserve(0.01)
        except llm.BudgetExceeded:
            with lock:
                refused.append(1)
            return
        assert budget.spent + budget.reserved <= 1.0 + 1e-9
        budget.commit(0.01, 0.004)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(one_call, range(2000)))
    # A call is accepted only while spent + reserved + 0.01 <= 1.00, and every accepted call
    # books 0.004: the 248th is the last that can be accepted (247 * 0.004 + 0.01 <= 1.00).
    # How many of the 2000 were accepted depends on the interleaving, because a call is also
    # refused while the reservations of calls in flight fill the cap; it can never be more.
    accepted = 2000 - len(refused)
    assert budget.spent == pytest.approx(0.004 * accepted)
    assert budget.reserved == pytest.approx(0.0, abs=1e-9)
    assert 0 < accepted <= 248 and budget.spent <= 1.0
    # With nothing in flight the rest of the room is used exactly.
    while True:
        try:
            budget.reserve(0.01)
        except llm.BudgetExceeded:
            break
        budget.commit(0.01, 0.004)
        accepted += 1
    assert accepted == 248 and budget.spent == pytest.approx(0.992)


def test_budget_never_overshoots_with_calls_in_flight():
    budget = llm.Budget(0.05)
    barrier = threading.Barrier(8)
    accepted = []

    def reserve(_):
        barrier.wait()
        try:
            budget.reserve(0.01)
            accepted.append(1)
        except llm.BudgetExceeded:
            pass

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(reserve, range(8)))
    assert len(accepted) == 5 and budget.reserved == pytest.approx(0.05)


# --------------------------------------------------------------------------------------
# Catalogue and prices
# --------------------------------------------------------------------------------------

ENDPOINTS = {"data": {"id": "anthropic/claude-haiku-5.5", "endpoints": [
    {"provider_name": "Amazon Bedrock", "tag": "amazon-bedrock", "quantization": None,
     "context_length": 200000, "max_completion_tokens": 64000,
     "supported_parameters": ["max_tokens", "temperature"],
     "pricing": {"prompt": "0.0000009", "completion": "0.0000045"}},
    {"provider_name": "Anthropic", "tag": "anthropic", "quantization": "unknown",
     "context_length": 200000, "max_completion_tokens": 64000,
     "supported_parameters": ["temperature", "reasoning", "max_tokens", "top_p"],
     "pricing": {"prompt": "0.000001", "completion": "0.000005", "input_cache_read": "0.0000001",
                 "input_cache_write": "0.00000125", "discount": 0, "image": None}},
]}}


def catalogue(payload=ENDPOINTS, status=200):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler), calls


def test_catalogue_entry_is_the_pinned_endpoint():
    transport, calls = catalogue()
    entry = llm.catalogue_entry("anthropic/claude-haiku-5.5", "anthropic", transport=transport)
    assert str(calls[0].url) == "https://openrouter.ai/api/v1/models/anthropic/claude-haiku-5.5/endpoints"
    assert "Authorization" not in calls[0].headers
    assert entry["pricing"] == {"prompt": 1e-6, "completion": 5e-6, "input_cache_read": 1e-7,
                                "input_cache_write": 1.25e-6, "discount": 0.0}
    assert entry["supported_parameters"] == ["max_tokens", "reasoning", "temperature", "top_p"]
    assert (entry["tag"], entry["provider_name"], entry["quantization"]) == ("anthropic", "Anthropic", "unknown")
    json.dumps(entry)


def test_catalogue_refuses_what_it_cannot_pin():
    with pytest.raises(llm.FatalAPIError, match="0 endpoints match provider 'google'"):
        llm.catalogue_entry("anthropic/claude-haiku-5.5", "google", transport=catalogue()[0])
    with pytest.raises(llm.FatalAPIError, match="not in the OpenRouter catalogue"):
        llm.catalogue_entry("anthropic/none", "anthropic", transport=catalogue({"error": {}}, 404)[0])


def test_settings_are_compared_with_the_endpoint(tmp_path):
    entry = llm.catalogue_entry("anthropic/claude-haiku-5.5", "anthropic", transport=catalogue()[0])
    (tmp_path / "models.toml").write_text(
        '[a]\nslug = "v/a"\nprovider = "v"\nreasoning = "none"\nmax_tokens = 50\ncache = "none"\n'
        'cache_key = false\nsampling = { temperature = "not-settable", top_k = { sent = 40 }, top_p = "default" }\n',
        encoding="utf-8")
    problems = llm.settings_problems(plan.load_models(tmp_path / "models.toml")["a"], entry)
    assert problems == ["temperature is recorded as not settable, but the endpoint accepts it",
                        "top_k is recorded as sent, but the endpoint does not accept it"]
    assert llm.settings_problems(MODELS["haiku-5.5-medium"], entry) == []
    assert llm.settings_problems(MODELS["haiku-5.5-medium"], {**entry, "supported_parameters": ["max_tokens"]}) == [
        "the endpoint does not accept reasoning"]


def test_prices():
    entry = llm.catalogue_entry("anthropic/claude-haiku-5.5", "anthropic", transport=catalogue()[0])
    assert llm.list_price(entry, 1000, 100) == pytest.approx(1000 * 1.25e-6 + 100 * 5e-6)
    cached = llm.expected_price(entry, MODELS["haiku-5.5"], 800, 200, 10)
    assert cached == pytest.approx(800 * 1e-7 + 200 * 1e-6 + 10 * 5e-6)
    plain = {**entry, "pricing": {"prompt": 1e-6, "completion": 5e-6}}
    assert llm.expected_price(plain, MODELS["haiku-5.5"], 800, 200, 10) == pytest.approx(1000 * 1e-6 + 10 * 5e-6)
    assert llm.list_price(plain, 1000, 100) == pytest.approx(1000 * 1e-6 + 100 * 5e-6)
    assert llm.estimate_tokens("x" * 1000) == 400


# --------------------------------------------------------------------------------------
# Scrubbing
# --------------------------------------------------------------------------------------


PLANTED = ["alice@example.com", "sk-or-v1-deadbeef", "gen-SECRET-123", "rs_SECRET", "ENCRYPTED-BLOB", "SIG-SECRET",
           "user_2SECRETID", "C:\\Users\\alice", "org-SECRET", "req-SECRET", "fp_SECRET"]


def plant(data: dict) -> dict:
    """Put private and account-bound values into a response body, wherever a provider might."""
    data["id"] = "gen-SECRET-123"
    data["user"] = "alice@example.com"
    data["generation_id"] = "gen-SECRET-123"
    data["system_fingerprint"] = "fp_SECRET"
    data["openrouter_metadata"] = {"user_id": "user_2SECRETID", "organization": "org-SECRET", "request_id": "req-SECRET"}
    data["choices"][0]["logprobs"] = {"note": "req-SECRET"}
    message = data["choices"][0]["message"]
    message["reasoning"] = "Near the start."
    message["reasoning_details"] = [
        {"type": "reasoning.encrypted", "id": "rs_SECRET", "data": "ENCRYPTED-BLOB", "format": "x"},
        {"type": "reasoning.text", "text": "plain", "signature": "SIG-SECRET"},
        {"type": "reasoning.summary", "summary": "kept", "encrypted_data": "ENCRYPTED-BLOB"}]
    message["annotations"] = [{"type": "file", "file": {"path": "C:\\Users\\alice\\secret.txt"}}]
    message["tool_calls"] = [{"id": "rs_SECRET", "function": {"arguments": "sk-or-v1-deadbeef"}}]
    data["usage"].update(completion_tokens_details={"reasoning_tokens": 12}, cost_details={"upstream_inference_cost": 0.00007},
                         account="org-SECRET", is_byok=False)
    return data


def test_only_listed_fields_of_a_response_are_logged():
    raw = plant(response())
    before = json.dumps(raw, sort_keys=True)
    clean = llm.scrub(raw)
    assert json.dumps(raw, sort_keys=True) == before  # the original is untouched
    text = json.dumps(clean)
    for secret in PLANTED:
        assert secret not in text and secret.replace("\\", "\\\\") not in text
    assert clean == {
        "model": "anthropic/claude-haiku-5.5", "provider": "Anthropic",
        "choices": [{"finish_reason": "stop", "native_finish_reason": None, "message": {
            "role": "assistant", "content": "ANSWER: (1, 1)", "reasoning": "Near the start.",
            "reasoning_details": [{"type": "reasoning.encrypted"}, {"type": "reasoning.text", "text": "plain"},
                                  {"type": "reasoning.summary", "summary": "kept"}]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 8, "cost": 0.0001,
                  "prompt_tokens_details": {"cached_tokens": 60}, "completion_tokens_details": {"reasoning_tokens": 12},
                  "cost_details": {"upstream_inference_cost": 0.00007}}}
    # What the runner and the checks read from a response survives the reduction.
    kept, whole = llm.read_reply(clean), llm.read_reply(raw)
    assert kept == dataclasses.replace(whole, raw=clean)
    assert kept.reasoning_text and kept.reasoning_tokens == 12 and kept.cost == 0.0001
    # Bodies of any shape are reduced without failing.
    for odd in ({}, {"choices": "x", "usage": 3, "model": 5}, {"choices": [None, {"message": "x"}], "created": True},
                {"choices": [{"message": {"content": [{"type": "text", "text": "a", "id": "rs_SECRET"}, 7]}}]}):
        assert "SECRET" not in json.dumps(llm.scrub(odd))
    assert llm.scrub({"created": 1790000000, "usage": {"cost": "free", "n": {"deep": 1, "name": "x"}}}) == {
        "created": 1790000000, "usage": {"n": {"deep": 1}}}
