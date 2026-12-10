"""The subscription backends: how the programs are started, how their output is read, and a
whole arm played through a stand-in program. No real program is called."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

import fakes
from fakes import SMALL
from pipeline import cli, llm, pilot, plan, run, verify

FAKE = str(Path(__file__).parent / "fake_program.py")
MODELS = """
[sonnet-sub]
backend = "claude-cli"
slug = "claude-sonnet-5-5"
provider = "anthropic"
reasoning = "low"
max_tokens = 300
cache = "none"
cache_key = false
sampling = { temperature = "not-settable" }

[luna-sub]
backend = "codex-cli"
slug = "gpt-6-luna"
provider = "openai"
reasoning = "none"
max_tokens = 300
cache = "none"
cache_key = false

[terra-sub]
backend = "codex-cli"
slug = "gpt-6.1-terra"
provider = "openai"
reasoning = "high"
max_tokens = 4000
cache = "none"
cache_key = false
"""
ARM = """
[arm.{name}]
kind = "play"
model = "{model}"
task = "small"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation"]
first_participant = 0
participants = 2
budget = 1.0
pilot_counts = true
workers = 2
"""


@pytest.fixture
def tasks(monkeypatch):
    fakes.register_tasks(monkeypatch)


def models(tmp_path, text=MODELS):
    path = tmp_path / "models.toml"
    path.write_text(text, encoding="utf-8")
    return plan.load_models(path)


def client(backend, monkeypatch, **behaviour):
    """A client whose program is the stand-in, behaving as given."""
    monkeypatch.setenv("FAKE_PROGRAM", json.dumps(behaviour))
    kind = "claude" if backend == "claude-cli" else "codex"
    return cli.CLIClient(backend, program=[sys.executable, FAKE, kind], sleep=lambda seconds: None)


def entry(model):
    return {"slug": model.slug, "provider": model.provider, "backend": model.backend,
            "pricing": {"prompt": 0.0, "completion": 0.0}}


PREFIX = "Each grid has 36 tiles, arranged as 6 x 6.\n\n"


# ------------------------------------------------------------------------------- configuration


def test_backend_defaults_to_openrouter_and_is_read(tmp_path):
    loaded = models(tmp_path)
    assert loaded["sonnet-sub"].backend == "claude-cli" and loaded["sonnet-sub"].subscription
    assert plan.load_models(fakes_models(tmp_path))["fake"].backend == "openrouter"


def fakes_models(tmp_path):
    path = tmp_path / "plain.toml"
    path.write_text(fakes.MODELS, encoding="utf-8")
    return path


@pytest.mark.parametrize("change, message", [
    ('cache = "none"', 'cache = "marker"'),
    ('reasoning = "low"', 'reasoning = "minimal"'),
    ('reasoning = "low"', 'reasoning = "none"'),  # Claude Code cannot switch reasoning off
    ('sampling = { temperature = "not-settable" }', "sampling = { temperature = { sent = 0.7 } }"),
    ('backend = "claude-cli"', 'backend = "telepathy"'),
])
def test_what_a_program_cannot_do_is_refused(tmp_path, change, message):
    assert change in MODELS
    with pytest.raises(plan.PlanError):
        models(tmp_path, MODELS.replace(change, message, 1))


def test_request_body_has_the_blocks_of_the_message_and_how_the_program_is_started(tmp_path):
    loaded = models(tmp_path)
    body = llm.request_body(loaded["sonnet-sub"], "FIXED\n\n", "STATE", "RECORD\n\n")
    assert [block["text"] for block in body["messages"][0]["content"]] == ["FIXED\n\n", "RECORD\n\n", "STATE"]
    assert cli.prompt_text(body) == "FIXED\n\nRECORD\n\nSTATE"
    assert body["backend"] == "claude-cli" and body["model"] == "claude-sonnet-5-5"
    arguments = body["arguments"]
    assert arguments[arguments.index("--tools") + 1] == "" and arguments[arguments.index("--system-prompt") + 1] == ""
    assert arguments[arguments.index("--effort") + 1] == "low"
    assert body["environment"] == {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "300"}
    codex = llm.request_body(loaded["terra-sub"], "FIXED\n\n", "STATE")
    assert len(codex["messages"][0]["content"]) == 2
    assert 'model_reasoning_effort="high"' in codex["arguments"] and codex["instructions"] == cli.INSTRUCTIONS
    assert not any("/" in a or "\\" in a for a in codex["arguments"] if "instructions_file" in a)
    settings = llm.request_settings(loaded["terra-sub"])
    assert "messages" not in settings and settings["backend"] == "codex-cli"


def test_openrouter_request_takes_a_context_block_too(tmp_path):
    model = plan.load_models(fakes_models(tmp_path))["fake"]
    plain = llm.request_body(model, "FIXED", "STATE")
    assert len(plain["messages"][0]["content"]) == 2
    body = llm.request_body(model, "FIXED", "STATE", "RECORD")
    first, middle, last = body["messages"][0]["content"]
    assert (first["text"], middle["text"], last["text"]) == ("FIXED", "RECORD", "STATE")
    assert "cache_control" in first and "cache_control" in middle and "cache_control" not in last


# ------------------------------------------------------------------------------- one call


def test_claude_call_is_started_clean_and_read(tmp_path, monkeypatch):
    record = tmp_path / "calls.jsonl"
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "an-editor")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://elsewhere")
    model = models(tmp_path)["sonnet-sub"]
    api = client("claude-cli", monkeypatch, record=str(record), five_hour=0.31)
    reply = api.complete(llm.request_body(model, PREFIX, "STATE"))
    llm.check_reply(model, reply, cli.PROVIDERS[model.backend])
    assert reply.text.startswith("ANSWER: (") and reply.model == "claude-sonnet-5-5" and reply.provider == "anthropic"
    assert (reply.prompt_tokens, reply.cached_tokens, reply.output_tokens, reply.reasoning_tokens) == (702, 600, 8, 0)
    assert reply.cost == 0.0 and reply.raw["notional_cost"] == 0.002 and reply.finish_reason == "stop"
    assert reply.stop is None and api.usage["five_hour"] == 0.31 and not reply.tool_use
    (call,) = [json.loads(line) for line in record.read_text().splitlines()]
    assert call["prompt"] == PREFIX + "STATE" and call["cwd_entries"] == []
    assert call["environment"] == {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "300"}
    assert "secret-session" not in json.dumps(reply.raw) and str(api.folder) not in json.dumps(reply.raw)
    assert Path(__file__).resolve().parent.parent not in api.folder.resolve().parents


def test_codex_call_is_read_and_its_instruction_file_holds_one_line(tmp_path, monkeypatch):
    record = tmp_path / "calls.jsonl"
    model = models(tmp_path)["terra-sub"]
    api = client("codex-cli", monkeypatch, record=str(record), thinking=40)
    reply = api.complete(llm.request_body(model, PREFIX, "STATE"))
    llm.check_reply(model, reply, cli.PROVIDERS[model.backend])
    assert reply.model == "gpt-6.1-terra" and reply.raw["model_reported"] is False and reply.provider == "openai"
    assert (reply.prompt_tokens, reply.cached_tokens, reply.output_tokens, reply.reasoning_tokens) == (3800, 3400, 52, 40)
    assert not reply.tool_use and reply.raw["notices"] == ["Code Mode is unavailable"]
    (call,) = [json.loads(line) for line in record.read_text().splitlines()]
    path = next(a for a in call["arguments"] if a.startswith("model_instructions_file=")).split("=", 1)[1]
    assert Path(json.loads(path)).read_text() == cli.INSTRUCTIONS and call["arguments"][-2:] == ["--json", "-"]
    assert "secret-thread" not in json.dumps(reply.raw)


@pytest.mark.parametrize("backend", ["claude-cli", "codex-cli"])
def test_a_reply_that_calls_a_tool_is_void(tmp_path, monkeypatch, backend):
    model = models(tmp_path)["sonnet-sub" if backend == "claude-cli" else "terra-sub"]
    reply = client(backend, monkeypatch, tool=True).complete(llm.request_body(model, PREFIX, "STATE"))
    assert reply.tool_use
    with pytest.raises(llm.FatalAPIError, match="called a tool"):
        llm.check_reply(model, reply, cli.PROVIDERS[model.backend])


def test_reasoning_although_switched_off_is_void_and_the_wrong_model_too(tmp_path, monkeypatch):
    quiet = models(tmp_path)["luna-sub"]  # Codex can be told not to reason
    thinking = client("codex-cli", monkeypatch, thinking=150).complete(llm.request_body(quiet, PREFIX, "STATE"))
    assert thinking.reasoning_tokens == 150
    with pytest.raises(llm.FatalAPIError, match="reasoning"):
        llm.check_reply(quiet, thinking, cli.PROVIDERS[quiet.backend])
    model = models(tmp_path)["sonnet-sub"]  # an effort allows reasoning: the tokens are logged, the reply is data
    allowed = client("claude-cli", monkeypatch, thinking=150).complete(llm.request_body(model, PREFIX, "STATE"))
    llm.check_reply(model, allowed, cli.PROVIDERS[model.backend])
    assert allowed.reasoning_tokens == 150
    other = client("claude-cli", monkeypatch, model="claude-haiku-5-5").complete(llm.request_body(model, PREFIX, "S"))
    with pytest.raises(llm.FatalAPIError, match="claude-haiku-5-5"):
        llm.check_reply(model, other, cli.PROVIDERS[model.backend])


def test_email_addresses_never_reach_the_reply(tmp_path, monkeypatch):
    model = models(tmp_path)["sonnet-sub"]
    reply = client("claude-cli", monkeypatch, text="write to someone@example.org\nANSWER: (1, 2)").complete(
        llm.request_body(model, PREFIX, "STATE"))
    assert "example.org" not in json.dumps(reply.raw) and reply.text == "write to <email>\nANSWER: (1, 2)"


@pytest.mark.parametrize("backend", ["claude-cli", "codex-cli"])
def test_a_reached_usage_limit_stops_and_is_never_a_reply(tmp_path, monkeypatch, backend):
    model = models(tmp_path)["sonnet-sub" if backend == "claude-cli" else "terra-sub"]
    api = client(backend, monkeypatch, error="You've hit your usage limit. Try again at 13:20.")
    with pytest.raises(llm.FatalAPIError, match="usage limit"):
        api.complete(llm.request_body(model, PREFIX, "STATE"))


def test_transient_failures_are_tried_again_and_recorded(tmp_path, monkeypatch):
    model = models(tmp_path)["sonnet-sub"]
    counter = tmp_path / "failures"
    counter.write_text("2")
    reply = client("claude-cli", monkeypatch, fail_file=str(counter)).complete(llm.request_body(model, PREFIX, "S"))
    assert len(reply.retries) == 2 and "connection reset" in reply.retries[0] and reply.text.startswith("ANSWER")
    counter.write_text("1000")
    api = client("claude-cli", monkeypatch, fail_file=str(counter))
    api.patience_s = 5.0
    with pytest.raises(llm.GaveUp):
        api.complete(llm.request_body(model, PREFIX, "S"))


def test_what_a_failed_try_logs_holds_no_path_id_or_address(tmp_path, monkeypatch):
    model = models(tmp_path)["sonnet-sub"]
    counter = tmp_path / "failures"
    counter.write_text("1")
    said = ("Error: could not read /Users/someone/.claude/settings.json for session "
            "11111111-2222-3333-4444-555555555555 of someone@example.org")
    reply = client("claude-cli", monkeypatch, fail_file=str(counter), stderr=said).complete(
        llm.request_body(model, PREFIX, "S"))
    (why,) = reply.retries
    assert "exit code 1" in why and "could not read <path> for session <id> of <email>" in why
    for secret in ("someone", "11111111", "secret-session", str(tmp_path)):
        assert secret not in why


@pytest.mark.parametrize("message, fatal", [
    ("You've hit your usage limit. Try again at 13:20.", True),
    ("You are out of extra usage.", True),
    ("Rate limit reached for requests. Please try again in 1.2s.", False),
    ("Overloaded", False),
    ("stream disconnected before completion", False),
    ("Unsupported value: 'minimal' is not supported with the 'gpt-6-luna' model.", True),
])
def test_which_failures_end_a_run_and_which_are_tried_again(message, fatal):
    assert cli._classify(message).fatal is fatal


def test_codex_reads_why_the_turn_failed_not_a_passing_notice(tmp_path, monkeypatch):
    model = models(tmp_path)["terra-sub"]
    api = client("codex-cli", monkeypatch, notice="Reconnecting... 1/5", error="You've hit your usage limit.")
    with pytest.raises(llm.FatalAPIError, match="usage limit"):
        api.complete(llm.request_body(model, PREFIX, "STATE"))


def test_codex_output_above_the_recorded_limit_is_not_a_truncated_reply(tmp_path, monkeypatch):
    model = models(tmp_path)["terra-sub"]
    reply = client("codex-cli", monkeypatch, output=9012).complete(llm.request_body(model, PREFIX, "STATE"))
    line = {"finish_reason": reply.finish_reason, "tokens": {"output": reply.output_tokens},
            "request": llm.request_body(model, PREFIX, "STATE")}
    assert reply.output_tokens == 9012 > model.max_tokens and not run.at_limit(line, model.max_tokens)
    claude = {"finish_reason": "stop", "tokens": {"output": 9012}, "request": {"backend": "claude-cli"}}
    assert run.at_limit(claude, 4000) and run.at_limit({**line, "finish_reason": "length"}, model.max_tokens)


def test_patience_counts_the_time_of_failed_tries(tmp_path, monkeypatch):
    model = models(tmp_path)["sonnet-sub"]
    counter = tmp_path / "failures"
    counter.write_text("1000")
    api = client("claude-cli", monkeypatch, fail_file=str(counter))
    api.patience_s = 0.0  # the first failed try already took longer than this
    with pytest.raises(llm.GaveUp, match="1 tries"):
        api.complete(llm.request_body(model, PREFIX, "S"))


@pytest.mark.parametrize("behaviour, reason", [
    ({"five_hour": 0.70}, "five-hour"), ({"seven_day": 0.95}, "weekly"), ({"overage": True}, "extra usage")])
def test_usage_at_the_cap_is_reported_with_the_reply_and_refuses_the_next_call(tmp_path, monkeypatch, behaviour, reason):
    model = models(tmp_path)["sonnet-sub"]
    api = client("claude-cli", monkeypatch, **behaviour)
    reply = api.complete(llm.request_body(model, PREFIX, "STATE"))
    assert reply.text.startswith("ANSWER") and reason in reply.stop
    with pytest.raises(llm.FatalAPIError, match=reason):
        api.complete(llm.request_body(model, PREFIX, "STATE"))


def test_usage_caps_can_be_set_from_the_environment(monkeypatch):
    assert cli.usage_stop({"five_hour": 0.5, "seven_day": 0.5, "status": "allowed"}) is None
    monkeypatch.setenv("PIPELINE_FIVE_HOUR_CAP", "0.4")
    assert "five-hour" in cli.usage_stop({"five_hour": 0.5, "seven_day": 0.5, "status": "allowed"})
    assert "status" in cli.usage_stop({"status": "rejected"})


# ------------------------------------------------------------------------------- a whole arm


@pytest.mark.parametrize("name, backend", [("sonnet-sub", "claude-cli"), ("terra-sub", "codex-cli")])
def test_arm_end_to_end_through_a_program(tmp_path, tasks, monkeypatch, name, backend):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, ARM.format(name="main", model=name), MODELS)
    model = loaded.models[name]
    api = client(backend, monkeypatch, thinking=30 if model.reasons else 0)
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api, entry=entry(model), runs_dir=runs_dir,
                                        plan_dir=plan_dir)
    assert record["ok"], record["checks"]
    run_dir = run.run_arm("main", plan=loaded, client=api, entry=entry(model), runs_dir=runs_dir, plan_dir=plan_dir)
    trials = pd.read_csv(run_dir / "trials.csv")
    assert len(trials) == 8 * 15 and trials["valid"].all()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["cost"] == 0.0 and summary["calls"] == 8 * 14
    assert summary["providers"] == {cli.PROVIDERS[backend]: 8 * 14} and summary["models"] == {model.slug: 8 * 14}
    if backend == "claude-cli":
        assert summary["notional_cost"] == pytest.approx(0.002 * 8 * 14)
    line = run.read_calls(next((run_dir / "calls").glob("*.jsonl")))[0]
    assert line["request"]["backend"] == backend and line["cost"] == 0.0
    assert "text" not in line["request"]["messages"][0]["content"][0]
    for folder in (pilot_dir, run_dir):
        report = verify.verify(folder)
        assert report.ok, report.text()


def test_a_run_stops_at_the_usage_cap_keeps_the_call_and_resumes(tmp_path, tasks, monkeypatch):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, ARM.format(name="main", model="sonnet-sub"), MODELS)
    model, arm = loaded.models["sonnet-sub"], loaded.arm("main")
    _, record = pilot.run_pilot("main", plan=loaded, client=client("claude-cli", monkeypatch, five_hour=0.1),
                                entry=entry(model), runs_dir=runs_dir, plan_dir=plan_dir)
    units = [unit for unit in run.Play.units(arm, runs_dir) if run.Play.label(unit) != record["unit"]]
    run_dir = run.start_arm_run(arm, model, entry(model), runs_dir=runs_dir, plan_dir=plan_dir, tag="cap",
                                units=units, pilot=record)
    with pytest.raises(llm.FatalAPIError, match="five-hour"):
        run.play_run(run_dir, plan=loaded, client=client("claude-cli", monkeypatch, five_hour=0.9), workers=1)
    logged = run.run_calls(run_dir)
    assert len(logged) == 1 and not logged[0]["void"] and "five-hour" in logged[0]["guard"]
    assert logged[0]["parse"]["tile"] is not None and not (run_dir / "trials.csv").exists()
    run.play_run(run_dir, plan=loaded, client=client("claude-cli", monkeypatch, five_hour=0.1))
    # the participant who is not the pilot's (which counts as data): 8 rounds of 14 clicks
    assert len(pd.read_csv(run_dir / "trials.csv")) == 8 * 15
    assert len(run.run_calls(run_dir)) == 8 * 14
    assert verify.verify(run_dir).ok


def test_the_context_record_carries_the_hash_of_what_the_program_adds(monkeypatch):
    captured = {"backend": "claude-cli", "texts": [{"role": "system", "text": "a line the program adds"}]}
    monkeypatch.setattr(cli, "sent_context", lambda model: dict(captured))
    record = cli.context_record(object())
    blob = json.dumps(captured, sort_keys=True, ensure_ascii=False).encode("utf-8")
    assert record == {**captured, "sha256": hashlib.sha256(blob).hexdigest()}


def test_a_subscription_pilot_whose_process_died_mid_call_passes_when_resumed(tmp_path, tasks, monkeypatch):
    """The process ends while the program runs a call: the intent line has no outcome. The
    request is counted (at cost 0), not judged as a call served otherwise than asked."""
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, ARM.format(name="main", model="sonnet-sub"), MODELS)
    model = loaded.models["sonnet-sub"]
    api = client("claude-cli", monkeypatch)
    complete, made = api.complete, {"n": 0}

    def dying(body, on_failure=None, timeout_s=None, on_send=None):
        made["n"] += 1
        if made["n"] == 5:
            on_send()
            raise KeyboardInterrupt("the process ended while the program was running")
        return complete(body, on_failure=on_failure, timeout_s=timeout_s, on_send=on_send)

    api.complete = dying
    with pytest.raises(KeyboardInterrupt):
        pilot.run_pilot("main", plan=loaded, client=api, entry=entry(model), runs_dir=runs_dir, plan_dir=plan_dir)
    pilot_dir = next(folder for folder in runs_dir.iterdir() if folder.name.endswith("_pilot"))
    api.complete = complete
    record = pilot.complete_pilot(pilot_dir, plan=loaded, client=api, runs_dir=runs_dir)
    assert record["ok"], record["checks"]
    assert "1 request(s) without an outcome on record" in record["checks"]["served"]["detail"]
    lost = [line for line in run.run_calls(pilot_dir) if line.get("lost")]
    assert len(lost) == 1 and lost[0]["cost"] == 0.0
