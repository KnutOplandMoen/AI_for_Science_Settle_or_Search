"""The queue (pipeline/run_queue.py): usage windows, refused arms and stops, locks."""
from pipeline import run_queue


def test_chatgpt_windows_are_told_apart_by_their_length_not_by_their_field():
    # A plan with a five-hour window reports it under `primary` and the week under `secondary`;
    # a plan without one reports the week under `primary`.
    with_five_hour = {"primary": {"used_percent": 90.0, "window_minutes": 300},
                      "secondary": {"used_percent": 15.0, "window_minutes": 10080}}
    week_only = {"primary": {"used_percent": 46.0, "window_minutes": 10080}}
    assert run_queue.codex_windows(with_five_hour) == {"five_hour": 90.0, "week": 15.0}
    assert run_queue.codex_windows(week_only) == {"week": 46.0}
    assert run_queue.codex_windows({"plan": None}) == {}


def test_a_pilot_record_its_folder_no_longer_backs_fails_the_arm_not_the_queue(monkeypatch):
    from pipeline import llm, run

    def refused(*args, **kwargs):
        raise llm.FatalAPIError("the pilot record does not open the gate: its folder does not verify")

    chain = run_queue.Chain.__new__(run_queue.Chain)
    chain.plan = type("Plan", (), {"arm": lambda self, name: type("Arm", (), {"model": "m"})(),
                                   "models": {"m": None}})()
    logged = []
    chain.log = logged.append
    monkeypatch.setattr(run, "find_pilot", refused)
    assert chain.pilot_state("an-arm") == ("failed", None) and "does not verify" in logged[0]


SUBSCRIPTION = """
[sub]
backend = "claude-cli"
slug = "claude-sonnet-5-5"
provider = "anthropic"
reasoning = "low"
max_tokens = 300
cache = "none"
cache_key = false
sampling = { temperature = "not-settable" }
"""

ARMS = "".join(f"""
[arm.{name}]
kind = "play"
model = "{model}"
task = "wu2018"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation"]
first_participant = 0
participants = 2
budget = 1.0
pilot_counts = true
""" for name, model in (("played", "sub"), ("paid", "fake")))


def queue_plan(tmp_path, monkeypatch):
    import fakes
    from pipeline import run

    _, runs_dir, loaded = fakes.experiment(tmp_path, ARMS, fakes.MODELS + SUBSCRIPTION)
    monkeypatch.setattr(run_queue.planning, "load_plan", lambda *args, **kwargs: loaded)
    monkeypatch.setattr(run_queue, "QUEUE", runs_dir / "_queue")
    monkeypatch.setattr(run, "RUNS", runs_dir)
    return runs_dir


def test_a_queue_with_an_arm_that_is_not_on_a_subscription_backend_is_refused_before_anything_runs(tmp_path, monkeypatch):
    import pytest

    runs_dir = queue_plan(tmp_path, monkeypatch)
    for arms in (["played", "paid"], ["played", "unlisted"]):
        with pytest.raises(SystemExit, match="the queue plays only arms of a subscription backend") as refused:
            run_queue.Chain("chain", arms)
        assert arms[1] in str(refused.value) and not (runs_dir / "_queue").exists()
    assert "paid: configuration fake is not on a subscription backend" in "\n".join(
        run_queue.refused_arms(run_queue.planning.load_plan(), ["paid", "played"]))
    run_queue.Chain("chain", ["played"])


def test_fatal_stops_are_never_resumed(tmp_path, monkeypatch):
    queue_plan(tmp_path, monkeypatch)
    chain = run_queue.Chain("chain", ["played"])
    monkeypatch.setattr(run_queue.time, "sleep", lambda seconds: (_ for _ in ()).throw(AssertionError("waited")))
    for message in ["sonnet: served by 'Other', expected 'Anthropic'",
                    "sonnet: asked for claude-sonnet-5-5, the response names 'claude-other'",
                    "sonnet: the reply contains reasoning (12 tokens) although reasoning is switched off",
                    "sonnet: the response reports no cost (500 prompt tokens, cost None)",
                    "HTTP 401: No auth credentials found", "HTTP 402: Insufficient credits",
                    "environment variable 'Openrouter' is not set",
                    "claude-cli: the request was refused: Invalid API key"]:
        commands = []
        chain.command = lambda arguments: (commands.append(arguments), (1, f"RUN STOPPED: {message}\n"))[1]
        assert chain.attempt("played", ["-m", "pipeline.run", "--arm", "played"], "main") == "failed", message
        assert len(commands) == 1 and chain.state["played"]["status"] == "failed"


def test_an_arm_is_busy_while_a_process_holds_its_lock_on_any_system(tmp_path, monkeypatch):
    from pipeline import run

    runs_dir = queue_plan(tmp_path, monkeypatch)
    chain = run_queue.Chain("chain", ["played"])
    assert not chain.busy("played")
    with run.arm_played(runs_dir, "played"):  # as `pipeline.run` or `pipeline.pilot` of the arm holds it
        assert chain.busy("played")
    assert not chain.busy("played")
    # Two queues never hold one arm.
    other = run_queue.Chain("other", ["played"])
    assert chain.lock("played") and not other.lock("played")
    chain.unlock("played")
    assert other.lock("played")
    other.unlock("played")


def test_an_arm_moved_to_a_paid_backend_after_the_queue_started_is_not_played(tmp_path, monkeypatch):
    """The plan is read again before every command: an arm whose configuration was changed to
    a paid backend while the queue ran is given up, and no command of it starts."""
    import fakes

    (tmp_path / "later").mkdir()
    _, _, changed = fakes.experiment(tmp_path / "later", ARMS.replace('model = "sub"', 'model = "fake"'),
                                     fakes.MODELS + SUBSCRIPTION)
    queue_plan(tmp_path, monkeypatch)
    chain = run_queue.Chain("chain", ["played"])
    monkeypatch.setattr(run_queue.planning, "load_plan", lambda *args, **kwargs: changed)
    commands = []
    chain.command = lambda arguments: (commands.append(arguments), (0, ""))[1]
    assert chain.attempt("played", ["-m", "pipeline.run", "--arm", "played"], "main") == "failed"
    assert not commands and "not on a subscription backend" in chain.state["played"]["detail"]


def test_every_pipeline_command_of_the_queue_asks_for_subscription_backends_only(tmp_path, monkeypatch):
    queue_plan(tmp_path, monkeypatch)
    chain = run_queue.Chain("chain", ["played"])
    started = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(run_queue.subprocess, "run", lambda command, **kwargs: (started.append(command), Done())[1])
    for arguments in (["-m", "pipeline.run", "--arm", "played"], ["-m", "pipeline.pilot", "--arm", "played"],
                      ["-m", "pipeline.run", "--resume", "runs/x"]):
        chain.command(arguments)
    assert all(command[-1] == "--subscription-only" for command in started) and len(started) == 3
