"""The runner, the pilot gate and the reference agents.

Paid runs are played against a fake API (an injected transport); no test touches the network.
"""
import getpass
import hashlib
import json
import re
import shutil
import threading
import time

import fakes
import httpx
import numpy as np
import pandas as pd
import pytest

from pipeline import agents, llm, pilot, plan, prompt, run, task, verify
from pipeline.task import WU2018, Round, grid_task, make_participant

TINY = grid_task((4, 4), horizons=(3, 2), pool_size=12, name="tiny")
TINY_3D = grid_task((3, 3, 3), horizons=(2,), pool_size=12, name="tiny-3d")
CALLS_PER_PARTICIPANT = 4 * 3 + 4 * 2  # clicks of a participant of TINY
KEY = "sk-test-0123456789"
ENTRY = {"slug": "vendor/fake-1", "provider": "vendor", "tag": "vendor", "provider_name": "Vendor",
         "quantization": None, "context_length": 100000, "max_completion_tokens": 1000,
         "supported_parameters": ["max_tokens", "reasoning"],
         "pricing": {"prompt": 1e-6, "completion": 5e-6, "input_cache_read": 1e-7, "input_cache_write": 1.25e-6}}

MODELS = """
[fake]
slug = "vendor/fake-1"
provider = "vendor"
reasoning = "none"
max_tokens = 100
cache = "marker"
cache_key = true
"""

ARM = """
[arm.{name}]
kind = "play"
model = "fake"
task = "{task}"
prompt = "standard"
reply = "{reply}"
structure = "structured"
cells = ["rough/accumulation", "smooth/maximization"]
first_participant = 0
participants = 2
budget = {budget}
pilot_counts = {pilot_counts}
workers = 2
"""


class FakeAPI:
    """A stand-in for the API whose reply depends only on the request and on how often the
    same request was seen, so that an interrupted and an uninterrupted run get the same replies.

    Of all states, about one in nine never gets a valid reply and one in five gets an
    out-of-range reply the first time it is asked. `fail_after` makes every call after that
    many answer 402; `change` edits a response body before it is sent.
    """

    def __init__(self, shape, fail_after=None, change=None, cost=0.0001, valid_only=False):
        self.shape, self.fail_after, self.change, self.cost = shape, fail_after, change, cost
        self.valid_only = valid_only
        self.seen: dict[str, int] = {}
        self.prefixes: set[str] = set()
        self.answered = 0
        self.lock = threading.Lock()
        self.transport = httpx.MockTransport(self.handle)

    def client(self) -> llm.Client:
        return llm.Client(key=KEY, transport=self.transport, sleep=lambda seconds: None)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert KEY not in request.content.decode()
        (message,) = body["messages"]
        first, second = message["content"]
        digest = hashlib.sha256((first["text"] + second["text"]).encode()).hexdigest()
        with self.lock:
            if self.fail_after is not None and self.answered >= self.fail_after:
                return httpx.Response(402, json={"error": {"message": "Insufficient credits"}})
            self.answered += 1
            times = self.seen[digest] = self.seen.get(digest, 0) + 1
            cached = first["text"] in self.prefixes
            self.prefixes.add(first["text"])
        h = int(digest[:12], 16)
        tile = "(" + ", ".join(str(1 + (h >> (8 * i)) % size) for i, size in enumerate(self.shape)) + ")"
        if not self.valid_only and h % 9 == 0:
            text = "I would rather not choose."
        elif not self.valid_only and h % 5 == 0 and times == 1:
            text = "ANSWER: (" + ", ".join(["99"] * len(self.shape)) + ")"
        else:
            text = f"ANSWER: {tile}"
        data = {"id": f"gen-{digest[:10]}", "model": body["model"], "provider": "Vendor",
                "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 8, "cost": self.cost,
                          "prompt_tokens_details": {"cached_tokens": 400 if cached else 0},
                          "completion_tokens_details": {"reasoning_tokens": 0}}}
        if self.change is not None:
            self.change(data, self.answered)
        return httpx.Response(200, json=data)


@pytest.fixture(autouse=True)
def gate(request, monkeypatch):
    """Most tests start a run folder directly, without a pilot. The pilot gate of `play_run`
    stays in force only for tests with `pilot` or `gate` in their name."""
    if not any(word in request.node.name for word in ("pilot", "gate")):
        monkeypatch.setattr(run, "require_pilot", lambda *args, **kwargs: None)


@pytest.fixture
def tasks(monkeypatch):
    monkeypatch.setitem(task.TASKS, TINY.name, TINY)
    monkeypatch.setitem(task.TASKS, TINY_3D.name, TINY_3D)


def experiment(tmp_path, name="main", task_name="tiny", reply="answer-only", budget=1.0, pilot_counts="true",
               models=MODELS, more=""):
    """An experiment folder with one arm (and whatever `more` adds to plan.toml); returns
    (plan directory, runs directory, plan)."""
    plan_dir = tmp_path / "experiment"
    plan_dir.mkdir(exist_ok=True)
    (plan_dir / "models.toml").write_text(models, encoding="utf-8")
    (plan_dir / "plan.toml").write_text(
        ARM.format(name=name, task=task_name, reply=reply, budget=budget, pilot_counts=pilot_counts) + more,
        encoding="utf-8")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(exist_ok=True)
    return plan_dir, runs_dir, plan.load_plan(plan_dir)


def start(plan_dir, runs_dir, loaded, tag="main", **kwargs):
    arm = loaded.arm("main")
    return run.start_arm_run(arm, loaded.models[arm.model], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir,
                             tag=tag, **kwargs)


def calls_of(run_dir):
    return [line for log in sorted((run_dir / "calls").glob("*.jsonl")) for line in run.read_calls(log)]


def question(call):
    return call["kind"], call["round"], call["click"], call["attempt"]


def reply_text(call):
    return call["response"]["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------------------
# Playing a participant
# --------------------------------------------------------------------------------------


class Scripted(agents.Agent):
    """Answers from a list; None stands for an invalid reply."""

    name = "scripted"

    def __init__(self, answers):
        self.answers = list(answers)

    def choose(self, round_state):
        return self.answers.pop(0) if self.answers else 0


def test_three_invalid_replies_in_a_row_end_the_round():
    participant = make_participant(TINY, "rough", 0)
    first_horizon = participant.rounds[0].horizon
    # Round 0: one click after two invalid replies, then three invalid replies.
    rows = run.play_participant(participant, "accumulation", Scripted([None, None, 5, None, None, None]))
    frame = run.trials_frame(rows)
    first = frame[frame["round"] == 0]
    assert first["click"].tolist() == [0, 1, 2]
    assert first["attempts"].tolist() == [0, 3, 3]
    assert first["valid"].tolist() == [True, True, False]
    assert first["tile"].tolist()[:2] == [participant.rounds[0].start, 5] and pd.isna(first["tile"].iloc[2])
    assert first["round_ended_early"].all() and first_horizon > 2
    rest = frame[frame["round"] > 0]
    assert not rest["round_ended_early"].any() and rest["valid"].all()
    assert (rest.groupby("round")["click"].max() == rest.groupby("round")["horizon"].first()).all()
    assert (rest[rest["click"] > 0]["attempts"] == 1).all()


def test_trial_rows_follow_the_round_state():
    participant = make_participant(TINY, "smooth", 3, "shuffled")
    frame = run.trials_frame(run.play_participant(participant, "maximization", agents.RandomAgent()))
    assert list(frame.columns) == run.TRIAL_COLUMNS
    assert len(frame) == CALLS_PER_PARTICIPANT + 8
    assert (frame["shape"] == "4x4").all() and (frame["structure"] == "shuffled").all()
    assert (frame["agent"] == "random").all() and (frame["participant"] == 3).all()
    for round_plan in participant.rounds:
        rows = frame[frame["round"] == round_plan.index]
        replay = Round(TINY, round_plan)
        for tile in rows["tile"].tolist()[1:]:
            replay.choose(int(tile))
        assert rows["z"].tolist() == [observation.z for observation in replay.history]
        assert rows["shown"].tolist() == [observation.shown for observation in replay.history]
        assert np.allclose(rows["z_true"], [observation.z_true for observation in replay.history], atol=1e-4)
        assert (rows["env_id"] == round_plan.env_id).all() and (rows["scale"] == round_plan.scale).all()


# --------------------------------------------------------------------------------------
# Reference agents
# --------------------------------------------------------------------------------------


def play(spec, env_class, k, agent, goal="accumulation"):
    return run.trials_frame(run.play_participant(make_participant(spec, env_class, k), goal, agent))


def test_random_agent_is_reproducible():
    first, again = play(WU2018, "rough", 4, agents.RandomAgent()), play(WU2018, "rough", 4, agents.RandomAgent())
    pd.testing.assert_frame_equal(first, again)
    other = play(WU2018, "rough", 5, agents.RandomAgent())
    assert first["tile"].tolist() != other["tile"].tolist()
    assert first["tile"].nunique() > 60


def test_agent_stream_is_keyed_by_agent_and_round():
    participant = make_participant(WU2018, "rough", 4)
    agent = agents.RandomAgent()
    agent.begin(participant, "accumulation")
    first, second = Round(WU2018, participant.rounds[0]), Round(WU2018, participant.rounds[1])
    expected = task.stream(WU2018, "rough", 4, "agent", "random", 1).integers(WU2018.n_tiles)
    agent.choose(first)
    assert agent.choose(second) == expected
    assert agent.rng(second) is agent.rng(second) and agent.rng(first) is not agent.rng(second)


def test_agents_meet_identical_rounds():
    random_trials = play(WU2018, "smooth", 1, agents.RandomAgent())
    gp_trials = play(WU2018, "smooth", 1, agents.make_agent("oracle"))
    starts = [trials[trials["click"] == 0][["round", "tile", "z", "shown", "env_id", "scale", "horizon"]]
              .reset_index(drop=True) for trials in (random_trials, gp_trials)]
    pd.testing.assert_frame_equal(*starts)
    assert random_trials["tile"].tolist() != gp_trials["tile"].tolist()
    clicks = [trials[trials["click"] > 0]["z"].mean() for trials in (random_trials, gp_trials)]
    assert clicks[1] > clicks[0] + 10  # knowing the smoothness pays


def test_oracle_is_reproducible_and_breaks_ties_with_its_stream():
    first = play(TINY, "smooth", 0, agents.make_agent("oracle"))
    pd.testing.assert_frame_equal(first, play(TINY, "smooth", 0, agents.make_agent("oracle")))
    assert (first["agent"] == "oracle").all()


def test_model_agent_samples_from_the_model():
    params = {"lambda": 1.0, "beta": 0.5, "tau": 0.01}
    agent = agents.ModelAgent("GP*-ucb", params)
    assert agent.name == "model:GP*-ucb"
    first = play(TINY, "smooth", 2, agent)
    pd.testing.assert_frame_equal(first, play(TINY, "smooth", 2, agents.ModelAgent("GP*-ucb", params)))
    greedy = first[first["click"] > 0]["z"].mean()
    assert greedy > play(TINY, "smooth", 2, agents.RandomAgent()).query("click > 0")["z"].mean()
    per_round = agents.ModelAgent("local-search", [{"tau": 0.05}] * 8, name="model:steps")
    assert len(play(TINY, "smooth", 2, per_round)) == len(first)
    with pytest.raises(KeyError, match="unknown model"):
        agents.ModelAgent("GP-magic", params)


def test_human_model_uses_published_parameters_of_one_participant():
    from pipeline.human import published_fits

    agent = agents.make_agent("human-model")
    trials = play(WU2018, "rough", 1, agent, goal="maximization")
    assert len(trials) == 8 + 240 and (trials["agent"] == "human-model").all()
    fits = published_fits()
    own = fits[(fits["participant"] == agent.human_participant) & (fits["model"] == "GP*-ucb")]
    assert set(own["env_class"]) == {"rough"} and set(own["goal"]) == {"maximization"}
    # Round r takes the fold of its horizon and of its position among the rounds of that horizon.
    seen = {}
    for r, (round_plan, params) in enumerate(zip(agent.plan.rounds, agent.params)):
        seen[round_plan.horizon] = seen.get(round_plan.horizon, 0) + 1
        assert agent.folds[r] == (round_plan.horizon, seen[round_plan.horizon])
        row = own[(own["horizon"] == round_plan.horizon) & (own["fold"] == seen[round_plan.horizon])].iloc[0]
        assert params == {"lambda": row["lambda"], "beta": row["beta"], "tau": row["tau"]}
    assert sorted(agent.folds) == [(h, j) for h in (20, 40) for j in (1, 2, 3, 4)]
    with pytest.raises(ValueError, match="unknown agent"):
        agents.make_agent("clairvoyant")


def test_human_model_on_a_humans_own_rounds_uses_that_humans_fits():
    from pipeline.human import human_plan, published_fits

    agent = agents.make_agent("human-model")
    plan = human_plan(23)
    goal = published_fits().query("participant == 23")["goal"].iloc[0]
    agent.begin(plan, goal)
    assert agent.human_participant == 23
    own = published_fits().query("participant == 23 and model == 'GP*-ucb'")
    for r, params in enumerate(agent.params):
        row = own[own["round"] == r].iloc[0]  # the fold in which this very round was held out
        assert agent.folds[r] == (row["horizon"], row["fold"]) == (plan.rounds[r].horizon, agent.folds[r][1])
        assert params == {"lambda": row["lambda"], "beta": row["beta"], "tau": row["tau"]}
    other = next(g for g in WU2018.goals if g != goal)
    with pytest.raises(ValueError, match="human participant 23 is of class and goal"):
        agents.make_agent("human-model").begin(plan, other)


def test_reference_agents_play_the_recorded_rounds_of_humans(tmp_path, monkeypatch, capsys):
    from pipeline import human

    monkeypatch.setattr(run, "RUNS", tmp_path)
    run.main(["--agent", "human-model", "--rounds", "human", "--first-participant", "7", "--participants", "2",
              "--tag", "own"])
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    config = run.read_config(run_dir)
    people = human.participant_rounds()
    assert config["rounds"] == "human" and [unit[2] for unit in config["units"]] == [7, 8]
    trials = pd.read_csv(run_dir / "trials.csv")
    starts = trials[trials["click"] == 0].reset_index(drop=True)
    recorded = people[people["participant"].isin([7, 8])].sort_values(["participant", "round"]).reset_index(drop=True)
    for ours, theirs in (("tile", "start_tile"), ("env_id", "env_id"), ("scale", "scale"), ("horizon", "horizon"),
                         ("env_class", "env_class"), ("goal", "goal")):
        assert starts[ours].tolist() == recorded[theirs].tolist()
    assert len(trials) == 2 * 248 and (trials["agent"] == "human-model").all()
    classes = sorted(set(recorded["env_class"]))
    assert sorted(np.load(run_dir / "landscapes.npz").files) == classes
    assert verify.verify(run_dir, units=False).ok
    with pytest.raises(ValueError, match="human rounds need task wu2018 and structure structured"):
        run.start_reference_run("random", WU2018, ["rough"], ["accumulation"], "shuffled", 1, 1,
                                runs_dir=tmp_path, rounds="human")
    with pytest.raises(ValueError, match="there is no human participant 81"):
        run.start_reference_run("random", WU2018, list(WU2018.classes), list(WU2018.goals), "structured", 2, 80,
                                runs_dir=tmp_path, rounds="human")


# --------------------------------------------------------------------------------------
# A paid arm against the fake API
# --------------------------------------------------------------------------------------


def test_arm_end_to_end_with_pilot(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape)
    with pytest.raises(llm.FatalAPIError, match="no passed pilot"):
        run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert api.answered == 0 and sorted(path.name for path in runs_dir.iterdir()) == ["_locks", "lock"]  # no run folder was made

    api.valid_only = True  # the pilot participant answers readably; a pilot of unreadable replies fails
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert record["ok"] and (pilot_dir / "pilot_ok.json").exists()
    api.valid_only = False
    run_dir = run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir,
                          plan_dir=plan_dir)

    # Folder contents.
    assert {p.name for p in run_dir.iterdir()} == {
        "config.json", "prefixes", "calls", "landscapes.npz", "trials.csv", "summary.json", "lock"}
    assert (run_dir / "lock").read_bytes() == b"" and (runs_dir / "lock").read_bytes() == b""
    config = run.read_config(run_dir)
    assert config["arm"]["name"] == "main" and config["configuration"]["slug"] == "vendor/fake-1"
    assert config["catalogue"] == ENTRY and config["kind"] == "play"
    assert config["prompt"]["sha256"] == prompt.prompt_hash("standard")
    assert config["plan_hash"] == plan.plan_hash(plan_dir)
    assert set(config["versions"]) == {"python", "numpy", "pandas", "httpx"}
    assert config["pilot"] == {"run_id": pilot_dir.name, "unit": "rough_accumulation_p000", "counts_as_data": True}
    # The pilot participant counts as data and is not played again.
    assert config["units"] == [["rough", "accumulation", 1], ["smooth", "maximization", 0], ["smooth", "maximization", 1]]
    assert sorted(p.name for p in (run_dir / "calls").iterdir()) == [
        "rough_accumulation_p001.jsonl", "smooth_maximization_p000.jsonl", "smooth_maximization_p001.jsonl"]

    # Nothing private in any text file of either folder.
    for folder in (pilot_dir, run_dir):
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix != ".npz":
                text = path.read_text(encoding="utf-8")
                assert KEY not in text and str(tmp_path) not in text and str(run.ROOT) not in text
                assert getpass.getuser() not in text and "gen-" not in text

    # Landscapes and prefixes.
    stored = np.load(run_dir / "landscapes.npz")
    assert set(stored.files) == {"rough", "smooth"}
    assert np.array_equal(stored["rough"], task.pool(TINY, "rough")) and stored["rough"].shape == (12, 4, 4)
    prefixes = sorted((run_dir / "prefixes").iterdir())
    assert len(prefixes) == 3
    for path in prefixes:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem

    # The call log.
    calls = calls_of(run_dir)
    line = calls[0]
    assert set(line) == {"time", "kind", "unit", "round", "click", "attempt", "request", "response", "provider",
                         "model", "tokens", "cost", "reserved", "finish_reason", "seconds", "retries", "parse", "void", "guard"}
    assert line["time"].endswith("+00:00") and line["kind"] == "decision"
    assert (line["unit"], line["round"], line["click"], line["attempt"]) == ("rough_accumulation_p001", 0, 1, 1)
    first, second = line["request"]["messages"][0]["content"]
    assert set(first) == {"type", "sha256", "file", "cache_control"}
    assert (run_dir / first["file"]).read_text(encoding="utf-8") == prompt.render_prefix(
        make_participant(TINY, "rough", 1), "accumulation")
    assert second["text"].startswith("This is grid 1 of 8.")
    assert line["request"]["provider"] == {"order": ["vendor"], "allow_fallbacks": False, "require_parameters": True}
    assert set(line["tokens"]) == {"prompt", "cached", "output", "reasoning"}
    assert "id" not in line["response"] and line["response"]["usage"]["cost"] == line["cost"]
    assert set(line["parse"]) == {"tile", "reason", "strict"}
    assert not any(c["void"] or c["guard"] for c in calls)

    # Trials agree with the log.
    trials = pd.read_csv(run_dir / "trials.csv")
    assert list(trials.columns) == run.TRIAL_COLUMNS and (trials["agent"] == "llm:fake").all()
    assert len(trials.drop_duplicates(["env_class", "goal", "participant"])) == 3
    valid_calls = sum(c["parse"]["tile"] is not None for c in calls)
    assert valid_calls == int((trials["valid"] & (trials["click"] > 0)).sum())
    assert len(calls) == int(trials["attempts"].sum())
    ended = trials[trials["round_ended_early"]]
    assert len(ended) > 0 and (trials["attempts"] > 1).any()  # the fake API produces both cases
    assert (ended.groupby(["env_class", "goal", "participant", "round"])["valid"].agg(lambda v: (~v).sum()) == 1).all()
    assert (trials[~trials["valid"]]["attempts"] == run.MAX_ATTEMPTS).all()
    by_tile = {(c["unit"], c["round"], c["click"]): c["parse"]["tile"] for c in calls if c["parse"]["tile"] is not None}
    for row in trials[trials["valid"] & (trials["click"] > 0)].itertuples():
        assert by_tile[(run.unit_name(row.env_class, row.goal, row.participant), row.round, row.click)] == row.tile

    # Summary and spending.
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["finished"] and summary["calls"] == len(calls) and summary["units"] == 3
    assert summary["cost"] == pytest.approx(0.0001 * len(calls))
    assert summary["rounds_ended_early"] == ended.drop_duplicates(["env_class", "goal", "participant", "round"]).shape[0]
    assert summary["invalid_share"] == pytest.approx(1 - valid_calls / len(calls), abs=1e-4)
    assert summary["providers"] == {"Vendor": len(calls)}
    assert run.spending(runs_dir, "main") == pytest.approx(0.0001 * api.answered)
    assert run.spending(runs_dir) == run.spending(runs_dir, "main") and run.spending(runs_dir, "other") == 0


def test_interrupted_run_resumes_to_identical_trials(tmp_path, tasks):
    plan_dir, runs_whole, loaded = experiment(tmp_path)
    whole_api = FakeAPI(TINY.shape)
    whole = start(plan_dir, runs_whole, loaded)
    run.play_run(whole, plan=loaded, client=whole_api.client())

    runs_cut = tmp_path / "runs-cut"
    runs_cut.mkdir()
    cut_api = FakeAPI(TINY.shape, fail_after=37)
    cut = start(plan_dir, runs_cut, loaded)
    with pytest.raises(llm.FatalAPIError, match="HTTP 402"):
        run.play_run(cut, plan=loaded, client=cut_api.client())
    assert not (cut / "trials.csv").exists() and not (cut / "summary.json").exists()
    assert len(calls_of(cut)) == 37  # the failure is not a line of the log

    cut_api.fail_after = None
    trials = run.play_run(cut, plan=loaded, client=cut_api.client())
    assert (cut / "trials.csv").read_bytes() == (whole / "trials.csv").read_bytes()
    assert cut_api.answered == whole_api.answered == len(calls_of(cut))  # nothing was asked twice
    assert len(trials) == len(pd.read_csv(whole / "trials.csv"))
    strip = lambda calls: [{k: v for k, v in c.items() if k not in ("time", "seconds")} for c in calls]
    key = lambda c: (c["unit"], c["round"], c["click"], c["attempt"])
    assert sorted(strip(calls_of(cut)), key=key) == sorted(strip(calls_of(whole)), key=key)

    # Resuming a finished run makes no call and changes nothing.
    before = (cut / "trials.csv").read_bytes()
    run.play_run(cut, plan=loaded, client=cut_api.client())
    assert cut_api.answered == whole_api.answered and (cut / "trials.csv").read_bytes() == before


def test_resume_refuses_a_log_that_does_not_match(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, fail_after=30)
    run_dir = start(plan_dir, runs_dir, loaded)
    with pytest.raises(llm.FatalAPIError):
        run.play_run(run_dir, plan=loaded, client=api.client())
    api.fail_after = None
    log = sorted((run_dir / "calls").glob("*.jsonl"))[0]
    original = log.read_text(encoding="utf-8")

    log.write_text(original.replace("Number of clicks left: 2", "Number of clicks left: 9", 1), encoding="utf-8")
    with pytest.raises(run.ResumeMismatch, match="the logged request differs"):
        run.play_run(run_dir, plan=loaded, client=api.client())

    lines = original.splitlines()
    first = json.loads(lines[1])  # the record line of the first call, after its intent line
    first["response"]["choices"][0]["message"]["content"] = "ANSWER: (1, 1) maybe"
    log.write_text("\n".join([lines[0], json.dumps(first), *lines[2:]]) + "\n", encoding="utf-8")
    with pytest.raises(run.ResumeMismatch, match="parsed differently"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    log.write_text(original, encoding="utf-8")

    # A log with a gap: the reply to one question is gone, replies to later ones are there.
    calls = run.read_calls(log)
    gap = next(i for i, call in enumerate(calls[:-1]) if call["parse"]["tile"] is None)
    fakes.write_calls(log, calls[:gap] + calls[gap + 1:])
    answered = api.answered
    with pytest.raises(run.ResumeMismatch, match="the log holds no reply to this question but [0-9]+ to "
                                                 "questions that come after it"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    assert api.answered == answered  # refused before any call
    log.write_text(original, encoding="utf-8")

    _, _, changed = experiment(tmp_path, reply="think-aloud", models=MODELS.replace("max_tokens = 100", "max_tokens = 900"))
    with pytest.raises(run.ResumeMismatch, match="settings of arm main"):
        run.play_run(run_dir, plan=changed, client=api.client())


def test_a_paid_reply_is_on_disk_before_it_is_parsed(tmp_path, tasks, monkeypatch):
    plan_dir, runs_whole, loaded = experiment(tmp_path)
    units = [("rough", "accumulation", 0)]
    whole_api = FakeAPI(TINY.shape)
    whole = start(plan_dir, runs_whole, loaded, units=units)
    run.play_run(whole, plan=loaded, client=whole_api.client())

    runs_dir = tmp_path / "runs-broken"
    runs_dir.mkdir()
    api = FakeAPI(TINY.shape)
    run_dir = start(plan_dir, runs_dir, loaded, units=units)
    read, parsed = run.decision_record, []

    def failing(text, shape):
        parsed.append(text)
        if len(parsed) == 4:
            raise RuntimeError("the parser failed")
        return read(text, shape)

    monkeypatch.setattr(run, "decision_record", failing)
    with pytest.raises(RuntimeError, match="the parser failed"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert len(calls) == api.answered == 4  # the reply that could not be parsed is on record
    assert [c["void"] for c in calls] == [False, False, False, None]
    assert calls[-1]["parse"] is None and calls[-1]["guard"] is None and calls[-1]["cost"] == 0.0001
    assert reply_text(calls[-1]) == parsed[-1]
    assert run.spending(runs_dir) == pytest.approx(0.0004)
    log = next((run_dir / "calls").glob("*.jsonl"))
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3 * 4 - 1  # intent, record, completion
    assert run.summarise(run_dir)["open_calls"] == 1

    # Resuming parses and checks the logged reply; it is not asked for again.
    monkeypatch.setattr(run, "decision_record", read)
    run.play_run(run_dir, plan=loaded, client=api.client())
    assert api.answered == whole_api.answered == len(calls_of(run_dir))
    assert (run_dir / "trials.csv").read_bytes() == (whole / "trials.csv").read_bytes()
    assert all(c["void"] is False for c in calls_of(run_dir))
    assert json.loads((run_dir / "summary.json").read_text())["open_calls"] == 0


def test_no_reply_can_make_the_run_fail(tmp_path, tasks):
    half_emoji = json.loads('"\\ud83d"')  # a lone surrogate, as a reply cut inside a character can hold
    odd = ["ANSWER: (" + "9" * 5000 + ", 1)", "ANSWER: (\uff11, \uff11)", "\x00 ANSWER: ((1, 1))",
           "ANSWER: (1, 1)" * 2000, "ANSWER: (1, 1) " + half_emoji]
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    inner = api.handle

    def handle(request):
        response = inner(request)
        if api.answered > len(odd):
            return response
        data = response.json()
        data["choices"][0]["message"]["content"] = odd[api.answered - 1]
        return httpx.Response(200, content=json.dumps(data).encode("ascii"))

    api.transport = httpx.MockTransport(handle)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    # Read as the parser of the published runs reads them: a number too long for any grid is out of
    # range, digits of other scripts are digits.
    assert [c["parse"]["reason"] for c in calls[:5]] == ["out_of_range", "ok", "malformed", "ok", "ok"]
    assert [reply_text(c) for c in calls[:5]] == odd  # logged and read back as received
    assert len(calls) == api.answered and len(trials)  # the run finished and wrote its trials


# --------------------------------------------------------------------------------------
# Crashes and concurrent use
# --------------------------------------------------------------------------------------


def interrupted_after(tmp_path, n_calls):
    """A whole run and, in another runs folder, the same run stopped after `n_calls` calls.
    Returns (whole run folder, stopped run folder, plan, API of the stopped run)."""
    plan_dir, runs_whole, loaded = experiment(tmp_path)
    units = [("rough", "accumulation", 0)]
    whole = start(plan_dir, runs_whole, loaded, units=units)
    run.play_run(whole, plan=loaded, client=FakeAPI(TINY.shape, valid_only=True).client())
    runs_cut = tmp_path / "runs-cut"
    runs_cut.mkdir()
    api = FakeAPI(TINY.shape, fail_after=n_calls, valid_only=True)
    cut = start(plan_dir, runs_cut, loaded, units=units)
    with pytest.raises(llm.FatalAPIError, match="HTTP 402"):
        run.play_run(cut, plan=loaded, client=api.client())
    api.fail_after = None
    return whole, cut, loaded, api


def test_a_cut_record_line_counts_as_a_lost_call_and_is_set_aside(tmp_path, tasks):
    whole, cut, loaded, api = interrupted_after(tmp_path, 10)
    log = next((cut / "calls").glob("*.jsonl"))
    lines = log.read_bytes().split(b"\n")
    # Ten calls of three lines each, then the request that was refused: its intent and its end.
    assert len(lines) == 3 * 10 + 2 + 1 and lines[-1] == b"" and b'"intent"' in lines[27] and b'"unbilled"' in lines[31]
    fragment = lines[28][:-40]  # the process died while the record line of call 10 was written
    log.write_bytes(b"\n".join(lines[:28]) + b"\n" + fragment)
    ledger = (cut.parent / run.LEDGER).read_bytes().split(b"\n")
    (cut.parent / run.LEDGER).write_bytes(b"\n".join(ledger[:9]) + b"\n")  # and before the call was booked

    # Every reader tolerates the line. The request it belonged to has no outcome on record and
    # counts as a void call at the amount reserved for it.
    reserved = json.loads(lines[27])["reserved"]
    calls, tail = run.read_log(log)
    assert len(calls) == 10 and tail == fragment.decode()
    assert calls[-1]["lost"] and calls[-1]["void"] is True and calls[-1]["cost"] == reserved > 0.004
    assert calls[-1]["failure"] == run.LOST and question(calls[-1]) == ("decision", *json.loads(lines[27])["intent"][1:])
    assert run.spending(cut.parent) == run.spending(cut.parent, "main") == pytest.approx(0.0009 + reserved)
    summary = run.summarise(cut)
    assert (summary["calls"], summary["lost_calls"], summary["unreadable_lines"]) == (10, 1, 1)
    assert summary["cost"] == pytest.approx(0.0009 + reserved, abs=1e-6)
    assert "ends in an unterminated line" in verify.verify(cut, units=False).problems[0]
    assert log.read_bytes().endswith(fragment)  # reading changed nothing

    # Resuming sets the fragment aside, asks the question again and ends with the same data.
    run.play_run(cut, plan=loaded, client=api.client())
    assert (cut / "trials.csv").read_bytes() == (whole / "trials.csv").read_bytes()
    assert api.answered == 10 + (CALLS_PER_PARTICIPANT - 9) == len(calls_of(cut))
    (aside,) = run.read_torn(log)
    assert aside["fragment"] == fragment.decode() and set(aside) == {"time", "fragment"}
    assert run.read_log(log)[1] == "" and len(log.read_bytes().splitlines()) == 3 * CALLS_PER_PARTICIPANT + 1
    assert run.spending(cut.parent) == pytest.approx(0.0001 * CALLS_PER_PARTICIPANT + reserved)
    summary = json.loads((cut / "summary.json").read_text())
    assert (summary["unreadable_lines"], summary["lost_calls"], summary["void_calls"]) == (1, 1, 1)
    assert summary["cost"] == pytest.approx(run.spending(cut.parent), abs=1e-6)
    assert verify.verify(cut, units=False).ok

    # A fragment that is in the log and set aside (a crash between the two steps) is one cut line.
    log.write_bytes(log.read_bytes() + fragment)
    assert run.unreadable_lines(cut) == 1
    log.write_bytes(log.read_bytes() + b"x")
    assert run.unreadable_lines(cut) == 2


def test_a_cut_completion_or_intent_line_costs_nothing(tmp_path, tasks):
    whole, cut, loaded, api = interrupted_after(tmp_path, 10)
    log = next((cut / "calls").glob("*.jsonl"))
    lines = log.read_bytes().split(b"\n")
    content = b"\n".join(lines[:30]) + b"\n"  # the ten calls
    log.write_bytes(content[:-30])  # the last completion line is cut
    calls, tail = run.read_log(log)
    assert len(calls) == 10 and calls[-1]["void"] is None and tail.startswith('{"completes"')
    assert run.spending(cut.parent) == pytest.approx(0.001) and run.unreadable_lines(cut) == 1
    # An intent line that was cut: its request was never sent.
    log.write_bytes(content + b'{"intent": ["decision", 3, 2')
    assert len(run.read_calls(log)) == 10 and run.spending(cut.parent) == pytest.approx(0.001)
    log.write_bytes(content[:-30])
    run.play_run(cut, plan=loaded, client=api.client())
    assert api.answered == CALLS_PER_PARTICIPANT == len(calls_of(cut))  # call 10 was not asked again
    assert (cut / "trials.csv").read_bytes() == (whole / "trials.csv").read_bytes()
    assert len(run.read_torn(log)) == 1 and run.spending(cut.parent) == pytest.approx(0.0001 * CALLS_PER_PARTICIPANT)
    # A log that holds nothing but the start of its first line.
    log.write_bytes(b'{"time": "2026')
    assert run.read_log(log) == ([], '{"time": "2026') and run.unreadable_lines(cut) == 2


class Killed(BaseException):
    """Stands for the end of the process while a request is in flight."""


def test_a_request_in_flight_when_the_process_ends_is_booked_at_its_reservation(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    inner, killed = api.handle, []

    def handle(request):
        if api.answered == 3 and not killed:
            killed.append(1)
            api.answered += 1  # the provider serves and bills the request; the reply never arrives
            raise Killed()
        return inner(request)

    api.transport = httpx.MockTransport(handle)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    with pytest.raises(Killed):
        run.play_run(run_dir, plan=loaded, client=api.client())
    log = next((run_dir / "calls").glob("*.jsonl"))
    last = json.loads(log.read_text().splitlines()[-1])
    assert set(last) == {"intent", "time", "reserved"} and last["intent"] == ["decision", 1, 1, 1]
    calls = calls_of(run_dir)
    assert len(calls) == 4 and [c["void"] for c in calls] == [False, False, False, True] and calls[-1]["lost"]
    # The request is counted, at the amount reserved for it, on disk and in the budget of this process.
    assert run.spending(runs_dir) == pytest.approx(0.0003 + last["reserved"])
    assert run.project_budget(runs_dir).spent == pytest.approx(run.spending(runs_dir))
    assert run.project_budget(runs_dir).reserved == pytest.approx(0)

    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert len(calls) == CALLS_PER_PARTICIPANT + 1 == api.answered and trials["valid"].all()
    assert question(calls[3]) == question(calls[4]) and calls[4]["void"] is False
    assert run.spending(runs_dir) == pytest.approx(0.0001 * CALLS_PER_PARTICIPANT + last["reserved"])
    assert verify.verify(run_dir, units=False).ok


def test_failed_requests_are_ended_in_the_log_and_booked_if_they_may_have_been_billed(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    inner = api.handle
    steps = {2: httpx.Response(503, json={"error": {"message": "overloaded, alice@example.com"}}),
             3: httpx.Response(502, json={"error": {"message": "bad gateway"}, "usage": {"prompt_tokens": 900, "cost": 0.0042}}),
             4: httpx.Response(200, text="<html>bad gateway</html>"),
             5: httpx.Response(429, json={"error": {"message": "slow"}, "usage": {"prompt_tokens": 900}})}
    sent = []

    def handle(request):
        sent.append(1)
        return steps.pop(len(sent), None) or inner(request)

    api.transport = httpx.MockTransport(handle)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=api.client())
    log = next((run_dir / "calls").glob("*.jsonl"))
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum("intent" in line for line in lines) == len(sent) == CALLS_PER_PARTICIPANT + 4
    assert [line for line in lines if "unbilled" in line] == [{"unbilled": ["decision", 0, 2, 1], "why": "HTTP 503"}]
    calls = calls_of(run_dir)
    void = [c for c in calls if c["void"]]
    reserved = void[1]["reserved"]
    assert [(c["failure"], c["cost"]) for c in void] == [
        ("HTTP 502", 0.0042), ("HTTP 200 without a JSON body", reserved), ("HTTP 429", reserved)]
    assert all(question(c) == ("decision", 0, 2, 1) for c in void) and void[0]["tokens"]["prompt"] == 900
    assert calls[4]["retries"] == ["HTTP 503", "HTTP 502", "HTTP 200 without a JSON body", "HTTP 429"]
    assert "alice" not in log.read_text() and "overloaded" not in log.read_text()
    assert run.spending(runs_dir) == pytest.approx(0.0001 * CALLS_PER_PARTICIPANT + 0.0042 + 2 * reserved)
    assert verify.verify(run_dir, units=False).ok

    # A request refused outright is ended at no cost; the run stops.
    time.sleep(1.1)  # run folders are named by the second
    refused = FakeAPI(TINY.shape, valid_only=True, fail_after=1)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 1)])
    with pytest.raises(llm.FatalAPIError, match="HTTP 402: Insufficient credits"):
        run.play_run(run_dir, plan=loaded, client=refused.client())
    lines = [json.loads(line) for line in next((run_dir / "calls").glob("*.jsonl")).read_text().splitlines()]
    assert lines[-1] == {"unbilled": ["decision", 0, 2, 1], "why": "HTTP 402"} and "intent" in lines[-2]
    assert sum(c["cost"] for c in calls_of(run_dir)) == pytest.approx(0.0001)


def test_log_lines_are_synced_and_other_files_are_written_whole(tmp_path, tasks, monkeypatch):
    synced = []
    sync = run.os.fsync
    monkeypatch.setattr(run.os, "fsync", lambda fd: (synced.append(fd), sync(fd))[1])
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=api.client())
    log = next((run_dir / "calls").glob("*.jsonl"))
    files = 5  # config.json, one prefix, landscapes.npz, trials.csv, summary.json
    booked = len(run.read_ledger(runs_dir))  # every line of the ledger is synced too
    assert len(synced) == len(log.read_bytes().splitlines()) + booked + files == 4 * api.answered + files
    assert not list(run_dir.rglob("*.tmp"))

    # A write that fails leaves the file as it was.
    before = (run_dir / "summary.json").read_bytes()
    monkeypatch.setattr(run.os, "replace", lambda source, target: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    assert (run_dir / "summary.json").read_bytes() == before
    with pytest.raises(OSError):
        run.write_atomic(run_dir / "new.json", b"{}")
    assert not (run_dir / "new.json").exists()


def test_a_damaged_prefix_file_is_refused_on_resume(tmp_path, tasks):
    _, cut, loaded, api = interrupted_after(tmp_path, 10)
    stored = next((cut / "prefixes").iterdir())
    stored.write_bytes(stored.read_bytes()[:-20])
    with pytest.raises(run.ResumeMismatch, match="is not the fixed part of the prompt it is named after"):
        run.play_run(cut, plan=loaded, client=api.client())
    assert api.answered == 10


def test_a_run_folder_is_played_by_one_process_at_a_time(tmp_path, tasks):
    _, cut, loaded, api = interrupted_after(tmp_path, 10)
    other = run.Lock(cut / "lock", "the folder")  # another holder, as a second process would be
    other.acquire()
    with pytest.raises(run.Locked, match=f"run folder {cut.name} is in use by another run"):
        run.play_run(cut, plan=loaded, client=api.client())
    with pytest.raises(run.Locked):
        run.Lock(cut / "lock", "the folder").acquire()
    other.release()

    # Paid arms of two processes in one runs folder would each count the project's spending alone.
    project = run.Lock(cut.parent / "lock", "the runs folder")
    project.acquire()
    with pytest.raises(run.Locked, match="the runs folder is in use by another run"):
        run.play_run(cut, plan=loaded, client=api.client())
    reference = run.start_reference_run("random", TINY, ["rough"], ["accumulation"], "structured", 1, runs_dir=cut.parent)
    run.play_run(reference)  # a free run needs the runs folder for nothing
    assert api.answered == 10
    project.release()

    # Spending of another process between two runs of this one is counted.
    budget = run.project_budget(cut.parent)
    stale = budget.spent
    calls = calls_of(cut)
    fakes_log = cut / "calls" / "rough_accumulation_p000.jsonl"
    run.append_line(fakes_log, {k: v for k, v in {**calls[-1], "attempt": 9}.items() if k not in ("parse", "void", "guard")})
    run.append_line(fakes_log, {"completes": ["decision", calls[-1]["round"], calls[-1]["click"], 9],
                                "parse": None, "void": True, "guard": None})
    with run.paid_runs(cut.parent):
        assert budget.spent == pytest.approx(stale + 0.0001)
        with run.paid_runs(cut.parent):  # runs of one process share the lock
            pass
        with pytest.raises(run.Locked):
            run.Lock(cut.parent / "lock", "the runs folder").acquire()
    run.Lock(cut.parent / "lock", "the runs folder").acquire()  # free again (released at exit)


BOOKING = """
import sys, time, pathlib
sys.path.insert(0, sys.argv[1])
from pipeline import run
go = pathlib.Path(sys.argv[2])
while not go.exists():
    time.sleep(0.001)
for i in range(int(sys.argv[4])):
    run.book(go.parent / ("run-" + sys.argv[3]), "arm-" + sys.argv[3], "unit-" * (1 + i % 7), 0.0123)
"""


def test_processes_booking_at_the_same_time_leave_a_whole_ledger(tmp_path):
    # Paid runs of one process and pilots or runs of subscription arms of others may book
    # into one ledger at the same time.
    import subprocess
    import sys

    runs_dir, go, n = tmp_path / "runs", tmp_path / "runs" / "go", 300
    runs_dir.mkdir()
    workers = [subprocess.Popen([sys.executable, "-c", BOOKING, str(run.ROOT), str(go), str(k), str(n)])
               for k in range(4)]
    time.sleep(3)  # every process imports the pipeline, then all start together
    go.write_text("")
    assert all(worker.wait(timeout=300) == 0 for worker in workers)
    lines = run.read_ledger(runs_dir)
    assert len(lines) == 4 * n and len(runs_dir.joinpath(run.LEDGER).read_bytes().split(b"\n")) == 4 * n + 1
    assert sorted({line["arm"] for line in lines}) == [f"arm-{k}" for k in range(4)]
    assert run.spending(runs_dir) == pytest.approx(4 * n * 0.0123)

    # A damaged line in the middle is never skipped; only an unterminated last line is.
    whole = runs_dir.joinpath(run.LEDGER).read_bytes()
    runs_dir.joinpath(run.LEDGER).write_bytes(whole + b'{"time": "x", "ar')
    assert len(run.read_ledger(runs_dir)) == 4 * n
    runs_dir.joinpath(run.LEDGER).write_bytes(whole[:200] + whole[230:])
    with pytest.raises(ValueError, match="ledger.jsonl, line 2: not a JSON record"):
        run.read_ledger(runs_dir)


def test_a_file_that_cannot_be_replaced_is_an_error_unless_it_holds_the_new_bytes(tmp_path, monkeypatch):
    target = tmp_path / "summary.csv"
    target.write_bytes(b"old\n")
    if run.os.name == "nt":  # Windows refuses to replace a file that is open elsewhere
        with target.open("rb"), pytest.raises(PermissionError):
            run.write_atomic(target, b"new\n")
        assert target.read_bytes() == b"old\n" and not list(tmp_path.glob("*.tmp"))
    tries = []

    def refused(source, destination):
        tries.append(destination)
        raise PermissionError("in use")

    monkeypatch.setattr(run.os, "replace", refused)
    monkeypatch.setattr(run, "REPLACE_WAITS_S", (0.0, 0.0))
    with pytest.raises(PermissionError):
        run.write_atomic(target, b"new\n")
    assert len(tries) == 3 and target.read_bytes() == b"old\n" and not list(tmp_path.glob("*.tmp"))
    # A file that already holds the bytes (a stored prefix another thread has just written) is done.
    run.write_atomic(target, b"old\n")
    assert len(tries) == 4 and not list(tmp_path.glob("*.tmp"))


def test_calls_of_a_subscription_backend_are_not_booked(tmp_path):
    (tmp_path / "runs").mkdir()
    paid = type("Model", (), {"subscription": False})()
    unit = type("Unit", (), {"run_dir": tmp_path / "runs" / "a-run", "arm": "main", "name": "u", "model": paid})()
    run.book_call(unit, 0.0)  # a paid call that cost nothing (a refused request) is booked
    run.book_call(unit, 0.002)
    unit.model = type("Model", (), {"subscription": True})()
    run.book_call(unit, 0.0)
    assert [line["cost"] for line in run.read_ledger(tmp_path / "runs")] == [0.0, 0.002]


def test_three_dimensional_task_end_to_end(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path, task_name="tiny-3d")
    api = FakeAPI(TINY_3D.shape)
    run_dir = start(plan_dir, runs_dir, loaded)
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    assert (trials["shape"] == "3x3x3").all() and trials["tile"].max() <= 26
    assert len(trials.drop_duplicates(["env_class", "goal", "participant"])) == 4
    calls = calls_of(run_dir)
    state = calls[0]["request"]["messages"][0]["content"][1]["text"]
    assert state.endswith("ANSWER: (c1, c2, c3)") and re.search(r"start \(revealed for you\): \(\d, \d, \d\) ->", state)
    prefix = next((run_dir / "prefixes").iterdir()).read_text(encoding="utf-8")
    assert "27 tiles, arranged as 3 x 3 x 3" in prefix and "(1, 1, 1) -> " in prefix
    valid = [c for c in calls if c["parse"]["tile"] is not None]
    assert len(valid) == int((trials["valid"] & (trials["click"] > 0)).sum()) > 30
    assert np.load(run_dir / "landscapes.npz")["smooth"].shape == (12, 3, 3, 3)
    # Every logged choice is the tile the reply names, read through the 3-D coordinates.
    for call in valid[:20]:
        text = call["response"]["choices"][0]["message"]["content"]
        c1, c2, c3 = (int(n) for n in re.findall(r"\d+", text))
        assert call["parse"]["tile"] == (c1 - 1) * 9 + (c2 - 1) * 3 + (c3 - 1)


def test_reference_run_and_llm_run_share_rounds(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    llm_dir = start(plan_dir, runs_dir, loaded)
    llm_trials = run.play_run(llm_dir, plan=loaded, client=FakeAPI(TINY.shape).client())
    reference = run.start_reference_run("random", TINY, ["rough", "smooth"], ["accumulation", "maximization"],
                                        "structured", 2, runs_dir=runs_dir)
    random_trials = run.play_run(reference)
    assert {p.name for p in reference.iterdir()} == {
        "config.json", "prefixes", "calls", "landscapes.npz", "trials.csv", "summary.json", "lock"}
    columns = ["env_class", "goal", "participant", "round", "horizon", "tile", "z", "shown", "env_id", "scale"]
    starts = [trials[trials["click"] == 0][columns] for trials in (llm_trials, random_trials)]
    merged = starts[0].merge(starts[1], on=columns, how="left", indicator=True)
    assert len(merged) == len(starts[0]) == 4 * 8 and (merged["_merge"] == "both").all()
    summary = json.loads((reference / "summary.json").read_text())
    assert summary["calls"] == 0 and summary["cost"] == 0 and summary["units"] == 8
    with pytest.raises(ValueError, match="no class 'bumpy'"):
        run.start_reference_run("random", TINY, ["bumpy"], ["accumulation"], "structured", 1, runs_dir=runs_dir)


# --------------------------------------------------------------------------------------
# Guards and budget
# --------------------------------------------------------------------------------------


def stopped_run(tmp_path, change=None, match="", **api_kwargs):
    """Play the arm against a fake API that misbehaves; returns what is needed to look closer."""
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, change=change, valid_only=True, **api_kwargs)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    with pytest.raises(llm.FatalAPIError, match=match):
        run.play_run(run_dir, plan=loaded, client=api.client())
    return run_dir, loaded, api


def test_wrong_provider_stops_the_run_and_the_call_is_void(tmp_path, tasks):
    def change(data, n):
        if n == 4:
            data["provider"] = "Elsewhere"

    run_dir, loaded, api = stopped_run(tmp_path, change, match="served by 'Elsewhere'")
    calls = calls_of(run_dir)
    assert len(calls) == 4 and [c["void"] for c in calls] == [False, False, False, True]
    assert "served by 'Elsewhere'" in calls[-1]["guard"] and calls[-1]["cost"] == 0.0001

    # The void call is paid for, is not data, and its question is asked again on resume.
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert len(calls) == CALLS_PER_PARTICIPANT + 1 == api.answered
    again = calls[4]
    assert (again["round"], again["click"], again["attempt"]) == (calls[3]["round"], calls[3]["click"], calls[3]["attempt"])
    assert again["request"] == calls[3]["request"] and not again["void"]
    assert len(trials) == CALLS_PER_PARTICIPANT + 8 and not trials["round_ended_early"].any()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["void_calls"] == 1 and summary["cost"] == pytest.approx(0.0001 * len(calls))
    assert summary["invalid_share"] == 0


def test_a_billed_call_without_a_reply_is_void_and_asked_again(tmp_path, tasks):
    def change(data, n):
        if n in (3, 4):
            data["choices"][0].update(finish_reason="error")
            data["choices"][0]["message"]["content"] = ""

    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert len(calls) == api.answered == CALLS_PER_PARTICIPANT + 2
    failed = [c for c in calls if c["void"]]
    assert [c["void"] for c in calls[:5]] == [False, False, True, True, False] and len(failed) == 2
    for call in failed:
        assert call["failure"] == "HTTP 200 with finish_reason error" and call["parse"] is None
        assert call["cost"] == 0.0001 and call["finish_reason"] == "error" and call["guard"] is None
        assert question(call) == question(calls[4]) and call["request"] == calls[4]["request"]
    assert calls[4]["void"] is False and len(calls[4]["retries"]) == 2
    # The failures are spending and nothing else: no attempt, no invalid reply, no choice.
    assert not trials["round_ended_early"].any() and (trials[trials["click"] > 0]["attempts"] == 1).all()
    assert run.spending(runs_dir) == pytest.approx(0.0001 * len(calls))
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["void_calls"] == 2 and summary["invalid_share"] == 0
    assert summary["finish_reasons"] == {"error": 2, "stop": CALLS_PER_PARTICIPANT}
    # A void line is on disk as one complete line.
    log = next((run_dir / "calls").glob("*.jsonl"))
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3 * CALLS_PER_PARTICIPANT + 2 * 2


def test_billed_failures_draw_on_the_budget(tmp_path, tasks):
    def change(data, n):
        data["choices"][0].update(finish_reason="error")

    plan_dir, runs_dir, loaded = experiment(tmp_path, budget=0.02)
    api = FakeAPI(TINY.shape, change=change, valid_only=True, cost=0.002)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    with pytest.raises(llm.BudgetExceeded, match="budget of arm main reached"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert 0 < len(calls) == api.answered and all(c["void"] for c in calls)
    assert run.spending(runs_dir) == pytest.approx(0.002 * len(calls)) and run.spending(runs_dir) <= 0.02
    budget = run.project_budget(runs_dir)
    assert budget.reserved == pytest.approx(0) and budget.spent == pytest.approx(run.spending(runs_dir))


@pytest.mark.parametrize("damage", ["no usage", "no cost", "cost zero", "cost not a number"])
def test_a_response_without_a_cost_books_the_reserved_amount_and_stops_the_run(tmp_path, tasks, damage):
    def change(data, n):
        if n == 3 and damage == "no usage":
            del data["usage"]
        elif n == 3 and damage == "no cost":
            del data["usage"]["cost"]
        elif n == 3:
            data["usage"]["cost"] = 0 if damage == "cost zero" else "n/a"

    run_dir, loaded, api = stopped_run(tmp_path, change, match="the response reports no cost")
    calls = calls_of(run_dir)
    assert len(calls) == 3 and [c["void"] for c in calls] == [False] * 3
    assert "the amount reserved for the call was booked" in calls[-1]["guard"]
    # The worst case of the call: its prompt at two characters per token and the dearer of
    # the plain and the cache-writing price, and the whole output limit.
    prefix = next((run_dir / "prefixes").iterdir()).read_text(encoding="utf-8")
    state = calls[-1]["request"]["messages"][0]["content"][1]["text"]
    worst = run.reservation(ENTRY, loaded.models["fake"], prefix, state)
    assert worst == pytest.approx((len(prefix) + len(state) + 64) * 1.25e-6 + 100 * 5e-6)
    assert calls[-1]["cost"] == pytest.approx(worst) == calls[-1]["reserved"] and worst > 10 * 0.0001
    assert run.spending(run_dir.parent) == pytest.approx(0.0002 + worst)
    budget = run.project_budget(run_dir.parent)
    assert budget.spent == pytest.approx(0.0002 + worst) and budget.reserved == pytest.approx(0)
    # The reply itself is data; resuming keeps it and goes on.
    api.change = None
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    assert api.answered == CALLS_PER_PARTICIPANT == len(calls_of(run_dir)) and trials["valid"].all()


def test_a_billed_failure_without_a_cost_books_the_reserved_amount(tmp_path, tasks):
    def change(data, n):
        if n == 2:
            data["choices"][0].update(finish_reason="error")
            del data["usage"]["cost"]

    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert [c["void"] for c in calls[:3]] == [False, True, False]
    assert calls[1]["cost"] > 10 * 0.0001 and calls[1]["cost"] == pytest.approx(
        run.spending(runs_dir) - 0.0001 * CALLS_PER_PARTICIPANT)


def test_a_lost_response_is_booked_at_the_reserved_amount_and_asked_again(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    inner, lost = api.handle, []

    def handle(request):
        if api.answered == 2 and not lost:
            lost.append(request.extensions["timeout"]["read"])
            raise httpx.ReadTimeout("no response in time", request=request)
        return inner(request)

    api.transport = httpx.MockTransport(handle)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert lost == [120.0] and len(calls) == CALLS_PER_PARTICIPANT + 1 and trials["valid"].all()
    void = calls[2]
    assert void["void"] and void["failure"] == "transport: ReadTimeout after the request was sent"
    assert void["response"] == {} and void["request"] == calls[3]["request"] and question(void) == question(calls[3])
    prefix = next((run_dir / "prefixes").iterdir()).read_text(encoding="utf-8")
    state = void["request"]["messages"][0]["content"][1]["text"]
    assert void["cost"] == pytest.approx(run.reservation(ENTRY, loaded.models["fake"], prefix, state))
    assert run.spending(runs_dir) == pytest.approx(0.0001 * CALLS_PER_PARTICIPANT + void["cost"])
    assert verify.verify(run_dir, units=False).ok


def test_the_reservation_is_an_upper_bound_and_a_call_above_it_stops_the_run(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path, budget=0.0125)
    model = loaded.models["fake"]
    # One token per character of the prompt (and a little more), at the dearer input price,
    # and the whole output limit: no call priced as the catalogue says can cost more.
    assert run.reservation(ENTRY, model, "x" * 1000, "y" * 500) == pytest.approx(
        (1500 + 64) * 1.25e-6 + 100 * 5e-6)
    from pipeline.task import grid_task as grid

    for spec in (WU2018, grid((5, 5, 5)), grid((3, 3, 3, 3))):
        prefix = prompt.render_prefix(make_participant(spec, "rough", 0), "accumulation")
        assert run.reservation(ENTRY, model, prefix, "") >= llm.list_price(ENTRY, len(prefix), 100)

    def change(data, n):  # the provider bills far more than the catalogue's prices allow
        data["usage"].update(prompt_tokens=7000, cost=0.009)

    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    with pytest.raises(llm.FatalAPIError, match=r"a call cost \$0.009000, more than the \$0.00[0-9]+ reserved for it"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    (call,) = calls_of(run_dir)
    assert call["cost"] == 0.009 > call["reserved"] and call["void"] is False and api.answered == 1
    assert run.spending(runs_dir) == pytest.approx(0.009) and run.spending(runs_dir) <= 0.0125  # stopped within the cap
    # What is left of the budget does not hold another reservation: nothing more is called.
    with pytest.raises(llm.BudgetExceeded):
        run.play_run(run_dir, plan=loaded, client=api.client())
    assert api.answered == 1


def test_a_reply_sent_as_text_parts_is_read_like_a_string(tmp_path, tasks):
    def change(data, n):
        text = data["choices"][0]["message"]["content"]
        data["choices"][0]["message"]["content"] = [{"type": "text", "text": text[:6]}, {"type": "text", "text": text[6:]}]

    plan_dir, runs_whole, loaded = experiment(tmp_path)
    units = [("rough", "accumulation", 0)]
    whole = start(plan_dir, runs_whole, loaded, units=units)
    run.play_run(whole, plan=loaded, client=FakeAPI(TINY.shape, valid_only=True).client())
    runs_dir = tmp_path / "runs-parts"
    runs_dir.mkdir()
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=units)
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert {c["parse"]["reason"] for c in calls} == {"ok"} and not trials["round_ended_early"].any()
    assert (run_dir / "trials.csv").read_bytes() == (whole / "trials.csv").read_bytes()
    assert calls[0]["response"]["choices"][0]["message"]["content"][0] == {"type": "text", "text": "ANSWER"}
    assert verify.verify(run_dir, units=False).ok


def test_content_that_is_not_text_is_a_failure_not_a_reply(tmp_path, tasks):
    def change(data, n):
        if n == 2:
            data["choices"][0]["message"]["content"] = [{"type": "image_url", "image_url": {"url": "x"}}]
        if n == 3:
            data["choices"][0]["message"]["content"] = {"text": "ANSWER: (1, 1)"}

    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert [c["void"] for c in calls[:4]] == [False, True, True, False] and trials["valid"].all()
    assert {c["failure"] for c in calls[1:3]} == {"HTTP 200 with content that is not text"}
    assert len(calls) == CALLS_PER_PARTICIPANT + 2 and (trials[trials["click"] > 0]["attempts"] == 1).all()


def test_a_run_of_replies_without_an_answer_line_stops_the_run(tmp_path, tasks):
    def change(data, n):
        if n >= 3:
            data["choices"][0]["message"]["content"] = "" if n == 5 else "The best tile is (2, 3)."

    run_dir, loaded, api = stopped_run(tmp_path, change, match="12 replies in a row of rough_accumulation_p000 hold "
                                                                "text but no line with ANSWER:")
    calls = calls_of(run_dir)
    # Replies 3 and 4 count, the empty reply 5 starts the count again, replies 6 to 17 are twelve.
    assert len(calls) == 17 and [c["guard"] is not None for c in calls] == [False] * 16 + [True]
    assert not any(c["void"] for c in calls) and {c["parse"]["reason"] for c in calls[2:]} == {"no_answer"}
    # The replies are data. After a look at them the run can go on; the count starts anew.
    api.change = None
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    assert trials["round_ended_early"].sum() > 0 and len(calls_of(run_dir)) > 17
    # Replies that have an answer line of the wrong form are the model's business, however many.
    other = tmp_path / "malformed"
    other.mkdir()
    plan_dir, runs_dir, loaded = experiment(other)
    api = FakeAPI(TINY.shape, valid_only=True, change=lambda data, n: data["choices"][0]["message"].update(content="ANSWER: there"))
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=api.client())
    assert len(calls_of(run_dir)) == 8 * 3


def test_nothing_private_in_a_response_or_an_error_reaches_the_run_folder(tmp_path, tasks):
    from test_llm import PLANTED, plant

    models = MODELS.replace('reasoning = "none"', 'reasoning = "low"').replace("max_tokens = 100", "max_tokens = 400")
    plan_dir, runs_dir, loaded = experiment(tmp_path, models=models)
    api = FakeAPI(TINY.shape, valid_only=True, change=lambda data, n: plant(data))
    inner, sent = api.handle, []

    def handle(request):
        sent.append(1)
        if len(sent) == 2:
            return httpx.Response(429, json={"error": {"message": "Rate limit exceeded for key sk-or-v1-deadbeef "
                                                                  "(alice@example.com)"}, "user_id": "user_2SECRETID"})
        if len(sent) == 4:  # a billed failure: its body is logged too
            data = plant(inner(request).json())
            data["choices"][0]["finish_reason"] = "error"
            return httpx.Response(200, json=data)
        return inner(request)

    api.transport = httpx.MockTransport(handle)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert sum(bool(c["void"]) for c in calls) == 1 and sum(len(c["retries"]) for c in calls) == 2
    for path in runs_dir.rglob("*"):
        if path.is_file() and path.suffix != ".npz":
            text = path.read_text(encoding="utf-8")
            for secret in PLANTED:
                assert secret not in text and secret.replace("\\", "\\\\") not in text, (secret, path.name)
    # What is kept is enough to verify the run and to see the reasoning.
    assert verify.verify(run_dir, units=False).ok and calls[0]["tokens"]["reasoning"] == 12
    assert calls[0]["response"]["choices"][0]["message"]["reasoning"] == "Near the start."
    assert set(calls[0]["response"]) == {"model", "provider", "choices", "usage"}


def test_wrong_model_stops_the_run(tmp_path, tasks):
    def change(data, n):
        data["model"] = "vendor/other-2"

    run_dir, _, _ = stopped_run(tmp_path, change, match="the response names 'vendor/other-2'")
    assert [c["void"] for c in calls_of(run_dir)] == [True]


def test_reasoning_tokens_when_switched_off_stop_the_run(tmp_path, tasks):
    def change(data, n):
        if n == 2:
            data["usage"]["completion_tokens_details"]["reasoning_tokens"] = 64

    run_dir, _, _ = stopped_run(tmp_path, change, match="although reasoning is switched off")
    calls = calls_of(run_dir)
    assert [c["void"] for c in calls] == [False, True] and calls[-1]["tokens"]["reasoning"] == 64


def test_no_cache_hit_stops_the_run_after_twelve_calls(tmp_path, tasks):
    def change(data, n):
        data["usage"]["prompt_tokens_details"]["cached_tokens"] = 0

    run_dir, loaded, api = stopped_run(tmp_path, change, match="no prompt-cache hit in 12 calls")
    calls = calls_of(run_dir)
    assert len(calls) == run.CACHE_PATIENCE and not any(c["void"] for c in calls)
    assert calls[-1]["guard"] and all(c["guard"] is None for c in calls[:-1])
    # The replies themselves are data: resuming keeps them and asks only for the rest.
    api.change = None
    run.play_run(run_dir, plan=loaded, client=api.client())
    assert len(calls_of(run_dir)) == CALLS_PER_PARTICIPANT


def test_a_call_far_above_its_list_price_stops_the_run(tmp_path, tasks):
    def change(data, n):
        if n == 3:
            data["usage"]["cost"] = 0.002  # three times the list price of its tokens, below the reservation

    run_dir, _, _ = stopped_run(tmp_path, change, match="more than 1.5 times its list price")
    assert len(calls_of(run_dir)) == 3 and not calls_of(run_dir)[-1]["void"]


def test_a_truncated_reply_is_data_and_many_stop_the_run(tmp_path, tasks):
    def change(data, n):
        if n in (2, 5, 11):
            data["choices"][0]["finish_reason"] = "length"
            data["choices"][0]["message"]["content"] = "The best tile is probably"

    run_dir, loaded, api = stopped_run(tmp_path, change, match="3 of 11 calls of the arm ended at the output limit")
    calls = calls_of(run_dir)
    assert len(calls) == 11 and not any(c["void"] for c in calls)
    assert [c["guard"] is not None for c in calls] == [False] * 10 + [True]
    assert [c["parse"]["reason"] for c in calls if c["finish_reason"] == "length"] == ["no_answer"] * 3
    # The truncated replies stay in the data as invalid replies; the earlier count is kept on resume.
    api.change = None
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    assert int(trials["attempts"].sum()) == len(calls_of(run_dir)) == run.Play.n_calls(loaded.arm("main"), ["rough", "accumulation", 0]) + 3


def test_rare_truncation_does_not_stop_the_run(tmp_path, tasks, monkeypatch):
    monkeypatch.setattr(run, "LIMIT_SHARE", 0.5)

    def change(data, n):
        if n in (2, 5, 11):
            data["choices"][0]["finish_reason"] = "length"

    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=api.client())
    assert json.loads((run_dir / "summary.json").read_text())["finish_reasons"] == {"length": 3, "stop": 17}


def test_budget_stops_the_arm_before_it_is_exceeded(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path, budget=0.006)
    api = FakeAPI(TINY.shape)
    run_dir = start(plan_dir, runs_dir, loaded)
    with pytest.raises(llm.BudgetExceeded, match="budget of arm main reached"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    spent = run.spending(runs_dir, "main")
    assert 0 < spent <= 0.006 and spent == pytest.approx(0.0001 * api.answered)
    assert api.answered < 4 * CALLS_PER_PARTICIPANT
    # A second run of the arm starts from what the first one spent.
    answered = api.answered
    with pytest.raises(llm.BudgetExceeded):
        run.play_run(run_dir, plan=loaded, client=api.client())
    assert run.spending(runs_dir, "main") <= 0.006 and api.answered < 4 * CALLS_PER_PARTICIPANT


def test_transient_failures_are_logged_as_retries_only(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    inner, failures = api.handle, []

    def flaky(request):
        if len(failures) < 3 and api.answered in (2, 5, 9) and api.answered not in failures:
            failures.append(api.answered)
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return inner(request)

    api.transport = httpx.MockTransport(flaky)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    trials = run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert len(calls) == CALLS_PER_PARTICIPANT and trials["valid"].all()
    assert sum(len(c["retries"]) for c in calls) == 3
    assert json.loads((run_dir / "summary.json").read_text())["transient_failures_retried"] == 3


def test_arms_of_one_process_share_the_project_limit(tmp_path, tasks, monkeypatch):
    monkeypatch.setattr(run, "PROJECT_LIMIT", 0.012)
    second = ARM.format(name="second", task="tiny", reply="answer-only", budget=1.0, pilot_counts="true")
    plan_dir, runs_dir, loaded = experiment(tmp_path, more=second.replace("first_participant = 0", "first_participant = 5"))
    api = FakeAPI(TINY.shape, valid_only=True)
    folders, errors = [], []
    for name in ("main", "second"):
        arm = loaded.arm(name)
        folders.append(run.start_arm_run(arm, loaded.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir))

    def play(folder):
        try:
            run.play_run(folder, plan=loaded, client=api.client())
        except llm.BudgetExceeded as error:
            errors.append(str(error))

    threads = [threading.Thread(target=play, args=(folder,)) for folder in folders]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(errors) == 2 and all("project limit reached" in error for error in errors)
    assert 0 < run.spending(runs_dir) <= 0.02 and run.spending(runs_dir) == pytest.approx(0.0001 * api.answered)
    assert run.project_budget(runs_dir) is run.project_budget(runs_dir)
    assert run.project_budget(runs_dir).spent == pytest.approx(run.spending(runs_dir))


# --------------------------------------------------------------------------------------
# Human rounds and the trials of an arm
# --------------------------------------------------------------------------------------


def test_arm_plays_the_recorded_rounds_of_human_participants(tmp_path):
    from pipeline import human

    plan_dir, runs_dir, loaded = experiment(tmp_path, task_name="wu2018", more='rounds = "human"\n')
    arm = loaded.arm("main")
    arm = type(arm)(**{**arm.__dict__, "first_participant": 7, "cells": tuple((c, g) for c in WU2018.classes for g in WU2018.goals)})
    people = human.participant_rounds()
    units = run.Play.units(arm, runs_dir)
    assert [unit[2] for unit in units] == [7, 8]
    for env_class, goal, k in units:
        rows = people[people["participant"] == k]
        assert set(rows["env_class"]) == {env_class} and set(rows["goal"]) == {goal}
    assert run.Play.n_calls(arm, units[0]) == 240
    with pytest.raises(ValueError, match="no human participant 81"):
        run.Play.units(type(arm)(**{**arm.__dict__, "first_participant": 80}), runs_dir)

    api = FakeAPI(WU2018.shape, valid_only=True)
    run_dir = run.start_arm_run(arm, loaded.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir,
                                units=units[:1])
    session = run.Session(run_dir, api.client(), llm.Budget(1.0))
    trials = run.trials_frame(session.play(units[0]))
    starts = trials[trials["click"] == 0].reset_index(drop=True)
    recorded = people[people["participant"] == 7].sort_values("round").reset_index(drop=True)
    assert starts["tile"].tolist() == recorded["start_tile"].tolist()
    assert starts["env_id"].tolist() == recorded["env_id"].tolist()
    assert starts["scale"].tolist() == recorded["scale"].tolist()
    assert starts["horizon"].tolist() == recorded["horizon"].tolist()
    assert len(trials) == 248 and api.answered == 240
    assert np.array_equal(session.landscapes()[units[0][0]], human.load_environments()[units[0][0]])
    # Which example grids a human saw was not recorded, so the recorded rounds are played
    # without any (as in the published runs).
    prefix = next((run_dir / "prefixes").iterdir()).read_text(encoding="utf-8")
    assert "Example " not in prefix and prompt.TEXT["examples"] not in prefix
    assert prefix == prompt.render_prefix(run.participant_plan(arm, units[0][0], 7), units[0][1])
    assert human.human_plan(7).examples == () and run.participant_plan(arm, units[0][0], 7).examples == ()
    assert run.settings_hash(arm, loaded.models["fake"]) != run.settings_hash(
        type(arm)(**{**arm.__dict__, "rounds": "generated"}), loaded.models["fake"])


def test_trials_of_an_arm_include_a_counting_pilot(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    with pytest.raises(FileNotFoundError, match="arm main has no finished run"):
        run.load_arm_trials("main", runs_dir)
    pilot_dir, _ = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                   runs_dir=runs_dir, plan_dir=plan_dir)
    with pytest.raises(FileNotFoundError):
        run.load_arm_trials("main", runs_dir)  # a pilot alone is not the arm
    run_dir = run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    trials = run.load_arm_trials("main", runs_dir)
    units = trials.drop_duplicates(["env_class", "goal", "participant"])
    assert len(units) == 4 and len(trials) == 4 * (CALLS_PER_PARTICIPANT + 8)
    assert set(trials["run_id"]) == {pilot_dir.name, run_dir.name}
    assert trials[trials["run_id"] == pilot_dir.name]["participant"].unique().tolist() == [0]
    assert list(trials.columns) == run.TRIAL_COLUMNS + ["run_id"]


def test_trials_of_an_arm_leave_out_a_pilot_that_does_not_count(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path, pilot_counts="false")
    api = FakeAPI(TINY.shape, valid_only=True)
    pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run_dir = run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    trials = run.load_arm_trials("main", runs_dir)
    assert set(trials["run_id"]) == {run_dir.name}
    assert len(trials.drop_duplicates(["env_class", "goal", "participant"])) == 4


# --------------------------------------------------------------------------------------
# The pilot gate
# --------------------------------------------------------------------------------------


def test_interrupted_pilot_is_finished_and_checked_on_resume(tmp_path, tasks, monkeypatch, capsys):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True, fail_after=7)
    with pytest.raises(llm.FatalAPIError, match="HTTP 402"):
        pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    (pilot_dir,) = [path for path in runs_dir.iterdir() if path.is_dir() and path.name != run.ARM_LOCKS]
    assert not (pilot_dir / "pilot_ok.json").exists() and run.find_pilot(runs_dir, loaded.arm("main"), loaded.models["fake"]) is None

    api.fail_after = None
    monkeypatch.setattr(run, "load_plan", lambda directory=None: loaded)
    monkeypatch.setattr(run, "uncommitted_changes", lambda: "")
    client = api.client()
    monkeypatch.setattr(llm, "Client", lambda: client)
    run.main(["--resume", str(pilot_dir)])
    record = json.loads((pilot_dir / "pilot_ok.json").read_text())
    assert record["ok"] and record["projection"]["calls"] == CALLS_PER_PARTICIPANT == api.answered
    assert "pass  cache: 19 of 19 calls" in capsys.readouterr().out
    assert run.find_pilot(runs_dir, loaded.arm("main"), loaded.models["fake"])["run_id"] == pilot_dir.name


def test_pilot_estimates_checks_and_projects(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path, pilot_counts="false")
    arm, model = loaded.arm("main"), loaded.models["fake"]
    estimate = pilot.estimate_arm(arm, model, ENTRY)
    assert estimate["calls"] == 4 * CALLS_PER_PARTICIPANT and estimate["calls_per_unit"] == CALLS_PER_PARTICIPANT
    assert estimate["cost"] == pytest.approx(estimate["cost_per_call"] * estimate["calls"])
    assert estimate["output_tokens"] == 12
    assert pilot.pilot_budget(arm) == pytest.approx(0.1) and pilot.calls_of(arm, arm.units[:1]) == CALLS_PER_PARTICIPANT

    api = FakeAPI(TINY.shape, valid_only=True)
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert record == json.loads((pilot_dir / "pilot_ok.json").read_text())
    assert record["ok"] and set(record["checks"]) == {
        "served", "reasoning", "states", "cost", "valid", "form", "rounds", "budget", "cache"}
    assert record["unit"] == "rough_accumulation_p000" and record["counts_as_data"] is False
    assert record["settings_hash"] == run.settings_hash(arm, model)
    assert record["checks"]["cache"]["detail"].startswith("19 of 19 calls")
    assert record["checks"]["states"]["detail"] == "20 distinct states in 20 decisions"
    projection = record["projection"]
    assert projection["calls"] == CALLS_PER_PARTICIPANT and projection["remaining_calls"] == 4 * CALLS_PER_PARTICIPANT
    assert projection["arm_projected"] == pytest.approx(0.0001 * 5 * CALLS_PER_PARTICIPANT)
    config = run.read_config(pilot_dir)
    assert config["kind"] == "pilot" and config["budget_cap"] == pytest.approx(0.1)
    assert run.find_pilot(runs_dir, arm, model)["run_id"] == pilot_dir.name
    with pytest.raises(llm.FatalAPIError, match="already has a passed pilot"):
        pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)

    # The pilot does not count as data here, so the main run plays every participant.
    run_dir = run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert len(run.read_config(run_dir)["units"]) == 4
    assert run.spending(runs_dir, "main") == pytest.approx(0.0001 * 5 * CALLS_PER_PARTICIPANT)


def test_pilot_covers_only_the_settings_it_was_run_with(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    _, _, changed = experiment(tmp_path, models=MODELS.replace("max_tokens = 100", "max_tokens = 150"))
    assert run.find_pilot(runs_dir, changed.arm("main"), changed.models["fake"]) is None
    with pytest.raises(llm.FatalAPIError, match="no passed pilot"):
        run.run_arm("main", plan=changed, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    _, _, more = experiment(tmp_path, budget=2.0)  # the budget is not a request setting
    assert run.find_pilot(runs_dir, more.arm("main"), more.models["fake"]) is not None


def test_failed_pilot_does_not_open_the_gate(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    estimate = pilot.estimate_arm(loaded.arm("main"), loaded.models["fake"], ENTRY)
    dear = 2.0 * estimate["cost_per_call"]  # above the estimate, below the list-price guard
    assert dear < llm.COST_TOLERANCE * llm.list_price(ENTRY, 500, 8)
    api = FakeAPI(TINY.shape, valid_only=True, cost=dear)
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert not record["ok"] and not record["checks"]["cost"]["ok"] and record["checks"]["served"]["ok"]
    assert (pilot_dir / "pilot_failed.json").exists() and not (pilot_dir / "pilot_ok.json").exists()
    with pytest.raises(llm.FatalAPIError, match="no passed pilot"):
        run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)


def test_a_pilot_record_without_its_pilot_opens_nothing(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    arm, model = loaded.arm("main"), loaded.models["fake"]
    api = FakeAPI(TINY.shape, valid_only=True)
    record = {"ok": True, "arm": "main", "settings_hash": run.settings_hash(arm, model), "run_id": "made-up",
              "units_hash": run.units_hash(arm, runs_dir), "unit": "rough_accumulation_p000", "counts_as_data": True}

    def refused(match):
        with pytest.raises(llm.FatalAPIError, match=match):
            run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
        assert api.answered == answered

    # A record in a folder that is no run at all, then in the folder of a main run.
    answered = 0
    made_up = runs_dir / "made-up"
    made_up.mkdir()
    (made_up / "pilot_ok.json").write_text(json.dumps(record))
    refused("pilot record in made-up does not open the gate of arm main: its folder has no readable config")
    (made_up / "pilot_ok.json").write_text("{not json")
    refused("made-up/pilot_ok.json is not a pilot record")
    (made_up / "pilot_ok.json").unlink()
    other = made_up.with_name("20260101-000000_tiny_main_other")
    shutil.copytree(start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)]), other)
    config = run.read_config(other)
    (other / "config.json").write_text(json.dumps({**config, "run_id": other.name, "arm": {**config["arm"], "name": "other"}}))
    (other / "pilot_ok.json").write_text(json.dumps({**record, "run_id": other.name}))
    shutil.rmtree(runs_dir / config["run_id"])
    refused("its folder is not a pilot run of the arm")
    shutil.rmtree(other)

    # A real pilot that failed, renamed to passed; and a real passed pilot whose folder was changed.
    estimate = pilot.estimate_arm(arm, model, ENTRY)
    dear = FakeAPI(TINY.shape, valid_only=True, cost=2.0 * estimate["cost_per_call"])
    failed_dir, failed = pilot.run_pilot("main", plan=loaded, client=dear.client(), entry=ENTRY,
                                         runs_dir=runs_dir, plan_dir=plan_dir)
    assert not failed["ok"]
    (failed_dir / "pilot_ok.json").write_text(json.dumps({**failed, "ok": True}))
    refused(r"the pilot checks do not pass on its logs now \(cost\)")
    (failed_dir / "pilot_ok.json").write_text(json.dumps(failed))
    refused("the record does not describe a passed pilot in this folder")
    (failed_dir / "pilot_ok.json").unlink()

    time.sleep(1.1)  # run folders are named by the second
    pilot_dir, passed = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert passed["ok"]
    answered = api.answered
    log = next((pilot_dir / "calls").glob("*.jsonl"))
    original = log.read_bytes()
    calls = run.read_calls(log)
    fakes.write_calls(log, calls[:-1])
    refused("its folder does not verify; calls: .* the log holds no reply to this question")
    fakes.write_calls(log, [{**calls[0], "void": True}, *calls])
    refused("its folder does not verify; ledger: ")
    log.write_bytes(original)
    whole = (pilot_dir / "trials.csv").read_bytes()
    (pilot_dir / "trials.csv").write_text("changed")
    refused("its folder does not verify; tables: ")
    (pilot_dir / "trials.csv").write_bytes(whole)

    # The record must be the record of this folder's unit, and the folder that of these settings.
    record_path = pilot_dir / "pilot_ok.json"
    record_path.write_text(json.dumps({**passed, "unit": "rough_accumulation_p001"}))
    refused(r"the pilot checks do not pass on its logs now$")
    record_path.write_text(json.dumps(passed))
    config = run.read_config(pilot_dir)
    (pilot_dir / "config.json").write_text(json.dumps({**config, "settings_hash": "0" * 64}))
    refused("its folder was run with other settings")
    (pilot_dir / "config.json").write_text(json.dumps({**config, "units": config["units"] * 2}))
    refused("its folder does not hold exactly one unit of the arm")
    (pilot_dir / "config.json").write_text(json.dumps(config))
    assert run.find_pilot(runs_dir, arm, model)["run_id"] == pilot_dir.name  # intact again


def test_one_void_call_fails_the_pilot_and_the_pilot_keeps_to_its_own_budget(tmp_path, tasks):
    def change(data, n):
        if n == 7:
            data["provider"] = "Elsewhere"

    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    with pytest.raises(llm.FatalAPIError, match="served by 'Elsewhere'"):
        pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    (pilot_dir,) = [path for path in runs_dir.iterdir() if path.is_dir() and path.name != run.ARM_LOCKS]
    record = pilot.complete_pilot(pilot_dir, plan=loaded, client=api.client())
    assert not record["ok"] and record["checks"]["served"] == {"ok": False, "detail": "20 of 21 calls by vendor as vendor/fake-1"}
    assert all(check["ok"] for name, check in record["checks"].items() if name != "served")

    # The pilot stops at its own budget, far below the arm's.
    other = tmp_path / "dear"
    other.mkdir()
    plan_dir, runs_dir, loaded = experiment(other)
    listed = llm.list_price(ENTRY, 500, 8)
    dear = FakeAPI(TINY.shape, valid_only=True, cost=1.4 * listed)
    with pytest.raises(llm.BudgetExceeded, match="budget of arm main reached"):
        pilot.run_pilot("main", plan=loaded, client=dear.client(), entry=ENTRY, runs_dir=runs_dir,
                        plan_dir=plan_dir, budget=0.012)
    assert 0 < run.spending(runs_dir, "main") <= 0.012 < loaded.arm("main").budget and dear.answered < CALLS_PER_PARTICIPANT


def test_gate_holds_for_every_run_folder_however_it_was_made(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    arm, model = loaded.arm("main"), loaded.models["fake"]
    api = FakeAPI(TINY.shape, valid_only=True)

    # A main run folder that was not made by `run_arm`: it names no pilot.
    forged = start(plan_dir, runs_dir, loaded)
    with pytest.raises(llm.FatalAPIError, match=f"{forged.name} cannot be played: it names no pilot"):
        run.play_run(forged, plan=loaded, client=api.client())
    config = run.read_config(forged)
    named = {"run_id": "20260101-000000_tiny_main_pilot", "unit": "rough_accumulation_p000", "counts_as_data": True}
    (forged / "config.json").write_text(json.dumps({**config, "pilot": named}))
    with pytest.raises(llm.FatalAPIError, match="has no readable record of a passed pilot"):
        run.play_run(forged, plan=loaded, client=api.client())
    shutil.rmtree(forged)

    # A "pilot" folder that lists every unit of the arm.
    time.sleep(1.1)  # run folders are named by the second
    wide = start(plan_dir, runs_dir, loaded, tag="pilot", kind="pilot")
    with pytest.raises(run.ResumeMismatch, match="a pilot plays exactly one unit, this folder lists 4"):
        pilot.complete_pilot(wide, plan=loaded, client=api.client())
    shutil.rmtree(wide)
    assert api.answered == 0

    # With a real pilot: a folder of the arm is played; one with a unit the arm does not have, or
    # with the counting pilot unit in it, is not.
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    answered = api.answered
    time.sleep(1.1)
    again = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0), ("rough", "accumulation", 1)],
                  pilot=record)
    with pytest.raises(llm.FatalAPIError, match="the pilot unit rough_accumulation_p000 counts as data and would be "
                                                "played a second time"):
        run.play_run(again, plan=loaded, client=api.client())
    config = run.read_config(again)
    (again / "config.json").write_text(json.dumps({**config, "units": [["rough", "accumulation", 7]]}))
    with pytest.raises(run.ResumeMismatch, match="its units are not units of arm main as the plan declares it"):
        run.play_run(again, plan=loaded, client=api.client())
    (again / "config.json").write_text(json.dumps({**config, "units": [["rough", "accumulation", 1]] * 2}))
    with pytest.raises(run.ResumeMismatch, match="a unit is listed twice"):
        run.play_run(again, plan=loaded, client=api.client())
    (again / "config.json").write_text(json.dumps({**config, "units": [["rough", "accumulation", 1]],
                                                   "pilot": {**config["pilot"], "counts_as_data": False}}))
    with pytest.raises(llm.FatalAPIError, match="disagree on whether the pilot unit counts as data"):
        run.play_run(again, plan=loaded, client=api.client())
    assert api.answered == answered
    (again / "config.json").write_text(json.dumps({**config, "units": [["rough", "accumulation", 1]]}))
    run.play_run(again, plan=loaded, client=api.client())
    assert api.answered == answered + CALLS_PER_PARTICIPANT
    # The gate is asked again on every resume: a pilot folder damaged later closes it.
    (pilot_dir / "trials.csv").write_text("changed")
    with pytest.raises(llm.FatalAPIError, match="its folder does not verify"):
        run.play_run(again, plan=loaded, client=api.client())


def test_a_pilot_covers_the_arm_as_it_was_declared(tmp_path, tasks, monkeypatch):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert record["ok"] and record["counts_as_data"] and record["unit"] == "rough_accumulation_p000"
    assert record["units_hash"] == run.units_hash(loaded.arm("main"), runs_dir)
    answered = api.answered

    # Other seeds, or other cells: the pilot was a sample of another set of units.
    later = ARM.format(name="main", task="tiny", reply="answer-only", budget=1.0, pilot_counts="true")
    for changed in (later.replace("first_participant = 0", "first_participant = 50"),
                    later.replace('"smooth/maximization"', '"smooth/accumulation"'),
                    later.replace("participants = 2", "participants = 3")):
        (plan_dir / "plan.toml").write_text(changed, encoding="utf-8")
        moved = plan.load_plan(plan_dir)
        arm, model = moved.arm("main"), moved.models["fake"]
        assert run.settings_hash(arm, model) == record["settings_hash"] and run.units_hash(arm, runs_dir) != record["units_hash"]
        assert run.find_pilot(runs_dir, arm, model) is None
        with pytest.raises(llm.FatalAPIError, match="no passed pilot"):
            run.run_arm("main", plan=moved, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
        with pytest.raises(llm.FatalAPIError, match=r"changed since the pilot|exactly one unit of the arm"):
            pilot.confirm_pilot(pilot_dir, record, arm, model, runs_dir)
    assert api.answered == answered

    # A main run folder that relies on a counting pilot whose unit its arm does not have: the
    # pilot's participant must not enter the arm's data.
    (plan_dir / "plan.toml").write_text(later.replace("first_participant = 0", "first_participant = 50"), encoding="utf-8")
    moved = plan.load_plan(plan_dir)
    monkeypatch.setattr(run, "require_pilot", lambda *args, **kwargs: None)  # as if the gate had been passed
    time.sleep(1.1)  # run folders are named by the second
    run_dir = run.start_arm_run(moved.arm("main"), moved.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir,
                                units=[("rough", "accumulation", 50)], pilot=record)
    run.play_run(run_dir, plan=moved, client=api.client())
    with pytest.raises(ValueError, match="the pilot unit rough_accumulation_p000 of .* is not a unit of the arm"):
        run.load_arm_trials("main", runs_dir)


def test_an_arm_is_started_once_and_a_refused_process_leaves_no_folder(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    folders = lambda: sorted(path.name for path in runs_dir.iterdir() if path.is_dir() and path.name != run.ARM_LOCKS)
    other = run.Lock(runs_dir / "lock", "the runs folder")  # as another process playing paid arms would hold it
    other.acquire()
    with pytest.raises(run.Locked):
        pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert folders() == [] and api.answered == 0
    other.release()
    pilot_dir, _ = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    other.acquire()
    with pytest.raises(run.Locked):
        run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert folders() == [pilot_dir.name]
    other.release()

    run_dir = run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    answered = api.answered
    with pytest.raises(llm.FatalAPIError, match=f"arm main already has a main run folder .{run_dir.name}.; an arm is "
                                                f"played once. Continue it with: python -m pipeline.run --resume"):
        run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir, tag="again")
    assert api.answered == answered and folders() == sorted([pilot_dir.name, run_dir.name])
    assert len(run.load_arm_trials("main", runs_dir).drop_duplicates(["env_class", "goal", "participant"])) == 4


def test_an_arm_is_played_by_one_process_at_a_time_and_other_arms_alongside(tmp_path, tasks, monkeypatch):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    settings = dict(plan=loaded, entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    folders = lambda: sorted(path.name for path in runs_dir.iterdir() if path.is_dir() and path.name != run.ARM_LOCKS)
    other = run.Lock(run.arm_lock_path(runs_dir, "main"), "arm main")  # as a second process playing the arm holds it
    other.acquire()
    with pytest.raises(run.Locked, match="arm main is in use by another run"):
        pilot.run_pilot("main", client=api.client(), **settings)
    assert folders() == [] and api.answered == 0
    other.release()
    pilot_dir, _ = pilot.run_pilot("main", client=api.client(), **settings)
    other.acquire()
    with pytest.raises(run.Locked, match="arm main is in use by another run"):
        run.run_arm("main", client=api.client(), **settings)
    assert folders() == [pilot_dir.name]
    other.release()

    # The check that the arm has no main run yet and the creation of its folder are one step:
    # a second start between them is refused, and only one main run folder is made.
    started, refused = run.start_arm_run, []

    def second_start_meanwhile(*args, **kwargs):
        if not refused:
            def second():
                try:
                    run.run_arm("main", client=api.client(), tag="second", **settings)
                    refused.append("not refused")
                except run.Locked as error:
                    refused.append(str(error))
            racing = threading.Thread(target=second)
            racing.start()
            racing.join()
        return started(*args, **kwargs)

    monkeypatch.setattr(run, "start_arm_run", second_start_meanwhile)
    another = run.Lock(run.arm_lock_path(runs_dir, "another"), "arm another")  # another arm in play elsewhere
    another.acquire()
    run_dir = run.run_arm("main", client=api.client(), **settings)
    another.release()
    assert refused == ["arm main is in use by another run of this process"]
    assert folders() == sorted([pilot_dir.name, run_dir.name])

    # Resuming a folder of the arm takes the arm's lock too.
    other.acquire()
    with pytest.raises(run.Locked, match="arm main is in use by another run"):
        run.play_run(run_dir, plan=loaded, client=api.client())
    other.release()
    run.play_run(run_dir, plan=loaded, client=api.client())


def test_what_the_pilot_counts_as_is_declared_before_it_is_run(tmp_path, tasks):
    plan_dir, runs_dir, declared = experiment(tmp_path, pilot_counts="false")
    api = FakeAPI(TINY.shape, valid_only=True)
    first_dir, first = pilot.run_pilot("main", plan=declared, client=api.client(), entry=ENTRY,
                                       runs_dir=runs_dir, plan_dir=plan_dir)
    assert first["ok"] and first["counts_as_data"] is False
    _, _, flipped = experiment(tmp_path, pilot_counts="true")
    assert run.settings_hash(flipped.arm("main"), flipped.models["fake"]) == first["settings_hash"]
    answered = api.answered
    with pytest.raises(llm.FatalAPIError, match="was run under pilot_counts = false, the plan now says "
                                                "pilot_counts = true"):
        run.run_arm("main", plan=flipped, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert api.answered == answered and len([p for p in runs_dir.iterdir() if p.is_dir() and p.name != run.ARM_LOCKS]) == 1
    arm, model = flipped.arm("main"), flipped.models["fake"]
    assert run.find_pilot(runs_dir, arm, model) is None
    assert run.find_pilot(runs_dir, arm, model, as_declared=False)["run_id"] == first_dir.name

    # A new pilot under the new declaration opens the gate; the first pilot stays a check.
    time.sleep(1.1)  # run folders are named by the second
    second_dir, second = pilot.run_pilot("main", plan=flipped, client=api.client(), entry=ENTRY,
                                         runs_dir=runs_dir, plan_dir=plan_dir)
    assert second["counts_as_data"] is True
    run_dir = run.run_arm("main", plan=flipped, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert run.read_config(run_dir)["pilot"]["run_id"] == second_dir.name
    assert len(run.read_config(run_dir)["units"]) == 3
    assert set(run.load_arm_trials("main", runs_dir)["run_id"]) == {second_dir.name, run_dir.name}


def test_a_pilot_of_unreadable_replies_does_not_pass(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)

    def piloted(text, folder):
        def change(data, n):
            if text is not None:
                data["choices"][0]["message"]["content"] = text(data["choices"][0]["message"]["content"], n)

        directory = tmp_path / folder
        directory.mkdir()
        plan_dir, runs_dir, loaded = experiment(directory)
        return pilot.run_pilot("main", plan=loaded, client=FakeAPI(TINY.shape, change=change, valid_only=True).client(),
                               entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)[1]

    # Every call served as asked, cached and cheap, and not one reply that names a tile.
    record = piloted(lambda reply, n: "ANSWER: the middle one", "silent")
    failed = {name for name, check in record["checks"].items() if not check["ok"]}
    assert not record["ok"] and failed == {"valid", "form", "rounds"}
    assert record["checks"]["valid"]["detail"] == "0 of 24 replies could be read"  # 8 rounds, 3 replies each
    assert record["checks"]["rounds"]["detail"] == "8 rounds ended early"
    # Valid tiles, but with words around the requested line: the arm asks for the answer alone.
    record = piloted(lambda reply, n: "I choose this one.\n" + reply, "wordy")
    assert not record["ok"] and {n for n, c in record["checks"].items() if not c["ok"]} == {"form"}
    assert record["checks"]["form"]["detail"] == "0 of 20 replies were exactly in the requested form"
    # One reply in ten may be off: 2 unreadable of 22 is within the allowance, 3 of 23 is not.
    record = piloted(lambda reply, n: "Hm." if n in (3, 9) else reply, "few")
    assert record["ok"] and record["checks"]["valid"]["detail"] == "20 of 22 replies could be read"
    assert record["checks"]["rounds"]["ok"] and record["checks"]["form"]["ok"]
    record = piloted(lambda reply, n: "Hm." if n in (3, 9, 15) else reply, "more")
    assert not record["checks"]["valid"]["ok"] and record["checks"]["rounds"]["ok"]

    # The projection counts every call the pilot unit needed, not one call per click.
    record = piloted(lambda reply, n: "Hm." if n in (3, 9) else reply, "projection")
    projection = record["projection"]
    assert projection["calls"] == 22 and projection["remaining_calls"] == 3 * 22
    assert projection["arm_projected"] == pytest.approx(0.0001 * 22 * 4)
    assert record["estimate"]["calls"] == 4 * CALLS_PER_PARTICIPANT  # the dry run assumes one reply per click


def test_pilot_refuses_a_participant_it_cannot_afford(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape)
    with pytest.raises(llm.FatalAPIError, match="above the pilot budget"):
        pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir,
                        plan_dir=plan_dir, budget=0.0001)
    assert api.answered == 0 and sorted(path.name for path in runs_dir.iterdir()) == ["_locks", "lock"]  # no run folder was made


def test_think_aloud_and_reasoning_raise_the_estimate(tmp_path, tasks):
    roomy = MODELS.replace("max_tokens = 100", "max_tokens = 900")
    _, _, plain = experiment(tmp_path, models=roomy)
    _, _, aloud = experiment(tmp_path, reply="think-aloud", models=roomy)
    _, _, thinking = experiment(tmp_path, models=roomy.replace('reasoning = "none"', 'reasoning = "low"'))
    tokens = [pilot.expected_output_tokens(p.arm("main"), p.models["fake"]) for p in (plain, aloud, thinking)]
    assert tokens == [12, 162, 462]


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def test_command_line_plays_a_reference_agent(tmp_path, tasks, monkeypatch, capsys):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    run.main(["--agent", "random", "--task", "tiny", "--classes", "rough", "--goals", "accumulation",
              "--structure", "shuffled", "--participants", "2", "--first-participant", "3", "--tag", "check"])
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert run_dir.name.endswith("_tiny_random_check")
    trials = pd.read_csv(run_dir / "trials.csv")
    assert sorted(trials["participant"].unique()) == [3, 4] and (trials["structure"] == "shuffled").all()
    assert f"run folder: runs/{run_dir.name}" in capsys.readouterr().out


def test_command_line_refuses_a_paid_run_with_uncommitted_code(monkeypatch):
    monkeypatch.setattr(run, "uncommitted_changes", lambda: " M pipeline/run.py")
    monkeypatch.setattr(llm, "api_key", lambda: pytest.fail("no client may be made"))
    monkeypatch.setattr(run, "load_plan", lambda directory=None: plan.Plan({}, {"x": None}, ()))
    with pytest.raises(SystemExit, match="commit pipeline/ and experiment/ before a paid run"):
        run.main(["--arm", "x"])
    with pytest.raises(SystemExit):
        run.main(["--arm", "x", "--agent", "random"])


def test_command_line_reports_an_undeclared_arm(monkeypatch):
    monkeypatch.setattr(run, "uncommitted_changes", lambda: "")
    with pytest.raises(SystemExit, match="no arm 'not-declared' in plan.toml"):
        run.main(["--arm", "not-declared"])
    with pytest.raises(SystemExit, match="no arm 'not-declared' in plan.toml"):
        pilot.main(["--arm", "not-declared"])


def test_settings_hash_follows_what_the_model_is_sent(tmp_path, tasks):
    _, _, base = experiment(tmp_path)
    reference = run.settings_hash(base.arm("main"), base.models["fake"])
    same = [experiment(tmp_path, budget=3.0), experiment(tmp_path, pilot_counts="false")]
    different = [experiment(tmp_path, task_name="tiny-3d"),
                 experiment(tmp_path, models=MODELS.replace('cache = "marker"', 'cache = "implicit"')),
                 experiment(tmp_path, models=MODELS.replace('provider = "vendor"', 'provider = "other"'))]
    assert all(run.settings_hash(p.arm("main"), p.models["fake"]) == reference for _, _, p in same)
    assert all(run.settings_hash(p.arm("main"), p.models["fake"]) != reference for _, _, p in different)


def test_settings_hash_follows_the_wording_of_the_prompt(tmp_path, tasks, monkeypatch):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    arm, model = loaded.arm("main"), loaded.models["fake"]
    reference = run.settings_hash(arm, model)
    api = FakeAPI(TINY.shape, valid_only=True)
    pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    # The same version name with one sentence worded differently is another prompt.
    monkeypatch.setitem(prompt.TEXT, "decision", "Which tile will you click next?")
    assert run.settings_hash(arm, model) != reference
    assert run.find_pilot(runs_dir, arm, model) is None  # the pilot does not cover it
    monkeypatch.undo()
    monkeypatch.setitem(task.TASKS, TINY.name, TINY)
    assert run.settings_hash(arm, model) == reference
    other = type(arm)(**{**arm.__dict__, "prompt": "board"})
    assert run.settings_hash(other, model) != reference
    assert run.settings_hash(type(arm)(**{**arm.__dict__, "think_words": 50}), model) != reference


def test_pilot_fails_when_the_cache_is_hit_too_rarely(tmp_path, tasks):
    def change(data, n):
        if n % 4 == 0:  # a quarter of the calls is billed in full: fewer than 90% read the cache
            data["usage"]["prompt_tokens_details"]["cached_tokens"] = 0

    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert not record["ok"] and not record["checks"]["cache"]["ok"]
    assert record["checks"]["cache"]["detail"].startswith("14 of 19 calls after the first")
    assert all(check["ok"] for name, check in record["checks"].items() if name != "cache")
    assert (pilot_dir / "pilot_failed.json").exists()
    # A configuration that expects no caching has no such check.
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    plan_dir, runs_dir, plain = experiment(plain_dir, models=MODELS.replace('cache = "marker"', 'cache = "none"'))
    _, record = pilot.run_pilot("main", plan=plain, client=FakeAPI(TINY.shape, change=change, valid_only=True).client(),
                                entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert record["ok"] and "cache" not in record["checks"]


def test_cost_guard_stops_at_one_and_a_half_times_the_list_price_of_the_reported_tokens(tmp_path, tasks):
    listed = llm.list_price(ENTRY, 500, 8)  # the fake API reports 500 prompt and 8 output tokens
    assert listed == pytest.approx(500 * 1.25e-6 + 8 * 5e-6)
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    below = FakeAPI(TINY.shape, valid_only=True, cost=1.45 * listed)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=below.client())
    assert below.answered == CALLS_PER_PARTICIPANT and not any(c["guard"] for c in calls_of(run_dir))

    above = FakeAPI(TINY.shape, valid_only=True, cost=1.55 * listed)
    time.sleep(1.1)  # run folders are named by the second
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 1)])
    with pytest.raises(llm.FatalAPIError, match="more than 1.5 times its list price"):
        run.play_run(run_dir, plan=loaded, client=above.client())
    (call,) = calls_of(run_dir)
    assert call["void"] is False and call["cost"] == pytest.approx(1.55 * listed)  # paid, logged, data


def test_a_reply_that_used_the_whole_output_limit_counts_as_cut_off(tmp_path, tasks):
    line = {"finish_reason": "stop", "tokens": {"output": 99}}
    assert not run.at_limit(line, 100)
    assert run.at_limit({**line, "tokens": {"output": 100}}, 100) and run.at_limit({**line, "finish_reason": "length"}, 100)

    def change(data, n):  # some providers end such a reply with "stop"
        if n in (2, 5, 11):
            data["usage"]["completion_tokens"] = 100

    run_dir, _, _ = stopped_run(tmp_path, change, match="3 of 11 calls of the arm ended at the output limit of 100")
    assert [c["finish_reason"] for c in calls_of(run_dir)] == ["stop"] * 11


def test_a_configuration_without_caching_is_not_stopped_for_missing_cache_hits(tmp_path, tasks):
    def change(data, n):
        data["usage"]["prompt_tokens_details"]["cached_tokens"] = 0

    plan_dir, runs_dir, loaded = experiment(tmp_path, models=MODELS.replace('cache = "marker"', 'cache = "none"'))
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    run.play_run(run_dir, plan=loaded, client=api.client())
    calls = calls_of(run_dir)
    assert len(calls) == CALLS_PER_PARTICIPANT > run.CACHE_PATIENCE and not any(c["guard"] for c in calls)
    assert "cache_control" not in calls[0]["request"]["messages"][0]["content"][0]
    assert json.loads((run_dir / "summary.json").read_text())["cache_hit_share"] == 0


def test_pilot_checks_budget_states_and_reasoning(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path, pilot_counts="false")
    arm, model = loaded.arm("main"), loaded.models["fake"]
    api = FakeAPI(TINY.shape, valid_only=True)
    pilot_dir, record = pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert record["ok"]
    estimate = pilot.estimate_arm(arm, model, ENTRY, runs_dir)

    # Budget: the pilot's cost per call times the calls that remain, plus what was spent.
    projected = 0.0001 * CALLS_PER_PARTICIPANT * 5
    for budget, ok in ((projected + 0.0001, True), (projected - 0.0001, False)):
        poorer = type(arm)(**{**arm.__dict__, "budget": budget})
        check = pilot.check_pilot(pilot_dir, poorer, model, estimate, runs_dir)["checks"]["budget"]
        assert check["ok"] is ok and check["detail"] == f"projected ${projected:.2f} of ${budget:.2f}"
    _, _, lowered = experiment(tmp_path, pilot_counts="false", budget=projected - 0.0001)
    with pytest.raises(llm.FatalAPIError, match=r"the pilot checks do not pass on its logs now \(budget\)"):
        run.run_arm("main", plan=lowered, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)

    # States: a pilot that asked one state again and again has verified nothing about caching.
    log = next((pilot_dir / "calls").glob("*.jsonl"))
    original = log.read_bytes()
    calls = run.read_calls(log)
    same = json.loads(json.dumps(calls))
    for call in same:
        call["request"]["messages"][0]["content"][1]["text"] = calls[0]["request"]["messages"][0]["content"][1]["text"]
    fakes.write_calls(log, same)
    check = pilot.check_pilot(pilot_dir, arm, model, estimate, runs_dir)["checks"]["states"]
    assert not check["ok"] and check["detail"] == "1 distinct states in 20 decisions"
    log.write_bytes(original)
    assert pilot.check_pilot(pilot_dir, arm, model, estimate, runs_dir)["checks"]["states"]["ok"]

    # Reasoning: a configuration that should think and reports no reasoning tokens fails.
    thinking_dir = tmp_path / "thinking"
    thinking_dir.mkdir()
    models = MODELS.replace('reasoning = "none"', 'reasoning = "low"').replace("max_tokens = 100", "max_tokens = 900")
    plan_dir, runs_dir, thinking = experiment(thinking_dir, models=models)
    _, record = pilot.run_pilot("main", plan=thinking, client=FakeAPI(TINY.shape, valid_only=True).client(),
                                entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert not record["ok"] and not record["checks"]["reasoning"]["ok"]
    assert record["checks"]["reasoning"]["detail"] == "0 of 20 calls with reasoning tokens; reasoning is low"

    def think(data, n):
        data["usage"]["completion_tokens_details"]["reasoning_tokens"] = 200
        data["usage"]["completion_tokens"] = 208

    time.sleep(1.1)  # run folders are named by the second
    _, record = pilot.run_pilot("main", plan=thinking, client=FakeAPI(TINY.shape, valid_only=True, change=think).client(),
                                entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert record["checks"]["reasoning"] == {"ok": True, "detail": "20 of 20 calls with reasoning tokens; reasoning is low"}


def test_files_hidden_from_git_count_as_uncommitted(monkeypatch):
    listing = "H pipeline/run.py\nh pipeline/llm.py\nS experiment/plan.toml\nH experiment/models.toml\ns pipeline/x.py\n"
    assert run.hidden_from_git(listing).splitlines() == [
        "hidden from git status (assume-unchanged or skip-worktree): pipeline/llm.py",
        "hidden from git status (assume-unchanged or skip-worktree): experiment/plan.toml",
        "hidden from git status (assume-unchanged or skip-worktree): pipeline/x.py"]
    assert run.hidden_from_git("H pipeline/run.py\n") == ""

    class Done:
        def __init__(self, stdout):
            self.returncode, self.stdout, self.stderr = 0, stdout, ""

    def git(command, **kwargs):
        return Done("" if command[1] == "status" else "H pipeline/run.py\nh pipeline/prompt.py\n")

    monkeypatch.setattr(run.subprocess, "run", git)
    assert run.uncommitted_changes() == "hidden from git status (assume-unchanged or skip-worktree): pipeline/prompt.py"
    monkeypatch.setattr(llm, "api_key", lambda: pytest.fail("no client may be made"))
    monkeypatch.setattr(run, "load_plan", lambda directory=None: plan.Plan({}, {"x": None}, ()))
    with pytest.raises(SystemExit, match="hidden from git status .* pipeline/prompt.py"):
        run.main(["--arm", "x"])
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: Done(""))
    assert run.uncommitted_changes() == ""


def test_the_human_data_is_pinned_in_every_run_folder(tmp_path, tasks, monkeypatch):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    digest = run.data_hash()
    assert len(digest) == 64 and digest == run.data_hash()
    paid = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    reference = run.start_reference_run("random", TINY, ["rough"], ["accumulation"], "structured", 1, runs_dir=runs_dir)
    assert run.read_config(paid)["data_hash"] == run.read_config(reference)["data_hash"] == digest
    run.play_run(reference)
    assert verify.verify(reference).ok
    # Another file, or another byte, is another hash; a run started on other data does not verify.
    copy = tmp_path / "root"
    shutil.copytree(run.ROOT / "data" / "wu2018" / "environments", copy / "data" / "wu2018" / "environments")
    monkeypatch.setattr(run, "ROOT", copy)
    run.data_hash.cache_clear()
    part = run.data_hash()
    (copy / "data" / "wu2018" / "note.txt").write_text("x")
    run.data_hash.cache_clear()
    more = run.data_hash()
    assert len({digest, part, more}) == 3
    assert "the human data in data/wu2018/ is not the data the run was started with" in verify.verify(reference).problems[0]
    monkeypatch.undo()
    run.data_hash.cache_clear()
    assert run.data_hash() == digest


def test_the_human_data_hash_does_not_depend_on_the_system_or_the_readme():
    # The hash of the files of data/wu2018 in this repository, which a new run folder records;
    # it may not depend on the system, the line ends of the checkout or the folder's README.
    run.data_hash.cache_clear()
    assert run.data_hash() == "bfe713c5ba49d94c25896d74c77a88e33f61da5d48b32ae8dfed727be973dec2"
    # Files go in the order of their paths as strings: an upper-case name comes first on every
    # system, also on one where paths compare without case.
    folder = run.ROOT / "data" / "wu2018"
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert names[0] == "LICENSE" and "README.md" in names
    run.data_hash.cache_clear()


def test_structure_is_part_of_the_settings_a_pilot_covers(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    arm, model = loaded.arm("main"), loaded.models["fake"]
    shuffled = type(arm)(**{**arm.__dict__, "structure": "shuffled"})
    assert run.settings_hash(shuffled, model) != run.settings_hash(arm, model)
    assert run.units_hash(shuffled, runs_dir) == run.units_hash(arm, runs_dir)  # the same participants
    api = FakeAPI(TINY.shape, valid_only=True)
    pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert run.find_pilot(runs_dir, arm, model) is not None and run.find_pilot(runs_dir, shuffled, model) is None


def test_a_unit_makes_no_call_once_the_run_is_stopping(tmp_path, tasks):
    plan_dir, runs_dir, loaded = experiment(tmp_path)
    api = FakeAPI(TINY.shape, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded, units=[("rough", "accumulation", 0)])
    session = run.Session(run_dir, api.client(), llm.Budget(1.0))
    unit = session.arm_run.unit("rough_accumulation_p000", "fixed part\n\n")
    session.stop.set()
    with pytest.raises(run.RunStopped):
        run.call_and_log("decision", unit, "state", round_index=0, click=1, attempt=1, parse=lambda text: {})
    assert api.answered == 0 and not unit.log_path.exists() and session.arm_run.budget.reserved == 0
    with pytest.raises(ValueError, match="unknown kind of call"):
        run.call_and_log("guess", unit, "state", round_index=0, click=1, attempt=1, parse=lambda text: {})

    # One unit's fatal error stops the others before their next call.
    def change(data, n):
        if n == 5:
            data["provider"] = "Elsewhere"

    other = tmp_path / "stopping"
    other.mkdir()
    plan_dir, runs_dir, loaded = experiment(other)
    api = FakeAPI(TINY.shape, change=change, valid_only=True)
    run_dir = start(plan_dir, runs_dir, loaded)
    with pytest.raises(llm.FatalAPIError, match="served by 'Elsewhere'"):
        run.play_run(run_dir, plan=loaded, client=api.client(), workers=1)
    assert api.answered == 5  # four units in the folder; the three after the failing one never called


def test_units_that_share_a_prefix_can_be_opened_at_the_same_time(tmp_path):
    """Several threads store the same fixed part at once; each must find the whole text,
    never a file that another thread has created but not yet filled."""
    run_dir = tmp_path / "run"
    prefix = "the same fixed part " * 200_000  # large, so that writing it takes a while
    models_file = tmp_path / "models.toml"
    models_file.write_text(MODELS, encoding="utf-8")
    model = plan.load_models(models_file)["fake"]
    client = FakeAPI(TINY.shape).client()
    errors: list[BaseException] = []
    go = threading.Event()

    def open_unit(number: int) -> None:
        go.wait()
        try:
            run.Unit(run_dir, f"unit{number}", model, ENTRY, client, llm.Budget(1.0), prefix)
        except BaseException as error:  # noqa: BLE001 - the test reports whatever went wrong
            errors.append(error)

    threads = [threading.Thread(target=open_unit, args=(number,)) for number in range(16)]
    for thread in threads:
        thread.start()
    go.set()
    for thread in threads:
        thread.join()
    assert errors == []
    stored = list((run_dir / "prefixes").iterdir())
    assert [path.name for path in stored] == [f"{run.sha256(prefix)}.txt"]
    assert stored[0].read_bytes() == prefix.encode("utf-8")


def test_a_run_or_pilot_asked_for_subscription_backends_only_refuses_a_paid_arm(tmp_path, monkeypatch):
    """`--subscription-only` (what the queue passes) refuses an arm whose configuration is
    not on a subscription backend, before any client is made or anything is written."""
    _, runs_dir, loaded = fakes.experiment(tmp_path, fakes.PLAY.format(name="paid", task="wu2018"))
    monkeypatch.setattr(run, "load_plan", lambda *args, **kwargs: loaded)
    monkeypatch.setattr(pilot, "load_plan", lambda *args, **kwargs: loaded)
    monkeypatch.setattr(run, "RUNS", runs_dir)
    monkeypatch.setattr(run, "uncommitted_changes", lambda: "")
    monkeypatch.setattr(run.llm, "client_for", lambda model: (_ for _ in ()).throw(AssertionError("a client")))
    for main in (run.main, pilot.main):
        with pytest.raises(SystemExit, match="not on a subscription backend"):
            main(["--arm", "paid", "--subscription-only"])
    assert not any(runs_dir.iterdir())


def test_the_lock_of_an_arm_never_is_a_lock_file_of_the_runs_folder(tmp_path):
    """Arm locks live in a folder of their own, so an arm named `ledger` or `lock` holds
    neither the ledger's lock nor the runs folder's."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for name in ("ledger", "lock"):
        assert run.arm_lock_path(runs_dir, name).parent == runs_dir / "_locks"
    with run.arm_played(runs_dir, "ledger"):
        ledger = run.Lock(runs_dir / run.LEDGER_LOCK, "the ledger")
        ledger.acquire()  # refused while the arm's lock was the ledger's lock file
        ledger.release()
