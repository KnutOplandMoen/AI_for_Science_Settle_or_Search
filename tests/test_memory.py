"""Memory arms: the record of earlier grids, a participant's own or borrowed from another arm."""
import json

import pandas as pd
import pytest

import fakes
from fakes import ENTRY, SMALL, FakeAPI
from pipeline import pilot, plan, prompt, run, task, verify
from pipeline.task import Round, grid_task, make_participant

ELSEWHERE = grid_task((6, 6), horizons=(14,), pool_size=12, name="small-elsewhere")  # other landscapes, same shape
PLAY = fakes.PLAY.replace("budget = 1.0", "budget = 8.0")  # a record makes a call dearer; the pilot checks that
OWN = PLAY.format(name="alone", task="small") + PLAY.format(name="remembers", task="small") + 'memory = "own"\n'
BORROWED = (PLAY.format(name="elsewhere", task=ELSEWHERE.name)
            + PLAY.format(name="other", task="small") + 'memory = "play:elsewhere"\n')


@pytest.fixture
def tasks(monkeypatch):
    fakes.register_tasks(monkeypatch)
    monkeypatch.setitem(task.TASKS, ELSEWHERE.name, ELSEWHERE)
    run.memory_pool.cache_clear()


def blocks(line):
    return line["request"]["messages"][0]["content"]


def play(tmp_path, arms, name):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    api = FakeAPI(SMALL.shape)
    pilot.run_pilot(name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run_dir = run.run_arm(name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    return plan_dir, runs_dir, loaded, run_dir


def test_record_lists_every_grid_in_click_order():
    plan_ = make_participant(SMALL, "rough", 0)
    first, second = Round(SMALL, plan_.rounds[0]), Round(SMALL, plan_.rounds[1])
    for tile in (3, 4, 3):
        first.choose(tile)
    second.choose(7)
    text = prompt.memory_text([prompt.finished(first), prompt.finished(second)], SMALL.shape)
    assert text.startswith("You have already finished grids 1 to 2.") and text.endswith("points\n\n")
    assert "Grid 1 (14 clicks):\nstart (revealed for you): " in text and "\n\nGrid 2 (14 clicks):\nstart" in text
    assert text.count("click 1: ") == 2 and f"click 3: {prompt.to_text(3, SMALL.shape)} -> {first.history[3].shown} points" in text
    one = prompt.memory_text([prompt.finished(first)], SMALL.shape)
    assert one.startswith("You have already finished grid 1. ") and "Grid 2" not in one
    assert prompt.memory_text([], SMALL.shape) == ""


def test_memory_wording_is_not_part_of_the_prompt_hash(monkeypatch):
    before, memory = prompt.prompt_hash("standard"), prompt.memory_hash()
    monkeypatch.setitem(prompt.MEMORY, "title", "Earlier grid {number}, {horizon} clicks:")
    assert prompt.prompt_hash("standard") == before and prompt.memory_hash() != memory


def test_own_memory_arm_shows_each_grid_the_grids_before_it(tmp_path, tasks):
    _, runs_dir, loaded, run_dir = play(tmp_path, OWN, "remembers")
    trials = pd.read_csv(run_dir / "trials.csv")
    for log in sorted((run_dir / "calls").glob("*.jsonl")):
        lines = run.read_calls(log)
        participant = int(log.stem.rsplit("_p", 1)[1])
        env_class, goal = log.stem.split("_")[:2]
        mine = trials[(trials["participant"] == participant) & (trials["env_class"] == env_class)]
        for line in lines:
            if line["round"] == 0:
                assert len(blocks(line)) == 2  # the first grid has nothing before it
                continue
            fixed, record, state = blocks(line)
            assert "text" not in record and record["file"] == f"prefixes/{record['sha256']}.txt"
            text = (run_dir / record["file"]).read_text(encoding="utf-8")
            assert run.sha256(text) == record["sha256"]
            assert f"finished grid{'s 1 to ' + str(line['round']) if line['round'] > 1 else ' 1'}." in text
            assert text.count("start (revealed for you)") == line["round"] and f"Grid {line['round'] + 1} (" not in text
            # the record of grid r holds exactly the trials of the rounds before it
            for earlier in range(line["round"]):
                rows = mine[mine["round"] == earlier].sort_values("click")
                listed = text.split(f"Grid {earlier + 1} (14 clicks):\n")[1].split("\n\n")[0].splitlines()
                assert [int(entry.rsplit(" -> ", 1)[1].split()[0]) for entry in listed] == rows["shown"].tolist()
            assert state["text"].startswith(f"This is grid {line['round'] + 1} of 8.")
    # one stored record per participant and later grid, besides the prefixes
    settings = run.read_config(run_dir)["settings_hash"]
    assert settings != run.settings_hash(loaded.arm("alone"), loaded.models["fake"])
    report = verify.verify(run_dir)
    assert report.ok, report.text()


def test_memory_arm_and_plain_arm_meet_the_same_rounds_and_differ_only_by_the_record(tmp_path, tasks):
    plan_dir, runs_dir, loaded, with_memory = play(tmp_path, OWN, "remembers")
    api = FakeAPI(SMALL.shape)
    pilot.run_pilot("alone", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    plain = run.run_arm("alone", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    a, b = pd.read_csv(with_memory / "trials.csv"), pd.read_csv(plain / "trials.csv")
    keys = ["participant", "env_class", "goal", "round"]
    first = lambda t: t[t["click"] == 0].set_index(keys)[["tile", "shown", "env_id", "scale", "horizon"]]
    assert first(a).equals(first(b))
    a0, b0 = (t[t["round"] == 0].reset_index(drop=True) for t in (a, b))
    assert a0.drop(columns="agent").equals(b0.drop(columns="agent"))  # grid 1: the same request, the same replies


def test_interrupted_memory_run_resumes_to_identical_trials(tmp_path, tasks):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, OWN)
    arm, model = loaded.arm("remembers"), loaded.models["fake"]
    _, record = pilot.run_pilot("remembers", plan=loaded, client=FakeAPI(SMALL.shape).client(), entry=ENTRY,
                                runs_dir=runs_dir, plan_dir=plan_dir)
    units = [unit for unit in run.Play.units(arm, runs_dir) if run.Play.label(unit) != record["unit"]]
    whole = run.start_arm_run(arm, model, ENTRY, runs_dir=runs_dir, plan_dir=plan_dir, tag="whole",
                              units=units, pilot=record)
    run.play_run(whole, plan=loaded, client=FakeAPI(SMALL.shape).client())
    api = FakeAPI(SMALL.shape, fail_after=40)
    cut = run.start_arm_run(arm, model, ENTRY, runs_dir=runs_dir, plan_dir=plan_dir, tag="cut",
                            units=units, pilot=record)
    with pytest.raises(Exception, match="HTTP 402"):
        run.play_run(cut, plan=loaded, client=api.client())
    api.fail_after = None
    run.play_run(cut, plan=loaded, client=api.client())
    assert (cut / "trials.csv").read_bytes() == (whole / "trials.csv").read_bytes()
    assert verify.verify(cut).ok


def test_a_changed_reply_in_the_log_breaks_the_records_built_on_it(tmp_path, tasks):
    _, _, _, run_dir = play(tmp_path, OWN, "remembers")
    log = sorted((run_dir / "calls").glob("*.jsonl"))[0]
    lines = run.read_calls(log)
    lines[0]["response"]["choices"][0]["message"]["content"] = "ANSWER: (6, 6)"
    lines[0]["parse"] = run.decision_record("ANSWER: (6, 6)", SMALL.shape)
    log.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert not verify.verify(run_dir).ok


def borrowed_run(tmp_path):
    """The source arm on another task, then the arm that borrows its rounds."""
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, BORROWED)
    api = FakeAPI(SMALL.shape)
    with pytest.raises(FileNotFoundError):  # the source arm has to be played first
        pilot.run_pilot("other", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    pilot.run_pilot("elsewhere", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    source_dir = run.run_arm("elsewhere", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir,
                             plan_dir=plan_dir)
    pilot.run_pilot("other", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run_dir = run.run_arm("other", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    return plan_dir, runs_dir, loaded, api, source_dir, run_dir


def listed(text):
    """The points of every grid of a record, grid by grid."""
    return [tuple(int(entry.rsplit(" -> ", 1)[1].split()[0]) for entry in block.splitlines()[1:])
            for block in text.strip().split("\n\n")[1:]]


def test_borrowed_memory_shows_rounds_of_the_other_arm_with_the_same_numbers_of_clicks(tmp_path, tasks):
    _, runs_dir, _, _, source_dir, run_dir = borrowed_run(tmp_path)
    source = run.load_arm_trials("elsewhere", runs_dir)
    histories = set()
    for (_, _, _), rows in source[source["goal"] == "accumulation"].groupby(["env_class", "participant", "round"]):
        histories.add(tuple(rows.sort_values("click")["shown"]))
    line = [l for l in run.read_calls(run_dir / "calls" / "rough_accumulation_p001.jsonl") if l["round"] == 7][0]
    shown = listed((run_dir / blocks(line)[1]["file"]).read_text(encoding="utf-8"))
    assert len(shown) == 7 and len(set(shown)) == 7 and set(shown) <= histories
    own = pd.read_csv(run_dir / "trials.csv")
    mine = own[(own["participant"] == 1) & (own["env_class"] == "rough")]
    assert not any(tuple(mine[mine["round"] == r].sort_values("click")["shown"]) in shown for r in range(7))
    # the run records which folders it drew from: the source's main run and the pilot that counts as data
    recorded = run.read_config(run_dir)["memory_source"]
    assert recorded["arm"] == "elsewhere" and source_dir.name in recorded["runs"] and len(recorded["runs"]) == 2
    assert verify.verify(run_dir).ok


def test_later_runs_of_the_source_arm_do_not_change_a_borrowed_record(tmp_path, tasks):
    plan_dir, runs_dir, loaded, api, _, run_dir = borrowed_run(tmp_path)
    arm, model = loaded.arm("elsewhere"), loaded.models["fake"]
    record = run.find_pilot(runs_dir, arm, model)
    units = [unit for unit in run.Play.units(arm, runs_dir) if run.Play.label(unit) != record["unit"]]
    more = run.start_arm_run(arm, model, ENTRY, runs_dir=runs_dir, plan_dir=plan_dir, tag="more",
                             units=units, pilot=record)
    run.play_run(more, plan=loaded, client=api.client())
    assert len(run.data_folders("elsewhere", runs_dir, "trials.csv")) == 3
    run.memory_pool.cache_clear()
    report = verify.verify(run_dir)
    assert report.ok, report.text()


def test_a_borrowed_record_cannot_be_rebuilt_without_its_source_and_that_is_reported(tmp_path, tasks):
    import shutil

    _, _, _, _, source_dir, run_dir = borrowed_run(tmp_path)
    shutil.rmtree(source_dir)
    run.memory_pool.cache_clear()
    report = verify.verify(run_dir)
    assert not report.ok and any(source_dir.name in problem for problem in report.problems)


def test_a_borrowed_round_is_cut_like_the_own_round_it_stands_for(tmp_path, tasks):
    _, runs_dir, loaded, _, _, _ = borrowed_run(tmp_path)
    plan_ = make_participant(SMALL, "rough", 5)
    memory = run.Memory(loaded.arm("other"), plan_, "accumulation", runs_dir)
    whole = prompt.FinishedRound(14, tuple((tile, 10) for tile in range(15)))
    short = prompt.FinishedRound(14, tuple((tile, 10) for tile in range(6)))  # ended early after 5 clicks
    record = listed(memory.context([whole, short, whole]))
    assert [len(grid) for grid in record] == [15, 6, 15]
    own = run.Memory(loaded.arm("elsewhere"), plan_, "accumulation", runs_dir)
    assert own.context([whole, short]) == ""  # an arm without memory shows nothing


@pytest.mark.parametrize("memory, message", [
    ('"sometimes"', "memory must be"), ('"play:nobody"', "needs a play arm"), ('"play:remembers"', "on another task"),
    ('"play:same-task"', "on another task")])
def test_memory_settings_are_checked(tmp_path, tasks, memory, message):
    arms = PLAY.format(name="same-task", task="small") + PLAY.format(name="remembers", task="small") + f"memory = {memory}\n"
    with pytest.raises(plan.PlanError, match=message):
        fakes.experiment(tmp_path, arms)


HUMAN = """
[arm.{name}]
kind = "play"
model = "fake"
task = "wu2018"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation", "smooth/accumulation"]
first_participant = 1
participants = 3
rounds = "human"
budget = 20.0
pilot_counts = true
workers = 2
"""


def test_memory_on_the_recorded_rounds_of_human_participants(tmp_path, tasks):
    """The comparison with people: the model plays a person's rounds, without and with the
    record of its earlier grids. Both arms meet that person's landscapes, start tiles, scales
    and round lengths."""
    from pipeline import human
    from pipeline.task import WU2018

    arms = HUMAN.format(name="as-people") + HUMAN.format(name="as-people-memory") + 'memory = "own"\n'
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    api = FakeAPI(WU2018.shape)
    tables = {}
    for name in ("as-people", "as-people-memory"):
        pilot.run_pilot(name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
        run_dir = run.run_arm(name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
        tables[name] = run.load_arm_trials(name, runs_dir)
        assert verify.verify(run_dir).ok
    people = human.participant_rounds()
    for name, trials in tables.items():
        assert sorted(trials["participant"].unique()) == [1, 2, 3]  # 1 and 2 had rough, 3 smooth; all accumulation
        starts = trials[trials["click"] == 0].sort_values(["participant", "round"])
        recorded = people[people["participant"].isin([1, 2, 3])].sort_values(["participant", "round"])
        for column, theirs in (("tile", "start_tile"), ("env_id", "env_id"), ("scale", "scale"), ("horizon", "horizon"),
                               ("env_class", "env_class")):
            assert starts[column].tolist() == recorded[theirs].tolist()
    line = [l for l in run.read_calls(next(runs_dir.glob("*as-people-memory_main/calls/rough_accumulation_p002.jsonl")))
            if l["round"] == 3][0]
    record = (next(runs_dir.glob("*as-people-memory_main")) / blocks(line)[1]["file"]).read_text(encoding="utf-8")
    mine = tables["as-people-memory"]
    mine = mine[mine["participant"] == 2]
    assert [len(grid) for grid in listed(record)] == [len(mine[mine["round"] == r]) for r in range(3)]
