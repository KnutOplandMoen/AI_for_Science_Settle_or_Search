"""Verification of run folders: intact runs pass, every kind of damage is reported."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import fakes
from fakes import ENTRY, SMALL, FakeAPI
from pipeline import llm, run, verify


@pytest.fixture(autouse=True)
def gate(request, monkeypatch):
    """Most tests start a run folder directly, without a pilot. The pilot gate of `play_run`
    stays in force only for tests with `pilot` or `gate` in their name."""
    if not any(word in request.node.name for word in ("pilot", "gate")):
        monkeypatch.setattr(run, "require_pilot", lambda *args, **kwargs: None)


@pytest.fixture
def tasks(monkeypatch):
    fakes.register_tasks(monkeypatch)


def sometimes_invalid(prefix, state):
    """A decision reply that is invalid for about one state in seven."""
    if "Which tile do you click next?" in state and sum(map(ord, state)) % 7 == 0:
        return "ANSWER: (99, 99)"
    return None


@pytest.fixture
def played(tmp_path, tasks):
    """A finished run of the four participants of a play arm; returns (run folder, plan, API)."""
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, fakes.PLAY.format(name="main", task="small"))
    arm = loaded.arm("main")
    api = FakeAPI(SMALL.shape, reply=sometimes_invalid)
    run_dir = run.start_arm_run(arm, loaded.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run.play_run(run_dir, plan=loaded, client=api.client())
    return run_dir, loaded, api


def damaged(run_dir, tmp_path, name):
    """A copy of the run folder, with the ledger of its runs folder, in a runs folder of its own."""
    copy = tmp_path / "damaged" / name / run_dir.name
    shutil.copytree(run_dir, copy)
    shutil.copy(run_dir.parent / run.LEDGER, copy.parent / run.LEDGER)
    return copy


def edit_line(run_dir, unit, number, change):
    """Apply `change` to call `number` of a unit's call log."""
    log = run_dir / "calls" / f"{unit}.jsonl"
    calls = run.read_calls(log)
    change(calls[number])
    fakes.write_calls(log, calls)


def files(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


# --------------------------------------------------------------------------------------
# Intact runs
# --------------------------------------------------------------------------------------


def test_intact_play_run_is_verified_without_calls_or_writes(played):
    run_dir, _, api = played
    before, answered = files(run_dir), api.answered
    report = verify.verify(run_dir)
    assert report.ok and report.problems == []
    assert [check for _, check, _ in report.lines] == ["config", "landscapes", "prefixes", "units", "calls", "served", "ledger",
                                                      "tables", "summary"]
    assert files(run_dir) == before and api.answered == answered
    text = report.text()
    assert text.startswith(f"{run_dir.name}: verified") and "MISMATCH" not in text
    assert f"{answered} logged calls rendered and parsed again" in text
    trials = run_dir / "trials.csv"
    assert "(99, 99)" in (run_dir / "calls" / "rough_accumulation_p000.jsonl").read_text()  # invalid replies exist
    assert f"trials.csv: {len(trials.read_text().splitlines()) - 1} rows equal the rebuilt table" in text


def test_runs_of_every_kind_are_verified(tmp_path, tasks):
    arms = (fakes.PROBE.format(name="beliefs", task="small-3d", states="standard")
            + fakes.REPLAY.format(name="again", task="small", states="standard", mode="transplant"))
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    api = FakeAPI(SMALL.shape)
    for name in ("beliefs", "again"):
        arm = loaded.arm(name)
        run_dir = run.start_arm_run(arm, loaded.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
        run.play_run(run_dir, plan=loaded, client=api.client())
        report = verify.verify(run_dir)
        assert report.ok, report.text()
        assert sum(check == "tables" for _, check, _ in report.lines) == 2
    reference = run.start_reference_run("oracle", SMALL, ["smooth"], ["accumulation"], "shuffled", 2, runs_dir=runs_dir)
    run.play_run(reference)
    report = verify.verify(reference)
    assert report.ok and "2 units played again" in report.text()


def test_command_line_exit_code(played, tmp_path, capsys):
    run_dir, _, _ = played
    verify.main([str(run_dir)])
    assert "verified" in capsys.readouterr().out
    broken = damaged(run_dir, tmp_path, "cli")
    (broken / "trials.csv").write_text((broken / "trials.csv").read_text().replace(",True,", ",False,", 1))
    with pytest.raises(SystemExit) as exit_info:
        verify.main([str(run_dir), str(broken)])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert f"{run_dir.name}: verified" in out and out.count(f"{run_dir.name}: 1 mismatch(es)") == 1 and "MISMATCH  tables" in out
    with pytest.raises(SystemExit):
        verify.main([])


# --------------------------------------------------------------------------------------
# Damage
# --------------------------------------------------------------------------------------


def test_changed_state_text_in_the_log_is_found(played, tmp_path):
    run_dir, _, _ = played
    broken = damaged(run_dir, tmp_path, "state")

    def change(line):
        block = line["request"]["messages"][0]["content"][1]
        block["text"] = block["text"].replace("Number of clicks left", "Number of clicks  left")

    edit_line(broken, "rough_accumulation_p000", 4, change)
    report = verify.verify(broken)
    assert not report.ok and len(report.problems) == 1
    assert "rough_accumulation_p000, decision, round 0, click" in report.problems[0]
    assert "the logged request differs" in report.problems[0]
    assert verify.verify(run_dir).ok  # the original is untouched


def test_changed_reply_or_parse_in_the_log_is_found(played, tmp_path):
    run_dir, _, _ = played
    broken = damaged(run_dir, tmp_path, "reply")
    edit_line(broken, "smooth_maximization_p001", 0,
              lambda line: line["response"]["choices"][0]["message"].update(content="ANSWER: (1, 1) I think"))
    assert "the logged reply is parsed differently now" in verify.verify(broken).problems[0]

    broken = damaged(run_dir, tmp_path, "parse")
    edit_line(broken, "smooth_maximization_p001", 0, lambda line: line["parse"].update(tile=0, reason="ok"))
    problems = verify.verify(broken).problems
    assert len(problems) == 1 and "parsed differently" in problems[0]

    # A reply changed to another valid tile parses fine but no longer leads to the logged states.
    broken = damaged(run_dir, tmp_path, "other-tile")

    def change(line):
        line["response"]["choices"][0]["message"]["content"] = "ANSWER: (6, 6)"
        line["parse"] = {"tile": 35, "reason": "ok", "strict": True}

    # Edit the first valid reply, so that the next question is a new click (after an invalid
    # reply it would be another attempt at the same click, which the log no longer holds).
    log = broken / "calls" / "smooth_maximization_p001.jsonl"
    first_valid = next(i for i, line in enumerate(run.read_calls(log)) if line["parse"]["tile"] is not None)
    edit_line(broken, "smooth_maximization_p001", first_valid, change)
    assert "the logged request differs" in verify.verify(broken).problems[0]


def test_missing_and_extra_log_lines_are_found(played, tmp_path):
    run_dir, _, _ = played
    broken = damaged(run_dir, tmp_path, "missing")
    log = broken / "calls" / "rough_accumulation_p000.jsonl"
    calls = run.read_calls(log)
    fakes.write_calls(log, calls[:-1])
    assert "the log holds no reply to this question" in verify.verify(broken).problems[0]

    broken = damaged(run_dir, tmp_path, "extra")
    log = broken / "calls" / "rough_accumulation_p000.jsonl"
    fakes.write_calls(log, [*calls, {**calls[-1], "click": 99}])
    problems = verify.verify(broken).problems
    assert "1 logged call(s) the replay does not ask for" in problems[0] and problems[1].startswith("ledger: ")
    fakes.write_calls(log, [*calls, calls[-1]])
    assert "two logged replies to one question" in verify.verify(broken).problems[0]

    # A call whose reply was never parsed and checked is not verified data; lines that are not
    # a record followed by its completion are damage.
    fakes.write_calls(log, [*calls[:-1], {**calls[-1], "parse": None, "void": None, "guard": None}])
    assert "the logged reply was never parsed and checked" in verify.verify(broken).problems[0]
    fakes.write_calls(log, calls)
    lines = log.read_text(encoding="utf-8").splitlines()
    log.write_text("\n".join([*lines[:2], lines[1], *lines[2:]]) + "\n", encoding="utf-8")
    assert "line 3: a completion without its record line" in verify.verify(broken).problems[0]
    log.write_text("\n".join([lines[0], *lines[2:]]) + "\n", encoding="utf-8")
    assert "line 2: the call before it has no completion" in verify.verify(broken).problems[0]
    # A completion that names another question than the record before it.
    other = json.loads(lines[1])
    other["completes"][2] += 1
    log.write_text("\n".join([lines[0], json.dumps(other), *lines[2:]]) + "\n", encoding="utf-8")
    assert "line 2: a completion without its record line" in verify.verify(broken).problems[0]
    # Lines that are no line of a call log, and lines of a request that do not fit together.
    log.write_text("\n".join([*lines[:2], json.dumps({"time": "x", "note": "hello"}), *lines[2:]]) + "\n", encoding="utf-8")
    assert "line 3: not a line of a call log" in verify.verify(broken).problems[0]
    log.write_text("\n".join([*lines[:2], "[1, 2]", *lines[2:]]) + "\n", encoding="utf-8")
    assert "line 3: not a JSON record" in verify.verify(broken).problems[0]
    key = calls[1]["kind"], calls[1]["round"], calls[1]["click"], calls[1]["attempt"]
    log.write_text("\n".join([*lines[:2], json.dumps({"unbilled": list(key), "why": "HTTP 503"}), *lines[2:]]) + "\n",
                   encoding="utf-8")
    assert "line 3: the end of a request that was never begun" in verify.verify(broken).problems[0]
    intent = json.dumps({"intent": ["decision", 0, 99, 1], "time": "2026-01-01T00:00:00+00:00", "reserved": 0.01})
    log.write_text("\n".join([*lines[:2], intent, *lines[2:]]) + "\n", encoding="utf-8")
    assert "line 4: the record of another request than the one begun" in verify.verify(broken).problems[0]
    log.write_text("\n".join([*lines[:4], "{not json", *lines[4:]]) + "\n", encoding="utf-8")
    assert "line 5: not a JSON record" in verify.verify(broken).problems[0]

    broken = damaged(run_dir, tmp_path, "stray")
    shutil.copy(log, broken / "calls" / "rough_accumulation_p009.jsonl")
    assert "call logs of no unit of the run: rough_accumulation_p009.jsonl" in verify.verify(broken).problems[0]


def test_changed_tables_cost_landscapes_and_prefixes_are_found(played, tmp_path):
    run_dir, _, _ = played
    broken = damaged(run_dir, tmp_path, "table")
    rows = (broken / "trials.csv").read_text().splitlines()
    cells = rows[3].split(",")
    cells[11] = str(int(cells[11]) + 1)  # the shown points of one click
    (broken / "trials.csv").write_text("\n".join([*rows[:3], ",".join(cells), *rows[4:]]) + "\n")
    problems = verify.verify(broken).problems
    assert problems == [f"tables: trials.csv differs from the rebuilt table, first at line 4 "
                        f"({len(rows)} stored lines, {len(rows)} rebuilt)"]

    broken = damaged(run_dir, tmp_path, "cost")
    edit_line(broken, "rough_accumulation_p000", 2, lambda line: line.update(cost=0.5))
    problems = verify.verify(broken).problems
    assert [problem.split(":")[0] for problem in problems] == ["served", "ledger", "summary"]
    assert "round 0, click 3, attempt 1: cost differ from what the logged response states" in problems[0]
    assert problems[2].startswith("summary: cost differ from the logs; cost: stored")

    broken = damaged(run_dir, tmp_path, "summary")
    summary = json.loads((broken / "summary.json").read_text())
    summary["calls"] += 1
    (broken / "summary.json").write_text(json.dumps(summary))
    assert verify.verify(broken).problems[0].startswith("summary: calls differ")

    broken = damaged(run_dir, tmp_path, "landscapes")
    stored = dict(np.load(broken / "landscapes.npz"))
    stored["rough"] = stored["rough"].copy()
    stored["rough"][0].flat[0] += 0.01
    np.savez_compressed(broken / "landscapes.npz", **stored)
    assert verify.verify(broken).problems == ["landscapes: differ from the regenerated ones for: rough"]

    # A run verified on another machine: the landscapes agree up to rounding in the last digits.
    elsewhere = damaged(run_dir, tmp_path, "rounding")
    stored = dict(np.load(elsewhere / "landscapes.npz"))
    stored["rough"] = stored["rough"] + 1e-12
    np.savez_compressed(elsewhere / "landscapes.npz", **stored)
    assert verify.verify(elsewhere).ok

    broken = damaged(run_dir, tmp_path, "prefix")
    prefix = next((broken / "prefixes").iterdir())
    prefix.write_text(prefix.read_text(encoding="utf-8").replace("8 different grids", "9 different grids"), encoding="utf-8")
    problems = verify.verify(broken).problems
    assert any(p.startswith("prefixes: content does not match the name") for p in problems)
    assert any("is not the fixed part of the prompt it is named after" in p for p in problems)


def test_unfinished_and_unreadable_runs_are_reported(tmp_path, tasks):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, fakes.PLAY.format(name="main", task="small"))
    api = FakeAPI(SMALL.shape, fail_after=20)
    run_dir = run.start_arm_run(loaded.arm("main"), loaded.models["fake"], ENTRY, runs_dir=runs_dir,
                                plan_dir=plan_dir, units=[("rough", "accumulation", 0)])
    with pytest.raises(llm.FatalAPIError):
        run.play_run(run_dir, plan=loaded, client=api.client())
    report = verify.verify(run_dir)
    assert not report.ok and report.problems[0] == "units: 1 units in config.json, the arm declares 4"
    assert "the log holds no reply to this question" in report.problems[1]
    assert "the log holds no reply to this question" in verify.verify(run_dir, units=False).problems[0]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert verify.verify(empty).problems[0].startswith("config: cannot open the run")


# --------------------------------------------------------------------------------------
# Changes that are consistent within the folder
# --------------------------------------------------------------------------------------


def with_summary(broken):
    """Bring summary.json in line with an edited log, as someone covering the edit would."""
    summary = json.loads((broken / "summary.json").read_text())
    (broken / "summary.json").write_text(json.dumps({**summary, **run.summarise(broken), "finished": True}))


def test_logged_calls_are_held_against_their_own_responses(played, tmp_path):
    run_dir, _, _ = played
    unit = "rough_accumulation_p000"

    def found(name, change, expected):
        broken = damaged(run_dir, tmp_path, name)
        edit_line(broken, unit, 2, change)
        with_summary(broken)
        problems = verify.verify(broken).problems
        assert any(problem.startswith("served: ") and expected in problem for problem in problems), problems

    found("cost", lambda line: line.update(cost=0.00001), "cost differ from what the logged response states")
    found("provider", lambda line: line.update(provider="Elsewhere"), "provider differ from what the logged response")
    found("model", lambda line: line.update(model="vendor/other-2"), "model differ from")
    found("tokens", lambda line: line["tokens"].update(reasoning=64), "tokens differ from")
    found("finish", lambda line: line.update(finish_reason="length"), "finish_reason differ from")
    found("time", lambda line: line.update(time="2020-01-01T00:00:00+00:00"), "its time is before that of the call before it")

    # Edits made in the logged response as well: the call no longer passes the checks it is logged to have passed.
    def other_provider(line):
        line["response"]["provider"] = line["provider"] = "Elsewhere"

    def reasoning(line):
        line["response"]["usage"]["completion_tokens_details"]["reasoning_tokens"] = line["tokens"]["reasoning"] = 64

    def dear(line):
        line["response"]["usage"]["cost"] = line["cost"] = 0.002

    def beyond(line):
        line["response"]["usage"]["cost"] = line["cost"] = line["reserved"] + 0.001

    def silent(line):
        del line["response"]["usage"]["cost"]
        line["cost"] = line["reserved"]

    found("served", other_provider, "logged as data, but fake: served by 'Elsewhere'")
    found("thinking", reasoning, "logged as data, but fake: the reply contains reasoning")
    found("dear", dear, "its cost should have stopped the run, and no guard is logged")
    found("beyond", beyond, "its cost should have stopped the run")
    found("silent", silent, "its cost should have stopped the run")
    assert verify.verify(run_dir).ok


def test_calls_in_another_order_than_they_were_made_are_found(played, tmp_path):
    run_dir, loaded, api = played
    broken = damaged(run_dir, tmp_path, "swapped")
    log = broken / "calls" / "rough_accumulation_p000.jsonl"
    calls = run.read_calls(log)
    fakes.write_calls(log, [calls[1], calls[0], *calls[2:]])
    problems = verify.verify(broken).problems
    assert "the logged reply stands before the reply to an earlier question" in problems[0]
    with pytest.raises(run.ResumeMismatch, match="a log holds its calls in the order they were made"):
        run.play_run(broken, plan=loaded, client=api.client())


def test_a_run_folder_holds_the_units_of_its_arm_and_the_ledger_keeps_what_was_spent(played, tmp_path):
    run_dir, _, _ = played
    spent = run.spending(run_dir.parent)
    assert spent == pytest.approx(sum(line["cost"] for line in run.read_ledger(run_dir.parent)))
    assert {line["run_id"] for line in run.read_ledger(run_dir.parent)} == {run_dir.name}
    assert set(run.read_ledger(run_dir.parent)[0]) == {"time", "arm", "run_id", "unit", "cost"}

    # A unit taken out of the folder: its config entry, its log, and tables and summary rebuilt without it.
    broken = damaged(run_dir, tmp_path, "dropped")
    config = run.read_config(broken)
    gone = config["units"].pop(1)
    (broken / "config.json").write_text(json.dumps(config))
    (broken / "calls" / f"{run.unit_name(*gone)}.jsonl").unlink()
    trials = pd.read_csv(broken / "trials.csv")
    kept = trials[~((trials["env_class"] == gone[0]) & (trials["participant"] == gone[2]))]
    kept.to_csv(broken / "trials.csv", index=False, lineterminator="\n")
    (broken / "summary.json").write_text(json.dumps(run.summarise(broken, {"trials.csv": run.trials_frame(kept.to_dict("records"))})))
    problems = verify.verify(broken).problems
    assert problems[0] == "units: 3 units in config.json, the arm declares 4"
    assert any(problem.startswith("ledger: ") for problem in problems)
    # What the unit cost is still counted.
    assert sum(line["cost"] for line in run.run_calls(broken)) < spent - 0.001
    assert run.spending(broken.parent) == run.spending(broken.parent, "main") == pytest.approx(spent)
    # A unit the arm does not have.
    config["units"][0] = ["rough", "accumulation", 9]
    (broken / "config.json").write_text(json.dumps(config))
    assert verify.verify(broken).problems[0] == "units: 3 units in config.json, the arm declares 4"
    config["units"] = run.read_config(run_dir)["units"][:3] + [["rough", "accumulation", 9]]
    (broken / "config.json").write_text(json.dumps(config))
    assert verify.verify(broken).problems[0] == "units: 4 units in config.json, the arm declares 4 others"


def test_a_summary_without_the_crash_counters_verifies_only_when_they_count_nothing(played, tmp_path):
    run_dir, _, _ = played
    older = damaged(run_dir, tmp_path, "older-summary")
    summary = json.loads((older / "summary.json").read_text())
    for key in run.CRASH_COUNTERS:
        assert summary.pop(key) == 0
    (older / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert verify.verify(older).ok
    log = next((older / "calls").glob("*.jsonl"))
    with log.open("a") as file:
        file.write(json.dumps({"intent": ["decision", 9, 1, 1], "time": "2099-01-01T00:00:00+00:00",
                               "reserved": 0.0}) + "\n")
    assert any("summary" in problem and "lost_calls" in problem for problem in verify.verify(older).problems)
