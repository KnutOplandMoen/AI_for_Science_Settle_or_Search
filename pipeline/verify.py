"""Check a run folder against what the seeds and the current code produce.

    python -m pipeline.verify runs/<run_id> [runs/<run_id> ...]

Nothing is called and nothing is written. For each run folder:

    landscapes   the landscapes are regenerated from the seeds (for human rounds: read from
                 the human data) and compared with `landscapes.npz`, to within
                 `LANDSCAPE_TOLERANCE` (rounding of other linear-algebra libraries)
    prefixes     every stored prefix file has the SHA-256 it is named by
    units        a paid run folder holds the units its arm declares: all of them in a main
                 run (without the pilot unit, where that counts as data), the first in a pilot
    calls        every unit is replayed from its call log: each prompt (fixed part and state)
                 is rendered again and must equal the logged request exactly, each logged
                 reply is parsed again and must give the logged parse result, every logged
                 call must be one that the replay asks for, and the calls must stand in the
                 order in which the replay asks them
    served       every logged call is held against its own logged response: provider, model,
                 token counts, finish reason and cost must be the ones the response states;
                 a call logged as data must pass the served-as-asked check; a call whose
                 cost is above its reservation or above 1.5 times its list price, or whose
                 response states no cost, must carry the guard that stopped the run; times
                 must not run backwards. A call of a subscription backend is read as its
                 program recorded it (`cli.logged_reply`); it costs 0 and has no price or
                 reservation to be held against
    ledger       the amounts booked for the run in `runs/ledger.jsonl` add up to the costs in
                 its logs
    tables       `trials.csv` (or the probe and replay tables) is rebuilt from the
                 replay and compared with the stored file, character for character
    summary      call and cost totals and the other counts are recomputed from the logs and
                 compared with `summary.json`. A summary written before the crash counters
                 existed (`run.CRASH_COUNTERS`) may lack them where they count nothing

A reference run (no calls) is verified by letting its agent play again. The exit code is 0
only if every check of every folder passed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import llm, run

LANDSCAPE_TOLERANCE = 1e-9  # largest difference between a stored and a regenerated landscape value


@dataclass
class Report:
    """The outcome of verifying one run folder: lines `(passed, check, detail)`."""

    run_dir: Path
    lines: list[tuple[bool, str, str]] = field(default_factory=list)

    def add(self, passed: bool, check: str, detail: str) -> None:
        self.lines.append((bool(passed), check, detail))

    @property
    def ok(self) -> bool:
        return all(passed for passed, _, _ in self.lines)

    @property
    def problems(self) -> list[str]:
        return [f"{check}: {detail}" for passed, check, detail in self.lines if not passed]

    def text(self) -> str:
        rows = [f"{'ok      ' if passed else 'MISMATCH'}  {check:<10}  {detail}" for passed, check, detail in self.lines]
        verdict = "verified" if self.ok else f"{len(self.problems)} mismatch(es)"
        return "\n".join([f"{self.run_dir.name}: {verdict}", *("  " + row for row in rows)])


def _landscapes(session: run.Session, report: Report) -> None:
    path = session.run_dir / "landscapes.npz"
    if not path.exists():
        report.add(False, "landscapes", "landscapes.npz is missing")
        return
    stored = np.load(path)
    expected = session.landscapes()
    # Equal up to rounding in the last digits: linear-algebra libraries differ there, and a run
    # may be verified on another machine than the one it was played on (`envs.axis_factor`).
    wrong = [name for name in expected if name not in stored.files or stored[name].shape != expected[name].shape
             or not np.allclose(stored[name], expected[name], rtol=0.0, atol=LANDSCAPE_TOLERANCE)]
    extra = sorted(set(stored.files) - set(expected))
    if wrong or extra:
        report.add(False, "landscapes", f"differ from the regenerated ones for: {', '.join(wrong + extra)}")
    else:
        report.add(True, "landscapes", f"{len(expected)} classes equal the regenerated landscapes")


def _prefixes(session: run.Session, report: Report) -> None:
    files = sorted((session.run_dir / "prefixes").glob("*.txt"))
    wrong = [path.name for path in files if hashlib.sha256(path.read_bytes()).hexdigest() != path.stem]
    if wrong:
        report.add(False, "prefixes", f"content does not match the name: {', '.join(wrong)}")
    else:
        report.add(True, "prefixes", f"{len(files)} stored prefixes match their hashes")


def _replay(session: run.Session, report: Report) -> list[dict] | None:
    """Replay every unit from its log; the rows of the run, or None if a unit failed."""
    rows: list[dict] = []
    failed = 0
    for unit in session.units:
        try:
            rows += session.play(unit)
        except (run.ResumeMismatch, ValueError, KeyError, OSError) as error:
            failed += 1
            report.add(False, "calls", f"{session.label(unit)}: {error}" if session.label(unit) not in str(error)
                       else str(error))
    replayed = logged = 0
    if session.arm_run is not None:
        known = set()
        for unit in session.arm_run.opened:
            known.add(unit.log_path.name)
            logged += len(unit.logged)
            replayed += len(unit.replayed)
            extra = sorted(set(unit.logged) - unit.replayed)
            if extra and failed == 0:
                kind, round_index, click, attempt = extra[0]
                report.add(False, "calls", f"{unit.name}: {len(extra)} logged call(s) the replay does not ask "
                           f"for, first: {kind}, round {round_index}, click {click}, attempt {attempt}")
                failed += 1
        stray = sorted(path.name for path in (session.run_dir / "calls").glob("*.jsonl") if path.name not in known)
        if stray and failed == 0:
            report.add(False, "calls", f"call logs of no unit of the run: {', '.join(stray)}")
            failed += 1
    if failed:
        return None
    report.add(True, "calls", f"{len(session.units)} units replayed; {replayed} logged calls rendered and "
               f"parsed again" if session.arm_run is not None else f"{len(session.units)} units played again")
    return rows


def _units(session: run.Session, report: Report) -> None:
    """A paid run folder must hold the units its arm declares (see the module text)."""
    if session.arm_run is None:
        return
    arm, config = session.arm_run.arm, session.config
    kind = run.kind_of(arm)
    try:
        declared = json.loads(json.dumps(kind.units(arm, session.run_dir.parent)))
    except (OSError, ValueError, KeyError) as error:
        report.add(False, "units", f"the arm's units cannot be rebuilt: {error}")
        return
    pilot = config.get("pilot") or {}
    if config["kind"] == "pilot":
        declared = declared[:1]
    elif pilot.get("counts_as_data"):
        declared = [unit for unit in declared if kind.label(unit) != pilot.get("unit")]
    if config["units"] == declared:
        report.add(True, "units", f"the {len(declared)} units the arm declares")
    else:
        report.add(False, "units", f"{len(config['units'])} units in config.json, the arm declares {len(declared)}"
                   + ("" if len(config["units"]) != len(declared) else " others"))


def _served(session: run.Session, report: Report) -> None:
    """Hold every logged call against its own logged response (see the module text)."""
    if session.arm_run is None:
        return
    model, entry = session.arm_run.model, session.arm_run.entry
    problems: list[str] = []
    calls = 0
    for log in sorted((session.run_dir / "calls").glob("*.jsonl")):
        last_time = ""
        for line in run.read_calls(log):
            calls += 1
            where = f"{log.stem}, {line['kind']}, round {line['round']}, click {line['click']}, attempt {line['attempt']}"
            if line["time"] < last_time:
                problems.append(f"{where}: its time is before that of the call before it")
            last_time = line["time"]
            if line.get("lost"):
                continue
            reply = run.logged_reply(line["response"])
            stated = {"provider": reply.provider, "model": reply.model, "finish_reason": reply.finish_reason,
                      "tokens": {"prompt": reply.prompt_tokens, "cached": reply.cached_tokens,
                                 "output": reply.output_tokens, "reasoning": reply.reasoning_tokens}}
            differing = [name for name, value in stated.items() if line[name] != value]
            cost = 0.0 if model.subscription else reply.cost if reply.cost_known else line.get("reserved")
            if line["cost"] != cost:
                differing.append("cost")
            if differing:
                problems.append(f"{where}: {', '.join(differing)} differ from what the logged response states")
                continue
            if line["void"] is not False:
                continue
            try:
                llm.check_reply(model, reply, run.provider_name(model, entry))
            except llm.FatalAPIError as error:
                problems.append(f"{where}: logged as data, but {error}")
                continue
            if model.subscription:
                continue  # not billed: no price, no reservation
            listed = llm.list_price(entry, reply.prompt_tokens, reply.output_tokens)
            stops = (not reply.cost_known or line["cost"] > llm.COST_TOLERANCE * listed + 1e-6
                     or (line.get("reserved") is not None and line["cost"] > line["reserved"] + 1e-9))
            if stops and line["guard"] is None:
                problems.append(f"{where}: its cost should have stopped the run, and no guard is logged")
    if problems:
        report.add(False, "served", f"{len(problems)} call(s); first: {problems[0]}")
    else:
        report.add(True, "served", f"{calls} logged calls agree with their responses and passed the guards")
    booked = sum(line["cost"] for line in run.read_ledger(session.run_dir.parent) if line["run_id"] == session.run_dir.name)
    logged = sum(line["cost"] for line in run.run_calls(session.run_dir) if not line.get("lost"))
    if abs(booked - logged) > 1e-9:
        report.add(False, "ledger", f"${booked:.6f} booked for this run in the ledger, ${logged:.6f} in its logs")
    else:
        report.add(True, "ledger", f"${booked:.6f} booked, as in the logs")


def _tables(session: run.Session, rows: list[dict], report: Report) -> dict:
    tables = session.tables(rows)
    for name, frame in tables.items():
        path = session.run_dir / name
        if not path.exists():
            report.add(False, "tables", f"{name} is missing (the run is not finished)")
            continue
        stored = path.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
        rebuilt = frame.to_csv(index=False, lineterminator="\n").splitlines()
        if stored == rebuilt:
            report.add(True, "tables", f"{name}: {len(frame)} rows equal the rebuilt table")
            continue
        first = next((i for i, (a, b) in enumerate(zip(stored, rebuilt)) if a != b), min(len(stored), len(rebuilt)))
        report.add(False, "tables", f"{name} differs from the rebuilt table, first at line {first + 1} "
                   f"({len(stored)} stored lines, {len(rebuilt)} rebuilt)")
    return tables


def _summary(session: run.Session, tables: dict, report: Report) -> None:
    path = session.run_dir / "summary.json"
    if not path.exists():
        report.add(False, "summary", "summary.json is missing (the run is not finished)")
        return
    stored = json.loads(path.read_text(encoding="utf-8"))
    recomputed = json.loads(json.dumps(run.summarise(session.run_dir, tables)))
    for key in run.CRASH_COUNTERS:
        if key not in stored and recomputed.get(key) == 0:
            del recomputed[key]  # a summary from before the counters, and nothing to count
    differing = sorted(key for key in set(stored) | set(recomputed) if stored.get(key) != recomputed.get(key))
    if differing:
        key = differing[0]
        report.add(False, "summary", f"{', '.join(differing)} differ from the logs; {key}: stored "
                   f"{stored.get(key)!r}, recomputed {recomputed.get(key)!r}")
    else:
        report.add(True, "summary", f"{recomputed['calls']} calls, ${recomputed['cost']:.6f}; all counts equal")


def verify(run_dir: Path, units: bool = True) -> Report:
    """Verify one run folder (see the module text). Never calls the API, never writes.
    `units=False` leaves out the check that the folder holds all units of its arm, for a
    folder that was started on purpose with some of them."""
    report = Report(run_dir)
    try:
        session = run.Session(run_dir)
    except (OSError, ValueError, KeyError, TypeError, run.ResumeMismatch) as error:
        report.add(False, "config", f"cannot open the run: {error}")
        return report
    config = session.config
    who = config["arm"]["name"] if config["arm"] else config["agent"]
    report.add(True, "config", f"{config['kind']} run of {who}, {len(session.units)} units")
    if config.get("data_hash") not in (None, run.data_hash()):
        report.add(False, "config", "the human data in data/wu2018/ is not the data the run was started with")
    _landscapes(session, report)
    _prefixes(session, report)
    if units:
        _units(session, report)
    rows = _replay(session, report)
    try:
        _served(session, report)
    except (run.ResumeMismatch, ValueError, KeyError, TypeError) as error:
        if report.ok:
            report.add(False, "served", f"the logs cannot be read: {error}")
    if rows is not None:
        tables = _tables(session, rows, report)
        _summary(session, tables, report)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    folders = list(sys.argv[1:] if argv is None else argv)
    if not folders:
        sys.exit(__doc__)
    reports = [verify(Path(folder)) for folder in folders]
    print("\n".join(report.text() for report in reports))
    if not all(report.ok for report in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
