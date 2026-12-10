"""The gate before a paid arm: estimate its cost, play one unit, check, project.

    python -m pipeline.pilot --arm <name>

Steps
    1. Dry run, free: the number of calls of the arm, a token estimate of its prompts and the
       endpoint's catalogue prices give an estimated cost per call and for the arm.
    2. The arm's first unit (in a play arm: the first seed of the first cell) is played
       through the normal runner, with a small budget of its own: by default the smaller of
       $0.50 and a tenth of the arm's budget.
    3. Checks on that unit's call log:
         served      every call by the pinned provider and the requested model
         reasoning   no reasoning tokens when switched off; some when switched on
         states      the calls were distinct states of the task, not one request repeated
                     (for kinds that ask a fixed set of questions: exactly that set)
         cache       when caching is expected, at least 90% of the calls after the first read
                     the fixed part from the cache
         cost        the mean cost of a call is at most 1.5 times the dry-run estimate
         valid       at least 90% of the replies could be read (a decision: a valid tile; a
                     probe: an estimate for every listed tile)
         form        at least 90% of the replies were exactly in the requested form, where
                     the reply instruction asks for the answer alone
         rounds      play arms: no round was ended early by three unreadable replies in a row
         budget      the projected cost of the arm (what the pilot unit cost, with every
                     call it needed, times the units that remain, plus what the arm has
                     spent) is within the arm's budget
       A pilot whose replies cannot be read has verified nothing about the data the arm
       would collect, however well the calls were served.
    4. If all checks pass, `pilot_ok.json` is written into the pilot's run folder with the
       hashes of the arm's settings and of its units (cells and participants, or states),
       the estimate, the projection and the checks. `pipeline.run --arm` starts only if such
       a file exists for the arm's current settings and units: a pilot is a sample of the
       arm as it was declared, and an arm whose cells or seeds changed needs a new one.
       If a check fails, the same record is written as `pilot_failed.json`.
    5. The file alone opens nothing. Before a main run relies on a pilot, and again every
       time a main run folder is played or resumed (`run.require_pilot`), `confirm_pilot`
       verifies the pilot's run folder against the seeds and its logs (`pipeline.verify`)
       and applies the checks of step 3 to the logs again. A pilot folder holds exactly one
       unit of the arm; a run folder holds only units of its arm.

An interrupted pilot is finished with `python -m pipeline.run --resume runs/<pilot folder>`,
which plays what is missing and then applies the same checks.

Whether the pilot unit counts as data is declared by the arm (`pilot_counts`) before the
pilot is run and recorded with the pilot. A main run refuses to start if the plan says
otherwise by then; a new pilot may be run under the new declaration. The pilot's spending
counts towards the arm's budget either way.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import llm, run
from .plan import EXPERIMENT, Arm, Model, Plan, PlanError, load_plan

PILOT_BUDGET = 0.50  # dollars
PILOT_SHARE = 0.10  # of the arm's budget
CACHE_SHARE = 0.90  # of the calls after the first must hit the cache
VALID_SHARE = 0.90  # of the replies must be readable
FORM_SHARE = 0.90  # of the replies must be exactly in the requested form (answer-only)
TOKENS_PER_WORD = 1.5  # of thinking aloud
REASONING_SHARE = 0.5  # share of the output limit a reasoning configuration is assumed to use


def expected_output_tokens(arm: Arm, model: Model) -> int:
    """Assumed output tokens of one call, for the dry run."""
    tokens = run.kind_of(arm).answer_tokens(arm)
    if arm.reply == "think-aloud":
        tokens += int(TOKENS_PER_WORD * arm.think_words)
    if model.reasons:
        tokens += int(REASONING_SHARE * model.max_tokens)
    return min(tokens, model.max_tokens)


def calls_of(arm: Arm, units: Sequence) -> int:
    """Number of calls of the given units if no reply has to be asked for again."""
    kind = run.kind_of(arm)
    return sum(kind.n_calls(arm, unit) for unit in units)


def estimate_arm(arm: Arm, model: Model, entry: dict, runs_dir: Path = run.RUNS) -> dict:
    """The dry-run estimate: no call is made.

    The prompts of the pilot unit are rendered (in a play arm with a random agent in the
    model's seat); their mean length gives the token estimate (`llm.estimate_tokens`). The
    price of a call assumes the fixed part is read from the cache when the configuration
    caches it.
    """
    kind = run.kind_of(arm)
    units = kind.units(arm, runs_dir)
    prefix, states = kind.dry_prompts(arm, units[0], runs_dir)
    prefix_tokens = llm.estimate_tokens(prefix)
    mean_state = sum(llm.estimate_tokens(state) for state in states) / len(states)
    output_tokens = expected_output_tokens(arm, model)
    per_call = llm.expected_price(entry, model, prefix_tokens, mean_state, output_tokens)
    calls = calls_of(arm, units)
    return {
        "calls": calls,
        "calls_per_unit": len(states),
        "prefix_tokens": prefix_tokens,
        "state_tokens": round(mean_state, 1),
        "output_tokens": output_tokens,
        "cost_per_call": per_call,
        "cost_per_unit": per_call * len(states),
        "cost": per_call * calls,
    }


def _check(ok: bool, detail: str) -> dict:
    return {"ok": bool(ok), "detail": detail}


def check_pilot(run_dir: Path, arm: Arm, model: Model, estimate: dict, runs_dir: Path) -> dict:
    """The pilot record: checks on the call log of the pilot run, and the projection."""
    config = run.read_config(run_dir)
    kind = run.kind_of(arm)
    unit = config["units"][0]
    label = kind.label(unit)
    calls = run.read_calls(run_dir / "calls" / f"{label}.jsonl")
    n = len(calls)
    data = [line for line in calls if line["void"] is False]
    # A request whose outcome never reached the log (the process ended while it was in
    # flight) says nothing about how calls are served; it is counted, not judged.
    lost = sum(bool(line.get("lost")) for line in calls)
    void = n - len(data) - lost
    reasoning = sum(line["tokens"]["reasoning"] > 0 for line in calls)
    states = {line["request"]["messages"][0]["content"][-1]["text"] for line in calls if line["request"]}
    if arm.kind == "probe":
        valid = sum(not line["parse"]["missing"] for line in data)
    else:
        valid = sum(line["parse"]["tile"] is not None for line in data)
    exact = sum(bool(line["parse"]["strict"]) for line in data)
    ended = len({(line["round"], line["click"]) for line in data
                 if line["attempt"] == run.MAX_ATTEMPTS and line["parse"].get("tile") is None})
    if arm.kind in run.PLAY_KINDS:
        questions = len({(line["round"], line["click"]) for line in calls})
        states_ok = len(states) == questions > 1
        states_detail = f"{len(states)} distinct states in {questions} decisions"
    else:
        expected = set(kind.dry_prompts(arm, unit, runs_dir)[1])
        states_ok = states == expected
        states_detail = f"{len(states)} distinct questions asked, {len(expected)} expected"
    later = calls[1:]
    hits = sum(line["tokens"]["cached"] > 0 for line in later)
    unit_cost = sum(line["cost"] for line in calls)
    mean_cost = unit_cost / n
    remaining = [u for u in kind.units(arm, runs_dir) if not (arm.pilot_counts and kind.label(u) == label)]
    remaining_calls = n * len(remaining)  # as many calls per unit as the pilot unit needed, retries included
    spent = run.spending(runs_dir, arm.name)
    projected = spent + unit_cost * len(remaining)

    checks = {
        "served": _check(void == 0, f"{n - void - lost} of {n - lost} calls by {model.provider} as {model.slug}"
                                    + (f"; {lost} request(s) without an outcome on record" if lost else "")),
        # On a subscription backend an effort allows reasoning and the model decides; there the
        # count is reported and only reasoning that was switched off must be absent.
        "reasoning": _check(
            (reasoning > 0 or model.subscription) if model.reasons else reasoning == 0,
            f"{reasoning} of {n} calls with reasoning tokens; reasoning is {model.reasoning}"),
        "states": _check(states_ok, states_detail),
        "cost": _check(
            mean_cost <= llm.COST_TOLERANCE * estimate["cost_per_call"],
            f"${mean_cost:.6f} per call; estimated ${estimate['cost_per_call']:.6f}"),
        "valid": _check(bool(data) and valid >= VALID_SHARE * len(data),
                        f"{valid} of {len(data)} replies could be read"),
        "budget": _check(projected <= arm.budget,
                         f"projected ${projected:.2f} of ${arm.budget:.2f}"),
    }
    if arm.kind == "probe" or arm.reply == "answer-only":
        checks["form"] = _check(bool(data) and exact >= FORM_SHARE * len(data),
                                f"{exact} of {len(data)} replies were exactly in the requested form")
    if arm.kind in run.PLAY_KINDS:
        checks["rounds"] = _check(ended == 0, f"{ended} rounds ended early")
    if model.cache != "none":
        checks["cache"] = _check(
            bool(later) and hits >= CACHE_SHARE * len(later),
            f"{hits} of {len(later)} calls after the first read the fixed part from the cache")
    return {
        "ok": all(check["ok"] for check in checks.values()),
        "arm": arm.name,
        "run_id": run_dir.name,
        "unit": label,
        "counts_as_data": arm.pilot_counts,
        "settings_hash": config["settings_hash"],
        "units_hash": run.units_hash(arm, runs_dir),
        "plan_hash": config["plan_hash"],
        "time": run.utc_now(),
        "estimate": estimate,
        "projection": {"calls": n, "cost": round(unit_cost, 6), "cost_per_call": mean_cost,
                       "remaining_calls": remaining_calls, "arm_spent": round(spent, 6),
                       "arm_projected": round(projected, 4), "arm_budget": arm.budget},
        "checks": checks,
    }


def confirm_pilot(run_dir: Path, record: dict, arm: Arm, model: Model, runs_dir: Path) -> None:
    """Raise `FatalAPIError` unless the pilot record `record` is backed by its run folder.

    The folder must be the finished pilot run of this arm under the arm's current settings
    that the record names, it must pass `pipeline.verify` (its logs are the ones the seeds
    and the code produce, and its tables follow from them), and the pilot checks applied to
    its logs now must all pass.
    """
    from . import verify

    def refuse(why: str) -> None:
        raise llm.FatalAPIError(f"the pilot record in {run_dir.name} does not open the gate of arm "
                                f"{arm.name}: {why}")

    try:
        config = run.read_config(run_dir)
    except (OSError, ValueError):
        refuse("its folder has no readable config.json")
    if config.get("kind") != "pilot" or (config.get("arm") or {}).get("name") != arm.name:
        refuse("its folder is not a pilot run of the arm")
    if config.get("settings_hash") != run.settings_hash(arm, model):
        refuse("its folder was run with other settings")
    kind = run.kind_of(arm)
    units = config.get("units") or []
    if len(units) != 1 or kind.label(units[0]) not in [kind.label(unit) for unit in kind.units(arm, runs_dir)]:
        refuse("its folder does not hold exactly one unit of the arm")
    if record.get("units_hash") != run.units_hash(arm, runs_dir):
        refuse("the arm's units (cells, participants or states) changed since the pilot")
    if not record.get("ok") or record.get("run_id") != run_dir.name or "counts_as_data" not in record:
        refuse("the record does not describe a passed pilot in this folder")
    report = verify.verify(run_dir)
    if not report.ok:
        refuse("its folder does not verify; " + report.problems[0])
    again = check_pilot(run_dir, arm, model, estimate_arm(arm, model, config["catalogue"], runs_dir), runs_dir)
    failed = [name for name, check in again["checks"].items() if not check["ok"]]
    if failed or again["unit"] != record.get("unit"):
        refuse("the pilot checks do not pass on its logs now" + (f" ({', '.join(failed)})" if failed else ""))


def pilot_budget(arm: Arm) -> float:
    """The default budget of a pilot: the smaller of $0.50 and a tenth of the arm's budget."""
    return min(PILOT_BUDGET, PILOT_SHARE * arm.budget)


def complete_pilot(run_dir: Path, *, plan: Plan, client: llm.Client, runs_dir: Path | None = None) -> dict:
    """Play what is missing of a pilot run, check it and write the pilot record.

    Used for a new pilot and for resuming an interrupted one. Returns the record.
    """
    runs_dir = run_dir.parent if runs_dir is None else runs_dir
    config = run.read_config(run_dir)
    arm = plan.arm(config["arm"]["name"])
    model = plan.models[arm.model]
    run.play_run(run_dir, plan=plan, client=client, runs_dir=runs_dir, workers=1)
    estimate = estimate_arm(arm, model, config["catalogue"], runs_dir)
    record = check_pilot(run_dir, arm, model, estimate, runs_dir)
    for name in ("pilot_ok.json", "pilot_failed.json"):
        (run_dir / name).unlink(missing_ok=True)
    name = "pilot_ok.json" if record["ok"] else "pilot_failed.json"
    run.write_atomic(run_dir / name, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    return record


def run_pilot(arm_name: str, *, plan: Plan, client: llm.Client, entry: dict, runs_dir: Path = run.RUNS,
              plan_dir: Path = EXPERIMENT, budget: float | None = None) -> tuple[Path, dict]:
    """Play the pilot unit of an arm, check it and write the pilot record.

    Returns the pilot's run folder and the record. Raises `FatalAPIError` before any call if
    the estimated cost of the unit exceeds the pilot's budget, or if the arm already has a
    passed pilot with its current settings.
    """
    arm = plan.arm(arm_name)
    model = plan.models[arm.model]
    # Before anything is created: a refused process leaves no folder behind. A subscription arm
    # costs nothing and takes no lock of the runs folder: pilots of several such arms may run at
    # the same time. Every arm takes its own lock, so one arm has one pilot in play at a time.
    with run.paid_runs(runs_dir, exclusive=not model.subscription), run.arm_played(runs_dir, arm.name):
        return _run_pilot(arm, model, plan, client, entry, runs_dir, plan_dir, budget)


def _run_pilot(arm: Arm, model: Model, plan: Plan, client: llm.Client, entry: dict, runs_dir: Path,
               plan_dir: Path, budget: float | None) -> tuple[Path, dict]:
    """`run_pilot` with the locks of the runs folder and of the arm held."""
    if run.find_pilot(runs_dir, arm, model) is not None:
        raise llm.FatalAPIError(f"arm {arm.name} already has a passed pilot with its current settings")
    estimate = estimate_arm(arm, model, entry, runs_dir)
    budget = pilot_budget(arm) if budget is None else budget
    if estimate["cost_per_unit"] > budget:
        raise llm.FatalAPIError(
            f"one unit of arm {arm.name} is estimated at ${estimate['cost_per_unit']:.2f}, "
            f"above the pilot budget of ${budget:.2f}")
    spent = run.spending(runs_dir, arm.name)
    units = run.kind_of(arm).units(arm, runs_dir)[:1]
    run_dir = run.start_arm_run(arm, model, entry, runs_dir=runs_dir, plan_dir=plan_dir, tag="pilot",
                                kind="pilot", units=units, budget_cap=spent + budget)
    return run_dir, complete_pilot(run_dir, plan=plan, client=client, runs_dir=runs_dir)


def report(record: dict) -> None:
    """Print the checks and the projection of a pilot record; exit if it did not pass."""
    for name, check in record["checks"].items():
        print(f"{'pass' if check['ok'] else 'FAIL'}  {name}: {check['detail']}")
    print(json.dumps(record["projection"], indent=2))
    if not record["ok"]:
        sys.exit("the pilot did not pass; the arm cannot be run with these settings")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, help="an arm of experiment/plan.toml")
    parser.add_argument("--budget", type=float, help="dollars the pilot may spend (default: see above)")
    parser.add_argument("--dry-run", action="store_true", help="print the estimate and make no call")
    parser.add_argument("--subscription-only", action="store_true",
                        help="refuse an arm whose configuration is not on a subscription backend")
    parser.add_argument("--plan", default=str(EXPERIMENT),
                        help="the folder of models.toml and plan.toml (default: experiment/)")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(Path(args.plan))
        arm = plan.arm(args.arm)
        model = plan.models[arm.model]
        if args.subscription_only:
            run.require_subscription(model)
        run.require_committed_code()
        entry = run.checked_entry(model)
        estimate = estimate_arm(arm, model, entry)
        print(f"dry run of arm {arm.name} ({model.name}):")
        print(json.dumps(estimate, indent=2))
        if args.dry_run:
            return
        run_dir, record = run_pilot(args.arm, plan=plan, client=llm.client_for(model), entry=entry,
                                    plan_dir=Path(args.plan), budget=args.budget)
    except PlanError as error:
        sys.exit(str(error))
    except (llm.FatalAPIError, llm.GaveUp, run.ResumeMismatch, run.Locked) as error:
        sys.exit(f"PILOT STOPPED: {error}\nEvery call made is logged in the pilot's run folder; finish "
                 f"the pilot with: python -m pipeline.run --resume runs/<pilot folder>")
    print(f"run folder: runs/{run_dir.name}")
    report(record)


if __name__ == "__main__":
    main()
