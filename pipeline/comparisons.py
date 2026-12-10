"""The paired comparisons of the paper, from the run folders and the human data.

    python -m pipeline.comparisons [--runs runs] [--out results/comparisons]

Reads every finished run of the arms `<condition>-<model>` in the runs folder (with the pilot
folder where its participant counts as data, `run.data_folders`), the human data and the free
reference runs on the new grids (`<stamp>_wu2018-new_<agent>_final`). Nothing is called: the
only simulation is the human model on the maximization people's own rounds. Writes, under
`--out`:

    rounds/<arm>.csv           the per-round measures (`analysis.game_rounds`) of every play arm,
                               of the people (`people.csv`, `people_maximization.csv`), of the
                               human model on the maximization people's rounds and of the
                               human-model reference run on the new grids
    matched_vs_people.csv      paper-<model> minus the person whose rounds it played (paired)
    new_grids.csv              new grids minus the published grids (independent groups), and
                               model minus the human model on the new grids (paired)
    history.csv                own earlier rounds in the prompt (memory-<model>) minus the plain
                               arm, on grids 2 to 8 and on grid 1 (no record yet)
    unrelated_record.csv       a record of single-peak games (unrelated-<model>): memory minus
                               unrelated record, unrelated record minus plain (Haiku and Luna)
    shuffled.csv               shuffled minus structured on the same new grids: the models, the
                               human model and the random agent
    maximization.csv           maxgoal-<model> minus the maximization people (paired), minus the
                               human model on the same rounds, and minus the accumulation arm
                               (independent groups)
    drawn_board.csv            board-<model> minus paper-<model> (paired), and minus the people

Every comparison is a table of `analysis.paired` or `analysis.independent`: per measure the two
means, the difference with its 95% t interval over participants and the verdict.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import analysis, run
from .agents import ModelAgent

MODELS = ("sonnet", "haiku", "luna", "terra")
GOALS = ("accumulation", "maximization")


def data_folders(arm: str, runs: Path) -> list[Path]:
    """Finished run folders of an arm (those with a `summary.json`) and the pilot folder they
    rely on if its participant counts as data."""
    return run.data_folders(arm, runs, "summary.json")


def arm_rounds(arm: str, runs: Path) -> pd.DataFrame | None:
    """`analysis.game_rounds` of all trials of an arm, or None if it has no finished run."""
    folders = data_folders(arm, runs)
    parts = [pd.read_csv(f / "trials.csv").assign(run_id=f.name) for f in folders if (f / "trials.csv").exists()]
    if not any((f / "summary.json").exists() for f in folders) or not parts:
        return None
    return analysis.game_rounds(pd.concat(parts, ignore_index=True))


def reference_trials(runs: Path, task: str, agent: str, structure: str) -> pd.DataFrame | None:
    """The trials of the free reference run of an agent on a task (`..._final` folders)."""
    for folder, config in run.arm_folders(runs):
        if (config["kind"] == "reference" and config["agent"] == agent and config["task"]["name"] == task
                and config["structure"] == structure and folder.name.endswith("_final")
                and (folder / "trials.csv").exists()):
            return pd.read_csv(folder / "trials.csv")
    return None


def human_model_on_people(people: list[int], goal: str) -> pd.DataFrame:
    """The human model on each person's own rounds, with that person's published parameters
    (each round with the fold that left it out) and the same payoff noise the language models
    met on those rounds."""
    from .human import human_plan, published_fits

    fits = published_fits()
    fits = fits[fits["model"] == "GP*-ucb"].set_index(["participant", "round"])
    rows = []
    for k in people:
        plan = human_plan(k)
        params = [{n: float(fits.loc[(k, r), n]) for n in ("lambda", "beta", "tau")} for r in range(len(plan.rounds))]
        rows += run.play_participant(plan, goal, ModelAgent("GP*-ucb", params, name="human-model"))
    return run.trials_frame(rows)


def comparisons(runs: Path, out: Path, models: Sequence[str] = MODELS) -> dict[str, pd.DataFrame]:
    """Every table of the module text; writes them under `out` and returns them by file name."""
    (out / "rounds").mkdir(parents=True, exist_ok=True)

    def keep(name: str, rounds: pd.DataFrame | None) -> pd.DataFrame | None:
        if rounds is not None:
            rounds.to_csv(out / "rounds" / f"{name}.csv", index=False, lineterminator="\n")
        return rounds

    trials = analysis.human_trials()
    people = {g: analysis.game_rounds(trials[trials["goal"] == g]) for g in GOALS}
    keep("people", people["accumulation"])
    keep("people_maximization", people["maximization"])
    max_ids = sorted(int(k) for k in trials[trials["goal"] == "maximization"]["participant"].unique() if 1 <= k <= 40)
    hm_max = keep("human_model_maximization",
                  analysis.game_rounds(human_model_on_people(max_ids, "maximization")))
    hm_new = reference_trials(runs, "wu2018-new", "human-model", "structured")
    hm_new = keep("human_model_new", analysis.game_rounds(hm_new) if hm_new is not None else None)
    random_new = reference_trials(runs, "wu2018-new", "random", "structured")
    shuffled_refs = {}
    for folder, config in run.arm_folders(runs):
        if (config["kind"] == "reference" and config["task"]["name"] == "wu2018-new" and folder.name.endswith("_final")
                and (folder / "trials.csv").exists()):
            frame = pd.read_csv(folder / "trials.csv")
            if (frame["structure"] == "shuffled").all():
                shuffled_refs[config["agent"]] = analysis.game_rounds(frame)

    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in (
        "matched_vs_people", "new_grids", "history", "unrelated_record", "shuffled", "maximization", "drawn_board")}
    for m in models:
        arms = {kind: keep(f"{kind}-{m}", arm_rounds(f"{kind}-{m}", runs))
                for kind in ("paper", "new", "memory", "unrelated", "shuffled", "maxgoal", "board")}
        paper, new, memory, unrelated = (arms[k] for k in ("paper", "new", "memory", "unrelated"))
        if paper is not None:
            tables["matched_vs_people"].append(analysis.paired(paper, people["accumulation"]).assign(model=m))
        if paper is not None and new is not None:
            tables["new_grids"].append(analysis.independent(new, paper).assign(model=m, comparison="model: new minus paper"))
            if hm_new is not None:
                tables["new_grids"].append(analysis.paired(new, hm_new).assign(
                    model=m, comparison="new grids: model minus human model"))
        if paper is not None and memory is not None:
            tables["history"].append(analysis.paired(memory, paper, rounds=range(1, 8)).assign(model=m, grids="2 to 8"))
            tables["history"].append(analysis.paired(memory, paper, rounds=[0]).assign(model=m, grids="1 (noise floor)"))
            if unrelated is not None:
                tables["unrelated_record"] += [
                    analysis.paired(memory, unrelated, rounds=range(1, 8)).assign(
                        model=m, comparison="memory minus unrelated", grids="2 to 8"),
                    analysis.paired(unrelated, paper, rounds=range(1, 8)).assign(
                        model=m, comparison="unrelated minus plain", grids="2 to 8"),
                    analysis.paired(unrelated, paper, rounds=[0]).assign(
                        model=m, comparison="unrelated minus plain", grids="1 (noise floor)")]
        if arms["shuffled"] is not None and new is not None:
            tables["shuffled"].append(analysis.paired(arms["shuffled"], new).assign(player=m))
        maxgoal = arms["maxgoal"]
        if maxgoal is not None:
            tables["maximization"] += [
                analysis.paired(maxgoal, people["maximization"]).assign(
                    player=m, comparison="model minus people (maximization)"),
                analysis.paired(maxgoal, hm_max).assign(player=m, comparison="model minus human model (maximization)")]
            if paper is not None:
                tables["maximization"].append(analysis.independent(maxgoal, paper).assign(
                    player=m, comparison="maximization minus accumulation (independent)"))
        if arms["board"] is not None and paper is not None:
            tables["drawn_board"] += [
                analysis.paired(arms["board"], paper).assign(model=m, comparison="board minus coordinates"),
                analysis.paired(arms["board"], people["accumulation"]).assign(model=m, comparison="board minus people")]
    if hm_new is not None and "human-model" in shuffled_refs:
        tables["shuffled"].append(analysis.paired(shuffled_refs["human-model"], hm_new).assign(player="human model"))
    if "random" in shuffled_refs and random_new is not None:
        tables["shuffled"].append(analysis.paired(shuffled_refs["random"], analysis.game_rounds(random_new))
                                  .assign(player="random"))
    written = {}
    for name, frames in tables.items():
        if frames:
            written[name] = pd.concat(frames, ignore_index=True)
            written[name].to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=run.RUNS, help="the runs folder")
    parser.add_argument("--out", type=Path, default=run.ROOT / "results" / "comparisons")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    args = parser.parse_args(argv)
    for name, table in comparisons(args.runs, args.out, args.models).items():
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
