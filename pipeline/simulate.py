"""Reference agents on structured and shuffled landscapes (the oracle row and the error bars
of the reference agents in robustness_bars.pdf).

    python -m pipeline.simulate gaps --task wu2018-new --participants 10 --plays 5 --out results/reference_gaps

Participants `0..n-1` of every landscape class of the task play their plan in both structure
conditions (the same landscape values, start tiles and payoff noise, with and without spatial
structure). The agents are the free reference agents of `pipeline.agents`: `random`, the
GP-UCB `oracle` and the `human-model`. An agent with random choices plays every plan
`--plays` times (play 0 is the play the runner logs; further plays draw from the agent's
streams with the play number added) and a participant's outcome is taken over all its plays;
the oracle, which is deterministic, plays once.

The measure is the paper's points per click: per round the mean recorded payoff of the
clicks divided by the grid maximum (start tile not counted), per participant the mean over
rounds. Writes into `--out`:

    pairs.csv   per agent, class and participant: structured, shuffled, gap (= structured
                minus shuffled), rounds and plays
    gaps.csv    per agent and class, and pooled over classes (`env_class` = all): both means,
                the mean gap, its 95% bootstrap interval over participants, a sign-flip
                p-value and the leave-one-out range (`analysis.structure_gaps`)
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import agents, analysis, task

AGENTS = ("random", "oracle", "human-model")
DETERMINISTIC = ("oracle",)
MEASURE = "reward"


def play_agent(name: str, plan: task.ParticipantPlan, goal: str, play: int = 0) -> list[task.Round]:
    """All rounds of a plan played by a reference agent, with the plan's own payoff noise."""
    agent = agents.make_agent(name)
    if play:
        agent.name = f"{agent.name}:play-{play}"
    agent.begin(plan, goal)
    rounds = []
    for r in plan.rounds:
        state = task.Round(plan.spec, r)
        while not state.done:
            state.choose(agent.choose(state))
        rounds.append(state)
    return rounds


def _gap_job(job: tuple[str, str, str, int, str, int]) -> list[dict[str, object]]:
    """One participant of one agent in both structure conditions, every play: one row per
    condition, play and round with the round's summed payoff and number of clicks."""
    name, task_name, env_class, k, goal, n_plays = job
    spec = task.TASKS[task_name]
    rows = []
    for structure in task.STRUCTURES:
        plan = task.make_participant(spec, env_class, k, structure)
        for play in range(n_plays):
            for state in play_agent(name, plan, goal, play):
                z = np.asarray([o.z for o in state.history], dtype=float)
                rows.append({"agent": name, "task": task_name, "rounds": "generated", "prompt": analysis.NONE,
                             "reply": analysis.NONE, "env_class": env_class, "goal": goal,
                             "structure": structure, "participant": k,
                             "round": len(plan.rounds) * play + state.plan.index,
                             "n_clicks": len(z) - 1, "reward_sum": float(z[1:].sum())})
    return rows


def reward_pairs(rounds: pd.DataFrame, reward_max: float) -> pd.DataFrame:
    """Per agent, class, goal and participant: the mean over rounds of each round's points per
    click on structured and on shuffled landscapes, and their difference."""
    keys = [*analysis.PAIR, "participant"]
    per_round = rounds.assign(**{MEASURE: rounds["reward_sum"] / rounds["n_clicks"] / float(reward_max)})
    means = per_round.groupby([*keys, "structure"], sort=True).agg(
        value=(MEASURE, "mean"), n_rounds=(MEASURE, "size")).reset_index()
    sides = {s: means[means["structure"] == s].set_index(keys) for s in task.STRUCTURES}
    both = sides["structured"].index.intersection(sides["shuffled"].index).sort_values()
    rows = []
    for key in both:
        a, b = (sides[s].loc[key] for s in task.STRUCTURES)
        if int(a["n_rounds"]) != int(b["n_rounds"]):
            raise ValueError(f"participant {key[-1]}: {int(a['n_rounds'])} and {int(b['n_rounds'])} rounds")
        rows.append({**dict(zip(keys, key)), "measure": MEASURE, "structured": float(a["value"]),
                     "shuffled": float(b["value"]), "gap": float(a["value"] - b["value"]),
                     "n_rounds": int(a["n_rounds"])})
    return pd.DataFrame(rows, columns=[*keys, "measure", "structured", "shuffled", "gap", "n_rounds"])


def gaps_from_pairs(pairs: pd.DataFrame, seed: int = 0, order: Sequence[str] = AGENTS) -> pd.DataFrame:
    """Summarise the pairs per class and pooled over classes, agents in `order`."""
    spec = task.TASKS[str(pairs["task"].iloc[0])]
    classes = {name: i for i, name in enumerate(spec.classes)}
    n = int(pairs["participant"].max()) + 1
    pooled = pairs.assign(participant=pairs["participant"] + n * pairs["env_class"].map(classes),
                          env_class="all")
    gaps = pd.concat([analysis.structure_gaps(pairs, seed=seed), analysis.structure_gaps(pooled, seed=seed)],
                     ignore_index=True)
    positions = {agent: i for i, agent in enumerate(order)}
    gaps = gaps.sort_values("agent", key=lambda names: names.map(positions), kind="stable").reset_index(drop=True)
    return gaps.assign(n_plays=gaps["agent"].map(pairs.groupby("agent")["n_plays"].first()))


def reference_pairs(task_name: str, n: int = 10, goal: str = "accumulation", n_plays: int = 5,
                    workers: int = 1, names: Sequence[str] = AGENTS) -> pd.DataFrame:
    """The table of `reward_pairs` for every agent of `names`, with the number of plays."""
    spec = task.TASKS[task_name]
    plays = {name: 1 if name in DETERMINISTIC else int(n_plays) for name in names}
    jobs = [(name, task_name, env_class, k, goal, plays[name])
            for name in names for env_class in spec.classes for k in range(n)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_gap_job, jobs, chunksize=1))
    else:
        results = [_gap_job(job) for job in jobs]
    rounds = pd.DataFrame([row for rows in results for row in rows])
    pairs = reward_pairs(rounds, spec.reward_max)
    return pairs.assign(n_plays=pairs["agent"].map(plays))


def write_table(table: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Write a table (Unix line ends, floats with 10 significant digits) and return it as it
    reads back, so that tables derived from it can be rebuilt from the file."""
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")
    return pd.read_csv(path, float_precision="round_trip")


def gaps_main(argv: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(prog="python -m pipeline.simulate gaps",
                                     description="Structured minus shuffled reward of the reference agents.")
    parser.add_argument("--task", default="wu2018-new", choices=sorted(task.TASKS))
    parser.add_argument("--participants", type=int, default=10, help="participants per class")
    parser.add_argument("--plays", type=int, default=5, help="plays per participant for agents with random choices")
    parser.add_argument("--goal", default="accumulation")
    parser.add_argument("--seed", type=int, default=0, help="seed of the bootstrap and permutation test")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", required=True, help="results folder")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = write_table(reference_pairs(args.task, args.participants, args.goal, args.plays, args.workers),
                        out / "pairs.csv")
    gaps = gaps_from_pairs(pairs, args.seed)
    write_table(gaps, out / "gaps.csv")
    shown = gaps[["agent", "env_class", "n", "n_plays", "structured", "shuffled", "gap", "low", "high"]]
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "gaps":
        sys.exit("usage: python -m pipeline.simulate gaps [--task ...] [--participants ...] [--out ...]")
    gaps_main(argv[1:])


if __name__ == "__main__":
    main()
