"""Play with a record of the model's own earlier rounds in the prompt: the tables behind
history-performance-panels.pdf and history-coverage.pdf (fig:history-performance, fig:history-coverage).

Pairs every round of the `memory-<model>` arms with the same round of the plain `paper-<model>`
arm and the person who played it, and leaves out the first grid (no record yet). Every
per-round number is checked against the per-round tables of `pipeline.comparisons`, and the
paired differences against its `history.csv`. Writes into `results/history/`:

    performance.csv   per condition (baseline = one round per session, history = all earlier
                      rounds in the prompt) and player: rounds, reward, best tile, re-clicks,
                      global and local-only peak hits, and the reward gap to the people with
                      its paired 95% interval (all grids, and smooth and rough separately)
    by_click.csv      per condition, player, horizon and click: coverage, steps, global hits,
                      mean reward and best tile so far
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import human
from pipeline.analysis import paired

from .common import KEY, MODELS, PLAYERS, RESULTS, RUNS, map_choices, matched_trials, measure_round, peak_masks, write_csv
from .exhibits import recorded_outcomes

OUT = RESULTS / "history"
COMPARISONS = RESULTS / "comparisons"
ROUND = ["goal", "player", "participant", "round"]


def matched_conditions(runs=RUNS) -> pd.DataFrame:
    """The plain and the history arm on the same rounds, with the people, in one table."""
    history = matched_trials(runs, memory=True)
    baseline = matched_trials(runs)
    keys = ["player", *KEY]
    baseline = baseline.merge(history[keys], on=keys, validate="one_to_one")
    design = ["env_class", "env_id", "goal", "horizon"]
    for group in (baseline, history):
        assert group.goal.eq("accumulation").all()
    left, right = [group.set_index(keys).sort_index() for group in (baseline, history)]
    pd.testing.assert_frame_equal(left[design], right[design])
    pd.testing.assert_frame_equal(left.xs(0, level="click")[["tile", "shown"]],
                                  right.xs(0, level="click")[["tile", "shown"]])
    return pd.concat([baseline.assign(condition="baseline"), history.assign(condition="history")], ignore_index=True)


def measures(trials: pd.DataFrame, maps: dict, comparisons=COMPARISONS):
    """Per-round outcomes of both conditions, and the click-by-click curves of grids 2 to 8."""
    masks = {(kind, i): peak_masks(field, diagonal=True) for kind, pool in maps.items()
             for i, field in enumerate(pool)}
    curves, round_tables, steps = [], [], []
    for condition, sample in trials.groupby("condition"):
        rewards, scores = recorded_outcomes(sample, maps, curves_from_round=1)
        curves.append(rewards.assign(condition=condition))
        summaries = []
        for key, group in sample.groupby(ROUND):
            group = group.sort_values("click")
            first = group.iloc[0]
            peaks, top = masks[first.env_class, first.env_id]
            hit, _ = map_choices(group, peaks, top)
            chosen = group.tile.to_numpy(int)
            summaries.append((*key, first.env_id, group.tile.duplicated().iloc[1:].mean(),
                              hit, peaks.ravel()[chosen[1:]].any()))
            if first["round"] == 0:
                continue
            group_steps = measure_round(group)
            steps.append(group_steps.assign(condition=condition,
                                            global_by_click=False if hit is None else group_steps.click.ge(hit)))
        extra = pd.DataFrame(summaries, columns=[*ROUND, "env_id", "repeat", "first_global", "any_peak"])
        scores = scores.merge(extra, on=ROUND, validate="one_to_one")
        np.testing.assert_equal(scores.first_hit.to_numpy(), scores.pop("first_global").to_numpy())
        scores["global_hit"] = scores.first_hit.notna()
        scores["local_only"] = scores.any_peak & ~scores.global_hit
        # The per-round tables of pipeline.comparisons check the inputs independently.
        for player in PLAYERS:
            filename = "people" if player == "people" else ("memory-" if condition == "history" else "paper-") + player
            reference = pd.read_csv(comparisons / "rounds" / f"{filename}.csv")
            score = scores[scores.player == player]
            cols = ["participant", "round", "env_class", "horizon", "env_id"]
            compared = score.merge(reference, on=cols, validate="one_to_one", suffixes=("", "_release"))
            assert len(compared) == len(score)
            for metric in ("reward", "best", "repeat"):
                np.testing.assert_allclose(compared[metric], compared[metric + "_release"], atol=6e-7, rtol=0)
        round_tables.append(scores.assign(condition=condition))
    rounds = pd.concat(round_tables, ignore_index=True)
    steps = pd.concat(steps, ignore_index=True)
    by = ["condition", "player", "horizon", "click"]
    by_click = steps.groupby(by).agg(coverage=("coverage", "mean"), euclidean=("euclidean", "mean"),
                                     manhattan=("manhattan", "mean"), global_by_click=("global_by_click", "mean"),
                                     rounds=("round", "size")).reset_index()
    by_click = by_click.merge(pd.concat(curves).drop(columns="goal"), on=[*by, "rounds"],
                              validate="one_to_one", how="left")
    assert by_click[["mean_reward", "best"]].notna().all().all()
    return rounds, by_click


def performance(rounds: pd.DataFrame) -> pd.DataFrame:
    records = []
    for surface in ("all", "smooth", "rough"):
        selection = rounds if surface == "all" else rounds[rounds.env_class.eq(surface)]
        for condition, group in selection.groupby("condition"):
            human_rounds = group[group.player == "people"]
            for player in PLAYERS:
                g = group[group.player == player]
                diff = paired(g, human_rounds, measures=["reward"]).iloc[0]
                records.append((surface, condition, player, g.participant.nunique(), len(g),
                                g.reward.mean(), g.best.mean(), g["repeat"].mean(), g.global_hit.sum(),
                                g.local_only.sum(), diff.difference, diff.low, diff.high))
    return pd.DataFrame(records, columns=["surface", "condition", "player", "participants", "rounds", "reward",
                        "best", "repeat", "global_hits", "local_only", "human_gap", "low", "high"])


def verify_contrasts(rounds: pd.DataFrame, comparisons=COMPARISONS) -> None:
    """The paired differences of these rounds equal those of `pipeline.comparisons`."""
    expected = pd.read_csv(comparisons / "history.csv")
    for player in MODELS:
        group = rounds[rounds.player == player]
        for grids, ids in [("2 to 8", range(1, 8)), ("1 (noise floor)", [0])]:
            diff = paired(group[group.condition == "history"], group[group.condition == "baseline"],
                          rounds=ids, measures=["reward", "repeat", "best"])
            target = expected[(expected.model == player) & (expected.grids == grids)].set_index("measure")
            cols = ["first", "second", "difference", "low", "high", "participants", "rounds"]
            a = diff.set_index("measure")
            np.testing.assert_allclose(a[cols], target.loc[a.index, cols], atol=6e-7, rtol=0)


def main(runs=RUNS, out=OUT, comparisons=COMPARISONS) -> None:
    trials = matched_conditions(runs)
    rounds, by_click = measures(trials, human.load_environments(), comparisons)
    verify_contrasts(rounds, comparisons)
    write_csv(performance(rounds[rounds["round"] > 0]), out / "performance.csv", float_format="%.8f")
    write_csv(by_click, out / "by_click.csv", float_format="%.8f")
