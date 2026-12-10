"""Summaries of the scored forecasts behind Tables 3 and 4.

Every board has equal weight: a board's value averages its tiles (each tile averaged over the
asks), and a model's value averages its boards. The 95% intervals resample the 41 people
with all their boards (10,000 draws, seed 512). Writes into `results/beliefs/`:

    summary.csv   per tile group (all, revealed, adjacent, farther), deadline (both, 1, 21)
                  and model (and the four pooled, "All four"): mean and interval of every
                  score, among them `llm_truth_gap`, `llm_truth_abs_gap`, `llm_mse`,
                  `llm_coverage`, `llm_width` and the same for the GP benchmark (`bayes_`)
    counts.csv    per model, deadline and tile group: boards, listed tiles, point forecasts
                  and valid intervals
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import RESULTS, write_csv

BELIEFS = RESULTS / "beliefs"
BOARD = ["model", "participant", "state"]
METRICS = ["signed_gap", "absolute_gap", "bayes_mass", "absolute_mass_gap", "llm_mse", "bayes_mse",
           "llm_coverage", "bayes_coverage", "llm_width", "bayes_width", "excess_mse", "coverage_gap",
           "llm_truth_gap", "bayes_truth_gap", "llm_truth_abs_gap", "bayes_truth_abs_gap"]
GROUPS = ["All tiles", "Revealed", "Adjacent", "Farther"]


def people_draws(people) -> np.ndarray:
    """Multinomial resampling weights of the people: 10,000 draws, seed 512."""
    return np.random.default_rng(512).multinomial(len(people), np.full(len(people), 1 / len(people)), 10000)


def board_means(data):
    tiles = data.groupby([*BOARD, "clicks_left", "tile"])[METRICS].mean().reset_index()
    return tiles.groupby([*BOARD, "clicks_left"])[METRICS].mean().reset_index()


def summarize(boards, metrics, people, draws):
    """Per model (and the four pooled): mean over boards and a 95% interval resampling people."""
    with_pooled = pd.concat([boards, boards.groupby(["state", "participant"])[metrics].mean()
                             .reset_index().assign(model="All four")])
    rows = []
    for model, frame in with_pooled.groupby("model"):
        sums = frame.groupby("participant")[metrics].sum().reindex(people, fill_value=0)
        counts = frame.groupby("participant")[metrics].count().reindex(people, fill_value=0)
        samples = (draws @ sums.to_numpy()) / (draws @ counts.to_numpy())
        bounds = np.quantile(samples, [.025, .975], axis=0)
        for i, metric in enumerate(metrics):
            rows.append(dict(model=model, metric=metric, boards=int(counts[metric].sum()),
                             mean=frame[metric].mean(), low=bounds[0, i], high=bounds[1, i]))
    return pd.DataFrame(rows)


def summarize_scores(data, people, draws):
    tables = []
    for group in GROUPS:
        g = data if group == "All tiles" else data[data.group.eq(group)]
        board = board_means(g)
        for deadline in ("both", "1", "21"):
            b = board if deadline == "both" else board[board.clicks_left.eq(int(deadline))]
            s = summarize(b.groupby(BOARD)[METRICS].mean().reset_index(), METRICS, people, draws)
            tables.append(s.assign(group=group, deadline=deadline))
    return pd.concat(tables, ignore_index=True)


def main(beliefs=BELIEFS) -> None:
    data = pd.read_csv(beliefs / "scored_forecasts.csv.gz")
    data["excess_mse"] = data.llm_mse - data.bayes_mse
    data["coverage_gap"] = data.llm_coverage - data.bayes_coverage
    data["llm_truth_gap"] = data.estimate - data.truth_mean
    data["bayes_truth_gap"] = (data.bayes_mean - data.truth_mean).where(data.estimate.notna())
    data["llm_truth_abs_gap"] = data.llm_truth_gap.abs()
    data["bayes_truth_abs_gap"] = data.bayes_truth_gap.abs()
    people = sorted(data.participant.unique())
    summary = summarize_scores(data, people, people_draws(people))
    write_csv(summary, beliefs / "summary.csv", float_format="%.8g")
    counts = data.groupby(["model", "clicks_left", "group"]).agg(
        boards=("state", "nunique"), tile_replies=("tile", "size"), point_estimates=("estimate", "count"),
        valid_ranges=("range_valid", "sum"))
    counts.to_csv(beliefs / "counts.csv", lineterminator="\n")
