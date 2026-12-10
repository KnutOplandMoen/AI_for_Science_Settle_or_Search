"""Matched free play under both goals: the click-by-click and peak tables behind global_by_click.pdf,
coverage.pdf, peak-outcomes.pdf and next-move.pdf (fig:global, fig:coverage, fig:peaks, fig:destination).

Reads the matched rounds (`common.matched_trials`: the 20 people per goal and the four LLM
arms that replayed their rounds) and the per-round tables of `pipeline.comparisons`. Writes
into `results/free_play/`:

    by_click.csv         per goal, player, horizon and click: mean coverage, Euclidean and
                         Manhattan step, and the share of rounds that have clicked the global
                         maximum by that click (80 rounds, 20 participants per cell)
    first_global.csv     per round, the click of the first active visit to the global maximum
    peaks.csv            per goal and player: rounds reaching the global maximum, rounds
                         reaching only other strict local peaks (8 neighbours), and rounds
                         ending on five clicks of one local peak without the global maximum
    after_discovery.csv  where the next click goes after first uncovering a tile, separately
                         after a local peak and after any other tile, with 95% participant
                         bootstrap intervals (5,000 draws)
    by_grid.csv          per goal, grid class and player: rounds, global hits, peak discoveries
                         and the participant-mean reward, best tile and re-click share
    performance.csv      per goal and player: reward, best tile and re-clicks of the paired
                         comparisons with the people (checked against Table 1 by `baselines`)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import human
from pipeline.analysis import _t_interval

from .common import GOALS, PLAYERS, RESULTS, RUNS, map_choices, matched_trials, measure_round, peak_masks, write_csv

OUT = RESULTS / "free_play"
COMPARISONS = RESULTS / "comparisons"
ROUND = ["goal", "player", "participant", "round"]
CELL = ["goal", "player", "horizon"]
DIRECTIONS = ("Same tile", "Edge neighbor", "Diagonal neighbor", "Farther away")


def peak_rounds(trials: pd.DataFrame, maps: dict) -> pd.DataFrame:
    """Per round: whether it actively clicked the global maximum, only other strict local peaks,
    and whether it ended with five clicks on one local peak without the global maximum. Checks
    the logged noise-free payoffs of the LLMs against the landscapes."""
    rows = []
    for key, frame in trials.groupby(["goal", "player", "participant", "round", "horizon", "env_class", "env_id"]):
        env = key[-2:]
        frame = frame.sort_values("click")
        tiles = frame.tile.to_numpy(int)
        clicks = tiles[1:]
        final_five_same = len(clicks) >= 5 and (clicks[-5:] == clicks[-1]).all()
        if key[1] != "people":
            np.testing.assert_allclose(frame.z_true, 100 * maps[env].ravel()[frame.tile], atol=.000051, rtol=0)
        peaks, top = peak_masks(maps[env], diagonal=True)
        found_global = top.ravel()[clicks].any()
        any_peak = peaks.ravel()[clicks].any()
        ended_local_only = bool(peaks.flat[clicks[-1]]) and not found_global
        rows.append((*key, found_global, any_peak and not found_global, ended_local_only and final_five_same))
    return pd.DataFrame(rows, columns=["goal", "player", "participant", "round", "horizon", "env_class", "env_id",
                                       "global_peak", "local_only", "final_five_on_same_local_without_global"])


def move_summary(discoveries: pd.DataFrame) -> pd.DataFrame:
    """Shares of the next move after a first discovery, by kind of discovery, with 95%
    participant-cluster bootstrap intervals. Participants without events stay eligible."""
    peaks = discoveries[discoveries.local_maximum]
    samples = pd.concat([
        discoveries.assign(discovery_type=np.where(discoveries.local_maximum, "any_peak", "nonpeak")),
        peaks.assign(discovery_type=np.where(peaks.global_maximum, "global_peak", "nonglobal_peak")),
    ])
    rows = []
    for (goal, player, kind), g in samples.groupby(["goal", "player", "discovery_type"]):
        per = pd.crosstab(g.participant, g.next_move).reindex(
            index=discoveries.loc[(discoveries.goal == goal) & (discoveries.player == player),
                                  "participant"].unique(),
            columns=DIRECTIONS, fill_value=0)
        rng = np.random.default_rng(20261207)
        draws = per.to_numpy()[rng.integers(len(per), size=(5000, len(per)))].sum(axis=1)
        totals = draws.sum(axis=1)
        draws = draws[totals > 0] / totals[totals > 0, None]
        counts = per.sum()
        for label in (*DIRECTIONS, "Any neighbor"):
            cols = [1, 2] if label == "Any neighbor" else [DIRECTIONS.index(label)]
            n = counts.iloc[cols].sum()
            lo, hi = np.quantile(draws[:, cols].sum(axis=1), [.025, .975])
            rows.append((goal, player, kind, label, len(g), len(g[["participant", "round"]].drop_duplicates()),
                         g.participant.nunique(), n, n / len(g), lo, hi))
    return pd.DataFrame(rows, columns=["goal", "player", "discovery_type", "next_move", "events", "rounds",
                                       "participants", "count", "probability", "ci_low", "ci_high"])


def performance(comparisons=COMPARISONS) -> pd.DataFrame:
    """Reward, best tile and re-clicks per goal and player from the paired comparisons with the
    people, with the LLM-minus-human gap."""
    a = pd.read_csv(comparisons / "matched_vs_people.csv").rename(columns={"model": "player"})
    b = pd.read_csv(comparisons / "maximization.csv")
    b = b[b.comparison == "model minus people (maximization)"]
    result = []
    for goal, g in zip(GOALS, [a, b], strict=True):
        g = g[g.measure.isin(["reward", "best", "repeat"])]
        for p in PLAYERS:
            for r in g[g.player == ("haiku" if p == "people" else p)].itertuples():
                gap = [np.nan] * 3 if p == "people" else [r.difference, r.low, r.high]
                result.append((goal, p, r.measure, r.second if p == "people" else r.first, *gap))
    return pd.DataFrame(result, columns=["goal", "player", "measure", "mean", "gap", "low", "high"])


def tradeoff_points(comparisons=COMPARISONS) -> pd.DataFrame:
    """Participant means of re-clicks, reward and best tile from the per-round tables."""
    parts = []
    for goal in GOALS:
        prefix = "paper-" if goal == "accumulation" else "maxgoal-"
        person_file = "people" if goal == "accumulation" else "people_maximization"
        for player in PLAYERS:
            filename = person_file if player == "people" else prefix + player
            rounds = pd.read_csv(comparisons / "rounds" / f"{filename}.csv")
            points = rounds.groupby(["goal", "env_class", "participant"])[["repeat", "reward", "best"]].mean()
            parts.append(points.reset_index().assign(player=player))
    return pd.concat(parts, ignore_index=True)


def by_grid(hits: pd.DataFrame, discoveries: pd.DataFrame, participant_scores: pd.DataFrame) -> pd.DataFrame:
    """Per goal, grid class and player, on the same cohort as the peak tables."""
    cell = ["goal", "env_class", "player"]
    person = [*cell, "participant"]
    members = hits[person].drop_duplicates()
    scores = members.merge(participant_scores, on=person, how="left", validate="one_to_one")
    assert scores[["reward", "best", "repeat"]].notna().all().all()
    scores["goal_score"] = np.where(scores.goal.eq("accumulation"), scores.reward, scores.best)
    humans = scores[scores.player.eq("people")].set_index(["goal", "env_class", "participant"]).goal_score
    scores = scores.join(humans.rename("human_score"), on=["goal", "env_class", "participant"])
    scores["paired_gap"] = scores.goal_score - scores.human_score
    summary = scores.groupby(cell)[["reward", "best", "repeat"]].mean()
    gaps = []
    for key, group in scores[scores.player.ne("people")].groupby(cell):
        gaps.append((*key, *_t_interval(group.paired_gap.to_numpy())))
    paired = pd.DataFrame(gaps, columns=[*cell, "gap", "low", "high"]).set_index(cell)
    rounds = hits.groupby(cell).agg(rounds=("round", "size"), participants=("participant", "nunique"),
                                    global_hits=("first_global_click", "count"))
    assert rounds.rounds.eq(80).all() and rounds.participants.eq(10).all()
    discoveries = discoveries.assign(neighbor=discoveries.next_move.isin(["Edge neighbor", "Diagonal neighbor"]))
    for is_peak, label in [(True, "peak"), (False, "nonpeak")]:
        counts = discoveries[discoveries.local_maximum.eq(is_peak)].groupby(cell).neighbor.agg(["size", "sum"])
        rounds = rounds.join(counts.rename(columns={"size": f"{label}_discoveries", "sum": f"{label}_neighbors"}))
    return rounds.join(summary).join(paired).reset_index()


def build(runs=RUNS, comparisons=COMPARISONS) -> dict[str, pd.DataFrame]:
    """Every table of the module text, by name."""
    trials = pd.concat([matched_trials(runs, goal=goal) for goal in GOALS], ignore_index=True)
    landscapes = {(kind, i): board for kind, pool in human.load_environments().items() for i, board in enumerate(pool)}
    maps = {key: peak_masks(board, diagonal=True) for key, board in landscapes.items()}
    steps, hits, discoveries = [], [], []
    for key, group in trials.groupby(ROUND, sort=True):
        row = group.iloc[0]
        hit, events = map_choices(group, *maps[row.env_class, row.env_id])
        hits.append((*key, row.horizon, row.env_class, row.env_id, hit))
        discoveries.extend([(*key, row.horizon, row.env_class, row.env_id, *e) for e in events])
        measured = measure_round(group).assign(goal=row.goal)
        measured["global_by_click"] = False if hit is None else measured.click >= hit
        steps.append(measured)
    steps = pd.concat(steps, ignore_index=True)
    fields = [*ROUND, "horizon", "env_class", "env_id"]
    hits = pd.DataFrame(hits, columns=[*fields, "first_global_click"])
    hits["first_global_click"] = hits.first_global_click.astype("Int64")
    events = pd.DataFrame(discoveries, columns=[*fields, "click", "tile", "next_tile", "shown",
                                                 "local_maximum", "global_maximum",
                                                 "next_move", "euclidean", "manhattan"])
    by_click = steps.groupby([*CELL, "click"]).agg(
        coverage=("coverage", "mean"), euclidean=("euclidean", "mean"), manhattan=("manhattan", "mean"),
        global_by_click=("global_by_click", "mean"), rounds=("participant", "size"),
        participants=("participant", "nunique")).reset_index()
    assert by_click.rounds.eq(80).all() and by_click.participants.eq(20).all()
    rounds = peak_rounds(trials, landscapes)
    check = hits.merge(rounds, on=fields, how="outer", validate="one_to_one", indicator=True)
    assert check._merge.eq("both").all() and check.global_peak.eq(check.first_global_click.notna()).all()
    peaks = (rounds.groupby(["goal", "player"]).agg(
        rounds=("global_peak", "size"), global_hits=("global_peak", "sum"), local_only=("local_only", "sum"),
        settled_local=("final_five_on_same_local_without_global", "sum")).reset_index())
    return dict(by_click=by_click, first_global=hits, peaks=peaks, after_discovery=move_summary(events),
                by_grid=by_grid(hits, events, tradeoff_points(comparisons)), performance=performance(comparisons))


def main(runs=RUNS, out=OUT, comparisons=COMPARISONS) -> None:
    for name, frame in build(runs, comparisons).items():
        write_csv(frame, out / f"{name}.csv", float_format="%.8f")
