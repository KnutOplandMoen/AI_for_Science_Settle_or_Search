"""The numbers the paper's text quotes that no table or figure shows.

Writes `paper/generated/behaviour_numbers.tex` with the two macros the paper uses:

    \\BOnePairs      people whose rounds the LLMs replayed, per goal (20)
    \\BFivePeopleN   accumulation people of Wu et al. with both 20- and 40-click rounds (41)

and `results/prose_numbers.csv` (name, value, low, high, n, source), one row per number of
the text that is not printed in a table, each taken from the intermediate it is computed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import human
from pipeline.analysis import _t_interval

from .common import GENERATED, MODELS, RESULTS, write_csv, write_text

COMPARISONS = RESULTS / "comparisons"
BELIEFS = RESULTS / "beliefs"


def people_clicks_left() -> dict:
    """People's 20th click: the share opening a new tile when it is the last click of a
    20-click round, among the accumulation people with both 20- and 40-click rounds."""
    h = human.load_wu2018()
    h = h[h["goal"] == "accumulation"].sort_values(["participant", "round", "click"])
    rows = []
    for (p, _), f in h.groupby(["participant", "round"]):
        tiles = f["tile"].astype(int).to_numpy()
        if len(tiles) < 21:
            continue
        rows.append({"participant": p, "horizon": int(f["horizon"].iloc[0]),
                     "new": float(int(tiles[20]) not in set(tiles[:20].tolist()))})
    d = pd.DataFrame(rows).groupby(["participant", "horizon"])["new"].mean().unstack()
    diff = (d[40] - d[20]).dropna()
    return {"short": float(d[20].mean()), "people": int(len(diff))}


def behaviour_numbers(people: dict) -> None:
    t = pd.read_csv(COMPARISONS / "matched_vs_people.csv")
    pairs = int(t.loc[t.model.eq("sonnet") & t.measure.eq("reward"), "participants"].item())
    write_text(GENERATED / "behaviour_numbers.tex",
               "% Written by `python -m analysis.reproduce` (analysis/numbers.py). Do not edit.\n"
               f"\\newcommand{{\\BFivePeopleN}}{{{people['people']}}}\n"
               f"\\newcommand{{\\BOnePairs}}{{{pairs}}}\n")


def prose_numbers(people: dict) -> pd.DataFrame:
    rows = []

    def add(name, value, source, low=np.nan, high=np.nan, n=np.nan):
        rows.append(dict(name=name, value=float(value), low=float(low), high=float(high), n=n, source=source))

    add("people_last_click_new_share", people["short"], "data/wu2018", n=people["people"])

    t = pd.read_csv(COMPARISONS / "matched_vs_people.csv")
    r = t[t.model.eq("sonnet") & t.measure.eq("reward")].iloc[0]
    add("matched_rounds_per_goal", r.rounds, "comparisons/matched_vs_people.csv", n=r.participants)

    hits = pd.read_csv(RESULTS / "free_play" / "first_global.csv")
    hits = hits[hits.goal.eq("maximization") & hits.player.isin(["terra", "people"])]
    pair = hits.assign(hit=hits.first_global_click.notna()).pivot(index=["participant", "round"], columns="player",
                                                                   values="hit")
    assert len(pair) == 160
    gap = (pair.terra.astype(float) - pair.people.astype(float)).groupby("participant").mean()
    _, low, high = _t_interval(100 * gap.to_numpy())
    add("global_hit_terra_minus_people_pp", 100 * (pair.terra.mean() - pair.people.mean()),
        "free_play/first_global.csv", low, high, len(gap))

    gaps = pd.read_csv(RESULTS / "baselines" / "gaps.csv")
    sweep = pd.read_csv(RESULTS / "baselines" / "sweep.csv")
    learned = {g: sweep.loc[sweep.goal.eq(g) & sweep.family.eq("gp-ucb-learned")]
               .sort_values(score, ascending=False).player.iloc[0]
               for g, score in [("accumulation", "reward"), ("maximization", "best")]}
    for goal, players in [("accumulation", ("sonnet", "terra")), ("maximization", ("terra",))]:
        for p in players:
            x = gaps[gaps.goal.eq(goal) & gaps.player.eq(p) & gaps.versus.eq(learned[goal])].iloc[0]
            add(f"{goal}_{p}_minus_{learned[goal]}_{x.measure}", x.gap, "baselines/gaps.csv", x.low, x.high, x.n)
    for goal, measure in [("accumulation", "reward"), ("maximization", "hit")]:
        x = sweep[sweep.goal.eq(goal) & sweep.player.eq("gp-ucb-learned:2")].iloc[0]
        add(f"{goal}_gp-ucb-learned:2_{measure}", x[measure], "baselines/sweep.csv")

    new = pd.read_csv(COMPARISONS / "new_grids.csv")
    new = new[new.comparison.eq("model: new minus paper") & new.measure.eq("reward")]
    x = new.loc[new.difference.abs().idxmax()]
    add(f"new_minus_published_grids_max_abs_reward_{x.model}", x.difference, "comparisons/new_grids.csv",
        x.low, x.high)

    shuffled = pd.read_csv(COMPARISONS / "shuffled.csv")
    for x in shuffled[shuffled.measure.eq("reward")].itertuples():
        add(f"shuffled_reward_{x.player}", x.first, "comparisons/shuffled.csv", n=x.participants)
        add(f"shuffled_minus_structured_reward_{x.player}", x.difference, "comparisons/shuffled.csv",
            x.low, x.high, x.participants)
    ref = pd.read_csv(RESULTS / "reference_gaps" / "gaps.csv")
    x = ref[ref.agent.eq("oracle") & ref.env_class.eq("all") & ref.measure.eq("reward")].iloc[0]
    add("oracle_structured_minus_shuffled_reward", x.gap, "reference_gaps/gaps.csv", x.low, x.high, x.n)

    board = pd.read_csv(COMPARISONS / "drawn_board.csv")
    board = board[board.comparison.eq("board minus coordinates") & board.measure.eq("reward")]
    x = board.loc[board.difference.abs().idxmax()]
    add(f"board_minus_coordinates_max_abs_reward_{x.model}", x.difference, "comparisons/drawn_board.csv",
        x.low, x.high, x.participants)

    history = pd.read_csv(COMPARISONS / "history.csv")
    for x in history[history.measure.eq("reward") & history.grids.eq("2 to 8")].itertuples():
        add(f"history_minus_plain_reward_{x.model}", x.difference, "comparisons/history.csv", x.low, x.high,
            x.participants)
    unrelated = pd.read_csv(COMPARISONS / "unrelated_record.csv")
    for x in unrelated[unrelated.measure.eq("reward") & unrelated.grids.eq("2 to 8")].itertuples():
        name = x.comparison.replace(" ", "_")
        add(f"{name}_reward_{x.model}", x.difference, "comparisons/unrelated_record.csv", x.low, x.high,
            x.participants)
    perf = pd.read_csv(RESULTS / "history" / "performance.csv")
    for x in perf[perf.surface.eq("all") & perf.condition.eq("history")].itertuples():
        add(f"history_rounds_{x.player}", x.rounds, "history/performance.csv", n=x.participants)
    by_click = pd.read_csv(RESULTS / "history" / "by_click.csv")
    first = by_click[by_click.click.eq(1)]
    for x in first.itertuples():
        add(f"history_by_click_rounds_{x.condition}_{x.player}_{x.horizon}", x.rounds, "history/by_click.csv")

    forecasts = pd.read_csv(BELIEFS / "scored_forecasts.csv.gz", usecols=["state", "participant"])
    add("forecast_boards", forecasts.state.nunique(), "beliefs/scored_forecasts.csv.gz",
        n=forecasts.participant.nunique())
    counts = pd.read_csv(BELIEFS / "counts.csv")
    add("usable_tile_forecasts", counts.point_estimates.sum(), "beliefs/counts.csv")
    choices = pd.read_csv(BELIEFS / "choice_rewards.csv").set_index(["model", "metric"])
    for m in MODELS:
        add(f"last_click_new_share_{m}", choices.loc[(m, "is_new"), "one_left"], "beliefs/choice_rewards.csv", n=600)
        add(f"last_click_gap_to_record_{m}", choices.loc[(m, "vs_record"), "one_left"], "beliefs/choice_rewards.csv")
    chosen = pd.read_csv(BELIEFS / "chosen_forecasts.csv")
    for x in chosen.itertuples():
        add(f"terminal_gain_highest_forecast_{x.model}", x.terminal_gain, "beliefs/chosen_forecasts.csv",
            x.terminal_gain_low, x.terminal_gain_high, x.terminal_boards)
    return pd.DataFrame(rows)


def main() -> None:
    people = people_clicks_left()
    behaviour_numbers(people)
    table = prose_numbers(people)
    table["n"] = table["n"].astype("Int64")
    write_csv(table, RESULTS / "prose_numbers.csv", float_format="%.6g")
