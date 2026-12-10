"""Table 2 (choice-rewards.tex): how the deadline changes the next choice and its reward.

Reads the choice arms `clicksleft-<model>` (the same 150 boards as the forecast arms, four
choices with one and four with 21 clicks left) and scores every chosen tile on the
underlying landscape. Each board has equal weight; the intervals resample the 41 people
(`belief_summary.people_draws`). Writes into `results/beliefs/`:

    choice_rewards.csv     per model and choice measure (new tile, underlying reward, expected
                           displayed reward, gap to the record tile): the level at each
                           deadline and the change from one to 21 clicks left with its interval
    chosen_forecasts.csv   per model: the model's own forecasts of the tiles it chose at each
                           deadline, and the reward of its last choice against the tile it
                           forecast highest (`terminal_gain`)

and `paper/generated/main-results/choice-rewards.tex`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import human, probes

from .belief_summary import BELIEFS, BOARD, people_draws, summarize
from .beliefs import truth_distribution
from .common import LABELS, MAIN_RESULTS, MODELS, RUNS, write_csv, write_text


def load_choices(runs, forecasts):
    """Every recorded choice with its underlying reward and the model's forecasts of the chosen
    tile. Checks that the choice arms used the forecast arms' boards and the people's rounds."""
    trials = human.load_wu2018()
    histories = trials[trials.click.lt(20)].groupby(["participant", "round"])
    maps = human.load_environments()
    beliefs = forecasts.groupby([*BOARD, "round", "clicks_left", "tile"], as_index=False).agg(
        estimate=("estimate", "mean"), width=("llm_width", "mean"), truth_mean=("truth_mean", "first"))
    choices = []
    for model in MODELS:
        arm = f"clicksleft-{model}"
        units = probes.arm_units(arm, runs, "replays.csv")
        probe_units = probes.arm_units(f"clicksleft-beliefs-{model}", runs, "probes.csv")
        shared = probes.check_same_records(probe_units, units)
        records = probes.arm_table(arm, runs, "replays.csv", ["state", "condition", "ask"])
        assert sorted(records.state.unique()) == shared and len(shared) == 150
        assert records.valid.all() and records.goal.eq("accumulation").all()
        assert records.groupby(["state", "clicks_left"]).size().eq(4).all() and len(records) == 1200
        assert records.condition.map({"short": 1, "long": 21}).eq(records.clicks_left).all()
        model_beliefs = beliefs[beliefs.model.eq(model)]
        units_by_state = {u["state"]: u for u in units}
        for state, g in records.groupby("state"):
            unit = units_by_state[state]
            person, rnd = unit["participant"], unit["round"]
            history = histories.get_group((person, rnd)).sort_values("click")
            ref = history.iloc[0]
            np.testing.assert_array_equal(unit["tiles"], history.tile.iloc[1:])
            np.testing.assert_array_equal(unit["observed"], history.z)
            assert g.last_tile.eq(history.tile.iloc[-1]).all()
            assert g.is_new.eq(~g.tile.isin(history.tile)).all()
            assert g.env_class.eq(ref.env_class).all()
            tile_map = maps[ref.env_class][ref.env_id].ravel() * 100
            assert g.tile.between(0, len(tile_map) - 1).all()
            # The record tile is ranked by the noisy points the player saw and scored on the
            # underlying 0-100 scale like the chosen tile; distinct tied tiles have equal weight.
            leaders = history.loc[history.shown.eq(history.shown.max()), "tile"].unique()
            record_value = tile_map[leaders].mean()
            displayed = {}
            for tile in g.tile.unique():
                pmf = truth_distribution(tile_map[tile], ref.scale)
                displayed[tile] = pmf @ np.arange(len(pmf))
            choices.append(g.assign(model=model, participant=person, round=rnd,
                                    latent=tile_map[g.tile], vs_record=tile_map[g.tile] - record_value,
                                    displayed=g.tile.map(displayed)))
        assert len(model_beliefs[["state", "participant", "round"]].drop_duplicates()) == 150
    keys = [*BOARD, "round", "clicks_left", "tile"]
    all_choices = pd.concat(choices, ignore_index=True).merge(beliefs, on=keys, how="left", validate="m:1")
    covered = all_choices.dropna(subset=["truth_mean"])
    np.testing.assert_allclose(covered.displayed, covered.truth_mean, atol=1e-6)
    return all_choices, beliefs


def compare_deadlines(choices, people, draws):
    metrics = ["is_new", "latent", "displayed", "vs_record"]
    boards = choices.groupby([*BOARD, "clicks_left"])[metrics].mean()
    short, long = boards.xs(1, level="clicks_left"), boards.xs(21, level="clicks_left")
    result = summarize((long - short).reset_index(), metrics, people, draws)
    levels = pd.concat([short.groupby("model").mean().stack().rename("one_left"),
                        long.groupby("model").mean().stack().rename("twenty_one_left")], axis=1)
    levels.index.names = ["model", "metric"]
    return result[result.model.isin(MODELS)].merge(levels, on=["model", "metric"])


def observed_beliefs(choices, beliefs, people, draws):
    covered = choices.dropna(subset=["estimate", "width"])
    panel = covered.groupby([*BOARD, "clicks_left"])[["estimate", "width"]].mean().unstack()
    both = panel.dropna()
    # The last choice against a greedy choice on the same forecast menu.
    short = beliefs[beliefs.clicks_left.eq(1)].dropna(subset=["estimate"])
    highest = short.groupby(BOARD).estimate.transform("max")
    best = short[short.estimate.eq(highest)].groupby(BOARD).truth_mean.mean()
    terminal = covered[covered.clicks_left.eq(1)].groupby(BOARD).truth_mean.mean()
    paired = pd.concat([terminal.rename("chosen"), best.rename("greedy")], axis=1).dropna()
    differences = both.xs(21, axis=1, level="clicks_left") - both.xs(1, axis=1, level="clicks_left")
    differences = differences.rename(columns={"estimate": "chosen_mean_change", "width": "chosen_width_change"})
    differences = differences.reindex(differences.index.union(paired.index))
    differences["terminal_gain"] = paired.greedy - paired.chosen
    intervals = summarize(differences.reset_index(), list(differences), people, draws)
    rows = []
    for model in MODELS:
        common = both.loc[model]
        term = paired.loc[model]
        counts = covered[covered.model.eq(model)].groupby("clicks_left").size()
        rows.append(dict(model=model, covered_short=counts[1], covered_long=counts[21],
                         paired_boards=len(common), terminal_boards=len(term),
                         mean_short=common["estimate", 1].mean(), mean_long=common["estimate", 21].mean(),
                         width_short=common["width", 1].mean(), width_long=common["width", 21].mean(),
                         terminal_chosen=term.chosen.mean(), terminal_greedy=term.greedy.mean(),
                         terminal_gain=(term.greedy - term.chosen).mean()))
    observed = pd.DataFrame(rows)
    for metric in ("chosen_mean_change", "chosen_width_change", "terminal_gain"):
        bounds = intervals[intervals.metric.eq(metric)].set_index("model")
        for bound in ("low", "high"):
            observed[f"{metric}_{bound}"] = observed.model.map(bounds[bound])
    return observed


def choice_table(summary) -> str:
    lines = [r"\begin{tabular}{@{}l rr c rr c rr@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{New tile (\%)} & \multicolumn{3}{c}{Expected reward} & "
             r"\multicolumn{2}{c}{Gap to record tile} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
             r"Model & 1 left & 21 left & Change & 1 left & 21 left & Change & 1 left & 21 left \\", r"\midrule"]
    for model in MODELS:
        by_metric = summary[summary.model.eq(model)].set_index("metric")
        new = 100 * by_metric.loc["is_new", ["one_left", "twenty_one_left", "mean", "low", "high"]]
        reward, gap = by_metric.loc["latent"], by_metric.loc["vs_record"]
        estimates = [*new[["one_left", "twenty_one_left", "mean"]],
                     *reward[["one_left", "twenty_one_left", "mean"]]]
        cells = [LABELS[model], *(f"${v:z.1f}$" for v in estimates),
                 *(f"${v:z.2f}$" for v in gap[["one_left", "twenty_one_left"]])]
        lines.append(" & ".join(cells) + r" \\")
        intervals = [rf"{{\scriptsize $[{r.low:.1f}, {r.high:.1f}]$}}" for r in (new, reward)]
        lines.append(" & ".join(["", "", "", intervals[0], "", "", intervals[1], "", ""]) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def main(runs=RUNS, beliefs=BELIEFS) -> None:
    forecasts = pd.read_csv(beliefs / "scored_forecasts.csv.gz")
    choices, menu = load_choices(runs, forecasts)
    people = sorted(choices.participant.unique())
    assert len(people) == 41
    draws = people_draws(people)
    summary = compare_deadlines(choices, people, draws)
    observed = observed_beliefs(choices, menu, people, draws)
    write_csv(summary, beliefs / "choice_rewards.csv", float_format="%.8g")
    write_csv(observed, beliefs / "chosen_forecasts.csv", float_format="%.8g")
    write_text(MAIN_RESULTS / "choice-rewards.tex", choice_table(summary))
