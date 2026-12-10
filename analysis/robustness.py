"""robustness_bars.pdf (fig:robustness in the paper): shuffled grids and the drawn board.

Panel A, shuffled grids: the same new grids with their rewards permuted over the tiles, so
that neighbours carry no information (`results/comparisons/shuffled.csv`; the GP-UCB oracle,
`pipeline.agents.OracleAgent`, from `results/reference_gaps/gaps.csv`). Panel B, drawn board:
the people's rounds with the board drawn in the prompt besides the list of coordinates
(`drawn_board.csv`). Reward accumulation, 20 participants (160 rounds) per bar. Each bar has
the 95% t interval over participants of its own condition: the LLMs from their rounds
(`results/comparisons/rounds`), the reference agents from `results/reference_gaps/pairs.csv`.
The label above a pair is the paired difference. The dashed line is the matched people's
points per click, as printed in Table 1.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

from . import palette as style
from .common import MAIN_RESULTS, RESULTS, SHORT

COMPARISONS = RESULTS / "comparisons"
REFERENCE_GAPS = RESULTS / "reference_gaps"
MODELS = {"haiku": "Haiku 5.5", "luna": "GPT-6 Luna", "sonnet": "Sonnet 5.5", "terra": "GPT-6.1 Terra"}
ROUNDS = {"structured": "new-{}.csv", "shuffled": "shuffled-{}.csv", "coordinates": "paper-{}.csv",
          "board": "board-{}.csv"}
PAIRS = {"human model": "human-model", "oracle": "oracle", "random": "random"}
TICKS = {**{m: SHORT[m] for m in MODELS}, "human model": "Human\nmodel", "oracle": "GP-UCB,\noracle",
         "random": "Random"}


def humans(comparisons=COMPARISONS) -> float:
    """Points per click of the 20 matched people, rounded as in Table 1."""
    t = pd.read_csv(comparisons / "matched_vs_people.csv")
    values = t.loc[t.measure.eq("reward"), "second"].unique()
    assert len(values) == 1
    return round(float(values[0]), 3)


def shuffled_rows(comparisons=COMPARISONS, gaps=REFERENCE_GAPS):
    """player, structured, shuffled, difference (shuffled minus structured) with interval."""
    t = pd.read_csv(comparisons / "shuffled.csv").set_index(["player", "measure"])
    rows = []
    for key, label in [*MODELS.items(), ("human model", "Human model"), ("random", "Random")]:
        r = t.loc[(key, "reward")]
        rows.append(dict(key=key, label=label, structured=r.second, shuffled=r["first"], diff=r.difference,
                         low=r.low, high=r.high))
    g = pd.read_csv(gaps / "gaps.csv")
    o = g[(g.agent == "oracle") & (g.env_class == "all") & (g.measure == "reward")].iloc[0]
    rows.insert(5, dict(key="oracle", label="GP-UCB, oracle", structured=o.structured, shuffled=o.shuffled,
                        diff=-o.gap, low=-o.high, high=-o.low))
    return pd.DataFrame(rows)


def board_rows(comparisons=COMPARISONS):
    t = pd.read_csv(comparisons / "drawn_board.csv").set_index(["model", "comparison", "measure"])
    rows = []
    for key, label in MODELS.items():
        r = t.loc[(key, "board minus coordinates", "reward")]
        rows.append(dict(key=key, label=label, coordinates=r.second, board=r["first"], diff=r.difference,
                         low=r.low, high=r.high))
    return pd.DataFrame(rows)


def interval(values):
    """Mean and half-width of the 95% t interval over participants."""
    v = pd.Series(values).astype(float)
    return v.mean(), stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5


def levels(d, conditions, comparisons=COMPARISONS, gaps=REFERENCE_GAPS):
    """Adds <condition>_half: the half-width of each bar's own interval, one value per participant.

    A model or oracle mean that differs from the comparison table's by more than 0.002 stops
    the step. For the human model and random, pairs.csv holds other plays of the same grids
    than the table (means within 0.01), so only the width is taken there."""
    pairs = pd.read_csv(gaps / "pairs.csv")
    pairs = pairs[pairs.measure == "reward"]
    d = d.copy()
    for c in conditions:
        halves = []
        for r in d.itertuples():
            if r.key in MODELS:
                t = pd.read_csv(comparisons / "rounds" / ROUNDS[c].format(r.key))
                values = t[t.goal == "accumulation"].groupby(["env_class", "participant"]).reward.mean()
            else:
                values = pairs[pairs.agent == PAIRS[r.key]][c]
            mean, half = interval(values)
            assert abs(mean - getattr(r, c)) < (.002 if r.key in MODELS or r.key == "oracle" else .01), (r.key, c, mean)
            halves.append(half)
        d[f"{c}_half"] = halves
    return d


def bars_panel(ax, d, base, other, labels, title):
    """Two bars per player with 95% intervals: the base condition filled, the other hatched."""
    w = .36
    for x, r in enumerate(d.itertuples()):
        colour = style.LLM_COLOURS.get(r.key, style.REFERENCE)
        a, b = getattr(r, base), getattr(r, other)
        ha, hb = getattr(r, f"{base}_half"), getattr(r, f"{other}_half")
        xa, xb = x - w / 2 - .01, x + w / 2 + .01
        ax.bar(xa, a, w, color=colour, zorder=2)
        ax.bar(xb, b, w, facecolor=style.WHITE, edgecolor=colour, hatch=style.HATCH_OTHER, lw=1, zorder=2)
        ax.errorbar([xa, xb], [a, b], yerr=[ha, hb], fmt="none", ecolor=style.INK, elinewidth=.9, capsize=2,
                    capthick=.9, zorder=4)
        ax.text(x, max(a + ha, b + hb) + .015, f"{r.diff:+.3f}", ha="center", va="bottom", color=style.INK,
                fontsize=7, zorder=5, bbox=dict(facecolor=style.WHITE, edgecolor="none", pad=.8))
    ax.set_xticks(range(len(d)), [TICKS[k] for k in d.key], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .2, .4, .6, .8])
    ax.grid(axis="y", color=style.ROBUSTNESS_GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=8.5, color=style.INK, pad=16)
    ax.legend(handles=[Patch(color=style.INK, label=labels[0]),
                       Patch(facecolor=style.WHITE, edgecolor=style.INK, hatch=style.HATCH_OTHER, label=labels[1])],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=7.5,
              borderaxespad=0, handlelength=1.2, columnspacing=1.2)


def main(comparisons=COMPARISONS, gaps=REFERENCE_GAPS) -> None:
    style.use(style.ROBUSTNESS_RC)
    people = humans(comparisons)
    shuffled = levels(shuffled_rows(comparisons, gaps), ("structured", "shuffled"), comparisons, gaps)
    board = levels(board_rows(comparisons), ("coordinates", "board"), comparisons, gaps)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.7), sharey=True,
                               gridspec_kw={"width_ratios": [7, 4], "wspace": .08})
    bars_panel(a, shuffled, "structured", "shuffled", ("Structured", "Shuffled"), "A. Shuffled grids")
    bars_panel(b, board, "coordinates", "board", ("List only", "With board"), "B. Drawn board")
    b.axhline(people, color=style.INK, lw=.9, ls=style.HUMAN_LINE, zorder=3)
    b.set_xlim(-.6, 4.5)
    b.text(4.45, people + .012, "Humans", ha="right", va="bottom", color=style.INK, fontsize=7)
    b.tick_params(axis="y", length=0)
    a.set_ylabel("Points per click")
    fig.subplots_adjust(left=.09, right=.99, top=.80, bottom=.14)
    MAIN_RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(MAIN_RESULTS / "robustness_bars.pdf", metadata=style.PDF_METADATA)
    plt.close(fig)
