"""The paper's click-by-click figures, example maps and the forecast and preference tables.

Figures (into `paper/generated/main-results/`; the paper's figure labels in brackets):

    coverage.pdf, global_by_click.pdf   share of the grid clicked and share of rounds that have
                                        clicked the global maximum, by click (fig:coverage,
                                        fig:global)
    mean_reward.pdf, best.pdf           mean reward so far and best tile so far, by click
                                        (fig:reward, fig:best; from the recorded rounds)
    peak-outcomes.pdf, next-move.pdf    highest kind of peak reached, and the next move after a
                                        local peak (fig:peaks, fig:destination)
    boards.pdf                          a rough and a smooth grid with the matched human's path
                                        (fig:boards)
    example-paths.pdf                   two matched 40-click rounds (fig:paths)
    example-tiles-panels.pdf            two forecast boards and their landscapes (fig:tiles)
    history-performance-panels.pdf, history-coverage.pdf   play with the model's own record
                                        (fig:history-performance, fig:history-coverage)

Tables: forecast-accuracy.tex, forecast-by-location.tex (tab:forecast-accuracy,
tab:forecast-location, from `results/beliefs/summary.csv`), narrower-interval.tex and
novelty-distance.tex (tab:narrower, tab:novelty-distance, from `results/beliefs/preferences/`).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

from pipeline import human

from . import palette as style
from .common import (GOALS, MAIN_RESULTS, NAMES, PLAYERS, RESULTS, RUNS, SHORT, matched_trials, peak_masks,
                     write_text)

FREE_PLAY = RESULTS / "free_play"
HISTORY = RESULTS / "history"
BELIEFS = RESULTS / "beliefs"
HORIZONS = (20, 40)
ROUND = ["goal", "player", "participant", "round"]
DIRECTIONS = ("Same tile", "Edge neighbor", "Diagonal neighbor", "Farther away")
GOAL_LABELS = ("Reward collection", "Maximization")
# The two illustrated 40-click rounds (goal, participant, zero-based round).
EXAMPLES = [("accumulation", 28, 2), ("maximization", 8, 4)]
# The two boards of the Approach section (goal, participant, zero-based round): a rough and a
# smooth 20-click reward-collection round of the matched humans, on other grids than the examples.
BOARDS = [("accumulation", 18, 3), ("accumulation", 27, 4)]


def recorded_outcomes(trials, maps, *, curves_from_round=0):
    """Per round: reward per click, best tile, click of the first global hit and the distance
    of the nearest click to the global maximum; and per goal, player, horizon and click the
    mean reward so far and the mean best tile so far."""
    parts, rounds = [], []
    for key, frame in trials.groupby(ROUND):
        frame = frame.sort_values("click")
        first = frame.iloc[0]
        horizon = int(first.horizon)
        np.testing.assert_array_equal(frame.click, np.arange(horizon + 1))
        active = frame.iloc[1:]
        field = maps[first.env_class][first.env_id]
        tiles = active.tile.to_numpy(int)
        true_values = field.ravel()[tiles]
        top = field == field.max()
        hits = top.ravel()[tiles]
        click = active.click.to_numpy()
        mean_reward = np.cumsum(active.z.to_numpy() / 100) / click
        best = np.maximum.accumulate(true_values)
        xy = np.column_stack(np.unravel_index(tiles, field.shape))
        closest = np.abs(xy[:, None] - np.argwhere(top)).max(axis=2).min()
        rounds.append((*key, first.env_class, horizon, mean_reward[-1], best[-1],
                       int(click[hits][0]) if hits.any() else np.nan, closest))
        if first["round"] < curves_from_round:
            continue
        parts.append(pd.DataFrame({"goal": key[0], "player": key[1], "horizon": horizon,
                                   "click": click, "mean_reward": mean_reward, "best": best}))
    rounds = pd.DataFrame(rounds, columns=[*ROUND, "env_class", "horizon", "reward", "best",
                                           "first_hit", "closest"])
    curves = pd.concat(parts).groupby(["goal", "player", "horizon", "click"]).agg(
        mean_reward=("mean_reward", "mean"), best=("best", "mean"), rounds=("best", "size")).reset_index()
    return curves, rounds


def check_free_play(curves, rounds):
    """The rounds agree with the free-play tables (first global hits, rewards and best tiles)."""
    assert curves.rounds.eq(80).all()
    hits = pd.read_csv(FREE_PLAY / "first_global.csv")
    matched = rounds.merge(hits, on=[*ROUND, "env_class", "horizon"], validate="one_to_one")
    assert len(matched) == len(rounds) == len(hits) == 1600
    np.testing.assert_equal(matched.first_hit.to_numpy(), matched.first_global_click.to_numpy())
    by_grid = pd.read_csv(FREE_PLAY / "by_grid.csv")
    fields = ["goal", "env_class", "player"]
    recomputed = rounds.groupby(fields)[["reward", "best"]].mean().sort_index()
    np.testing.assert_allclose(recomputed, by_grid.set_index(fields).sort_index()[["reward", "best"]], atol=6e-7)


def check_examples(trials, maps):
    """What the example-path figure shows: Terra ends on a local peak that is not the global
    maximum and never clicks the global maximum, while the person does; Sonnet ends on the same
    peak under accumulation and finds the global maximum under maximization."""
    for goal, person, rnd in EXAMPLES:
        sample = trials[(trials.goal == goal) & (trials.participant == person) & (trials["round"] == rnd)]
        active = sample[sample.click > 0].sort_values("click")
        paths = {p: g.tile.to_numpy(int) for p, g in active.groupby("player")}
        focal_tile = paths["terra"][-1]
        row = sample.iloc[0]
        peaks, top = peak_masks(maps[row.env_class][row.env_id], True)
        assert peaks.flat[focal_tile] and not top.ravel()[paths["terra"]].any()
        assert top.ravel()[paths["people"]].any()
        if goal == "accumulation":
            assert paths["sonnet"][-1] == focal_tile and not top.ravel()[paths["sonnet"]].any()
        else:
            assert top.ravel()[paths["sonnet"]].any()


def legend(fig, handles, y=.01):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, y), ncol=len(handles),
               frameon=False, fontsize=9, columnspacing=1.2, handlelength=2.8)


def save(fig, name):
    fig.savefig(MAIN_RESULTS / f"{name}.pdf", metadata=style.PDF_METADATA)
    plt.close(fig)


def facets(columns=2):
    fig, axes = plt.subplots(2, columns, squeeze=False, figsize=(6.4 if columns == 1 else 8.0, 3.85))
    fig.subplots_adjust(left=.11, right=.985, bottom=.22, top=.98, wspace=.26, hspace=.46)
    return fig, axes


def polish(ax, direction="y"):
    ax.grid(axis=direction, color=style.GRID, lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def progress(data, metric, ylabel, *, panel="goal", levels=GOALS, name=None):
    """One curve per player and click, in a panel per horizon (rows) and level (columns)."""
    fig, axes = facets(len(levels))
    for i, h in enumerate(HORIZONS):
        for j, level in enumerate(levels):
            ax = axes[i, j]
            for player in PLAYERS:
                group = data[(data[panel] == level) & (data.player == player) & (data.horizon == h)].sort_values("click")
                x, y = group.click, group[metric]
                if metric in ("coverage", "global_by_click"):
                    x, y = np.r_[0, x], np.r_[0, y]
                ax.plot(x, y, color=style.COLOURS[player], linestyle=style.LINESTYLES[player], lw=style.CURVE_WIDTH,
                        label=SHORT[player], drawstyle="steps-post" if metric == "global_by_click" else "default")
            ax.set(xlim=(0, h), xticks=np.arange(0, h + 1, h // 4))
            if j == 0:
                ax.set_ylabel(f"{ylabel}\n({h} clicks)")
            if i == 1:
                ax.set_xlabel("Click")
            if metric in ("coverage", "global_by_click"):
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if metric == "coverage":
                ax.set(ylim=(-.009, .36), yticks=[0, .1, .2, .3])
            elif metric == "global_by_click":
                ax.set(ylim=(-.03, 1.02), yticks=[0, .25, .5, .75, 1])
            else:
                ax.set(ylim=(.35, 1.02), yticks=[.4, .6, .8, 1])
                assert data[metric].between(.35, 1.02).all()
            polish(ax)
    legend(fig, axes[0, 0].get_lines())
    save(fig, name or metric)


def composition(data, peak_moves=False):
    """Stacked shares per player: highest kind of peak reached, or the next move after a peak."""
    categories = DIRECTIONS if peak_moves else ("Global maximum", "Local peak only", "No peak")
    styles = style.PEAK_MOVES if peak_moves else style.PEAK_OUTCOMES
    if peak_moves:
        fig, axes = plt.subplots(2, 1, figsize=(7.6, 5.3))
        fig.subplots_adjust(left=.18, right=.97, bottom=.15, top=.99, hspace=.35)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.25))
        fig.subplots_adjust(left=.11, right=.985, bottom=.30, top=.98, wspace=.30)
    for ax, level, label in zip(axes, GOALS, GOAL_LABELS, strict=True):
        group = data[data["goal"].eq(level)]
        if peak_moves:
            discoveries = group[group.discovery_type.eq("any_peak")]
            shares = discoveries.pivot(index="player", columns="next_move", values="probability")
            ax.set_ylabel(label)
        else:
            g = group.set_index("player")
            shares = pd.DataFrame({categories[0]: g.global_hits / g.rounds, categories[1]: g.local_only / g.rounds})
            shares[categories[2]] = 1 - shares.sum(axis=1)
        left = np.zeros(len(PLAYERS))
        for k, (category, (color, hatch)) in enumerate(zip(categories, styles, strict=True)):
            v = shares.loc[list(PLAYERS), category].to_numpy()
            ax.barh(range(len(PLAYERS)), v, left=left, facecolor=color, hatch=hatch, edgecolor=style.INK,
                    linewidth=.4, height=.73)
            for i in np.flatnonzero(v >= .12):
                ax.text(left[i] + v[i] / 2, i, f"{v[i]:.0%}", ha="center", va="center", fontsize=8,
                        color=style.WHITE if k == 0 else style.INK,
                        bbox=dict(facecolor=color, linewidth=0, pad=.35))
            left += v
        np.testing.assert_allclose(left, 1, atol=1e-7)
        ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1], yticks=range(5), yticklabels=[SHORT[p] for p in PLAYERS])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.invert_yaxis()
    legend(fig, [Patch(facecolor=c, edgecolor=style.INK, hatch=h, label=k)
                 for k, (c, h) in zip(categories, styles, strict=True)])
    save(fig, "next-move" if peak_moves else "peak-outcomes")


def draw_path(ax, field, tiles, colour):
    """The visual language of the board maps: the landscape (darker = higher), a line through
    consecutive choices from the free starting tile (`tiles[0]`), a circle per actively clicked
    tile whose area grows with its clicks, and the starting tile as a white square."""
    image = ax.imshow(field, cmap=style.reward_cmap(), vmin=0, vmax=1, interpolation="nearest")
    y, x = np.unravel_index(tiles, field.shape)
    ax.plot(x, y, color=style.INK, lw=.85, alpha=.74)
    tile, count = np.unique(tiles[1:], return_counts=True)
    cy, cx = np.unravel_index(tile, field.shape)
    ax.scatter(cx, cy, s=6 + 5.5 * count, facecolor=colour, edgecolor=style.WHITE, linewidth=.55, zorder=3)
    ax.scatter(x[0], y[0], marker="s", s=29, facecolor=style.WHITE, edgecolor=style.INK, linewidth=.9, zorder=4)
    ax.set(xticks=[], yticks=[], xlim=(-.6, 10.6), ylim=(10.6, -.6))
    return image


def example_maps(trials, maps, players=("people", "sonnet", "terra"), png=None):
    """The paths of the people, Sonnet and Terra on the two example rounds, over the landscape.
    With `png`, the same figure is written to that path with a title on every panel (the player
    and the number of tiles it clicked), for the README; the paper's copy gets its panel titles
    from LaTeX."""
    fig = plt.figure(figsize=(8, 6.45 if png is None else 6.75))
    blocks = fig.add_gridspec(len(EXAMPLES), len(players), left=.09, right=.98, bottom=.19,
                              wspace=.09, **(dict(top=.99, hspace=.17) if png is None else dict(top=.955, hspace=.2)))
    for row, (level, person, rnd) in enumerate(EXAMPLES):
        sample = trials[(trials["goal"] == level) & (trials.participant == person) & (trials["round"] == rnd)]
        first = sample.iloc[0]
        field = maps[first.env_class][first.env_id]
        _, top = peak_masks(field, True)
        gy, gx = np.where(top)
        final = sample[(sample.player == "terra") & (sample.click == 40)].tile.item()
        ly, lx = np.unravel_index(final, field.shape)
        for col, p in enumerate(players):
            ax = fig.add_subplot(blocks[row, col])
            frame = sample[sample.player == p].sort_values("click")
            im = draw_path(ax, field, frame.tile.to_numpy(int), style.COLOURS[p])
            ax.scatter(lx, ly, marker="o", s=235, facecolor="none", edgecolor=style.INK, linewidth=1.5, zorder=5)
            ax.scatter(gx, gy, marker="*", s=94, facecolor=style.WHITE, edgecolor=style.INK, linewidth=.8, zorder=6)
            if col == 0:
                ax.set_ylabel(GOAL_LABELS[row], labelpad=6)
            if png is not None:
                ax.set_title(f"{'Human' if p == 'people' else NAMES[p]}: {frame.tile.iloc[1:].nunique()} tiles in {len(frame) - 1} clicks",
                             fontsize=9.5, pad=5)
    colorax = fig.add_axes([.32, .12, .36, .018])
    scale = fig.colorbar(im, cax=colorax, orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    scale.set_label("Underlying tile value", labelpad=1, fontsize=9)
    marks = [("s", style.WHITE, style.INK, "Start"), ("o", style.GRAY, style.WHITE, "Active clicks"),
             ("o", "none", style.INK, "Focal local peak"), ("*", style.WHITE, style.INK, "Global maximum")]
    legend(fig, [Line2D([], [], ls="", marker=m, markerfacecolor=f, markeredgecolor=e, ms=8, label=l)
                 for m, f, e, l in marks], y=.002)
    if png is None:
        save(fig, "example-paths")
    else:
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=200, facecolor=style.WHITE, metadata={"Software": None})
        plt.close(fig)


def example_tiles(forecasts):
    """Two forecast boards (the first rough and the first smooth board with one click left):
    the points shown so far with three marked targets (revealed, adjacent, farther), and the
    underlying landscape. Asserts that each target's distance to the revealed tiles is as
    recorded and that every LLM gave a point forecast for it. Returns the two grids
    (kind, grid id)."""
    forecasts = forecasts.loc[forecasts.clicks_left.eq(1)]
    trials = human.load_wu2018()
    maps = human.load_environments()
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.95))
    fig.subplots_adjust(left=.13, right=.95, top=.94, bottom=.15, wspace=.12, hspace=.24)
    grids = []
    for i, (kind, letters) in enumerate([("rough", "ABC"), ("smooth", "DEF")]):
        board_name = forecasts.loc[forecasts.env_class.eq(kind), "state"].min()
        board = forecasts.loc[forecasts.state.eq(board_name)]
        person, rnd = board[["participant", "round"]].drop_duplicates().iloc[0]
        history = trials.loc[trials.participant.eq(person) & trials["round"].eq(rnd)
                             & trials.click.lt(20)].sort_values("click")
        np.testing.assert_array_equal(history.click, np.arange(20))
        field = maps[kind][history.env_id.iat[0]]
        grids.append((kind, int(history.env_id.iat[0])))
        seen = history.drop_duplicates("tile", keep="last").set_index("tile").shown
        revealed_xy = np.array(np.unravel_index(seen.index, field.shape)).T
        visible, truth = axes[i]
        visible.set_facecolor(style.HIDDEN_TILE)
        for tile, points in seen.items():
            y, x = np.unravel_index(tile, field.shape)
            visible.add_patch(Rectangle((x - .5, y - .5), 1, 1, color=style.WHITE, zorder=0))
            visible.text(x, y, str(points), ha="center", va="center", fontsize=7, color=style.TILE_TEXT)
        image = truth.imshow(field, cmap=style.reward_cmap(), vmin=0, vmax=1, interpolation="nearest")
        for ax in axes[i]:
            height, width = field.shape
            ax.set(xlim=(-.5, width - .5), ylim=(height - .5, -.5), aspect="equal")
            ax.set_xticks([0, width // 2, width - 1], [1, width // 2 + 1, width])
            ax.set_yticks([0, height // 2, height - 1], [1, height // 2 + 1, height])
            ax.set_xticks(np.arange(width + 1) - .5, minor=True)
            ax.set_yticks(np.arange(height + 1) - .5, minor=True)
            ax.grid(which="minor", color=style.TILE_GRID, lw=.4, alpha=.7)
            ax.tick_params(which="both", length=0, labelsize=7, pad=2)
            for spine in ax.spines.values():
                spine.set_color(style.FRAME)
        visible.set_ylabel(kind.capitalize(), fontsize=10)
        # Selection uses location and revealed status only, independent of rewards and replies.
        targets = board[["tile", "group", "distance"]].drop_duplicates()
        for letter, group in zip(letters, ["Revealed", "Adjacent", "Farther"], strict=True):
            target = targets.loc[targets.group.eq(group)].sort_values(
                ["distance", "tile"], ascending=[False, True]).iloc[0]
            tile = int(target.tile)
            y, x = np.unravel_index(tile, field.shape)
            assert np.abs(revealed_xy - [y, x]).sum(axis=1).min() == target.distance
            visible.add_patch(Rectangle((x - .46, y - .46), .92, .92, fill=False,
                                        edgecolor=style.INK, lw=1.35, zorder=4))
            truth.text(x, y, letter, ha="center", va="center", fontsize=7.5, weight="bold",
                       bbox=dict(boxstyle="round,pad=.12", facecolor=style.WHITE, edgecolor=style.INK, lw=.7))
            replies = board.loc[board.tile.eq(tile)]
            estimates = replies.pivot(index="model", columns="ask", values="estimate").loc[
                ["haiku", "luna", "sonnet", "terra"], [1, 2]]
            assert estimates.notna().all().all() and replies.truth_mean.nunique() == 1
    bar = fig.colorbar(image, cax=fig.add_axes([.32, .067, .36, .019]),
                       orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    bar.set_label("Underlying tile value (grid maximum = 1)", fontsize=8, labelpad=1)
    bar.ax.tick_params(labelsize=7, pad=1, length=2)
    save(fig, "example-tiles-panels")
    return grids


def boards(trials, maps, avoid=()):
    """A rough and a smooth grid of the matched rounds with the path of the human who played
    each (`BOARDS`), in the visual language of the example maps; small, for the Approach
    section. Asserts the kind of grid and the horizon, and that neither grid is one of the
    example maps' or of `avoid` (the forecast boards). Returns per panel the goal, participant,
    round (one-based, as the paper counts), kind of grid, grid id and horizon."""
    width, height, side, left, gap = 4.95, 2.4, 2.16, .02, .1  # inches; the paper shows it at 0.62 \linewidth
    fig = plt.figure(figsize=(width, height))
    bottom = (height - side) / 2 / height
    examples = set()
    for level, person, rnd in EXAMPLES:
        first = trials[(trials["goal"] == level) & (trials.participant == person) & (trials["round"] == rnd)].iloc[0]
        examples.add((first.env_class, int(first.env_id)))
    shown = []
    for k, (level, person, rnd) in enumerate(BOARDS):
        frame = trials[(trials["goal"] == level) & (trials.player == "people") & (trials.participant == person)
                       & (trials["round"] == rnd)].sort_values("click")
        first = frame.iloc[0]
        kind, grid, horizon = first.env_class, int(first.env_id), int(first.horizon)
        np.testing.assert_array_equal(frame.click, np.arange(horizon + 1))
        assert kind == ("rough", "smooth")[k] and horizon == 20
        assert (kind, grid) not in examples | set(avoid)
        ax = fig.add_axes([(left + k * (side + gap)) / width, bottom, side / width, side / height])
        image = draw_path(ax, maps[kind][grid], frame.tile.to_numpy(int), style.COLOURS["people"])
        ax.set_xticks(np.arange(12) - .5, minor=True)
        ax.set_yticks(np.arange(12) - .5, minor=True)
        ax.grid(which="minor", color=style.TILE_GRID, lw=.4, alpha=.7)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set(visible=True, color=style.FRAME)
        shown.append((level, person, rnd + 1, kind, grid, horizon))
    colour_axis = fig.add_axes([(left + 2 * side + gap + .07) / width, bottom, .07 / width, side / height])
    bar = fig.colorbar(image, cax=colour_axis, ticks=[0, .5, 1])
    bar.set_label("Underlying tile value", labelpad=2)
    bar.ax.set_yticklabels(["0", "0.5", "1"])
    bar.ax.tick_params(labelsize=8, pad=1, length=2)
    bar.outline.set_visible(False)
    save(fig, "boards")
    return shown


def performance_bars(perf, condition_labels):
    """The history comparison on all grids: reward, best tile, re-clicks, global hits and the
    reward gap to the people, without and with the record (the paper labels the panels)."""
    metrics = [("reward", "Points per click"), ("best", "Best tile"),
               ("repeat", "Re-clicks"), ("hit_share", "Global hits"), ("human_gap", "Reward gap vs. humans\n(95% CI)")]
    data = perf.assign(hit_share=perf.global_hits / perf.rounds)
    height = 2.55 + .65
    fig, axes = plt.subplots(1, len(metrics), squeeze=False, figsize=(8.9, height),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.15, 1.35]})
    fig.subplots_adjust(left=.091, right=.982, top=1 - .58 / height, bottom=.53 / height, wspace=.22, hspace=.60)
    sample = data[data.surface.eq("all")].set_index(["condition", "player"])
    for col, (ax, (metric, _)) in enumerate(zip(axes[0], metrics, strict=True)):
        for i, player in enumerate(PLAYERS):
            if player == "people" and metric == "human_gap":
                continue
            conditions = ("baseline",) if player == "people" else ("baseline", "history")
            for condition in conditions:
                r = sample.loc[condition, player]
                value = r[metric]
                # The record condition hatched and outlined in the player's colour, as in robustness_bars.
                filled = condition == "baseline"
                colour = style.COLOURS[player]
                color = colour if filled else style.WHITE
                offset = 0 if player == "people" else (-.195 if filled else .195)
                y = i + offset
                ax.barh(y, value, height=.32, facecolor=color, hatch="" if filled else style.HATCH_OTHER,
                        edgecolor=colour, linewidth=.45 if filled else .8)
                if metric == "human_gap":
                    ax.errorbar(value, y, xerr=[[value - r.low], [r.high - value]], fmt="none",
                                color=style.ERROR_BAR, elinewidth=1.1, capsize=2)
                elif metric == "hit_share":
                    ax.text(value + .021, y, f"{int(r.global_hits)}/{int(r.rounds)}", va="center", fontsize=7.1)
                else:
                    label = f"{value:.1%}" if metric == "repeat" else f"{value:.3f}"
                    inside = value > .45
                    ax.text(value - .025 if inside else value + .025, y, label,
                            ha="right" if inside else "left", va="center", fontsize=7.2,
                            color=style.WHITE if inside and player == "people" else style.INK,
                            bbox=dict(facecolor=color, linewidth=0, pad=.15) if inside else None)
        ax.set(ylim=(len(PLAYERS) - .51, -.51), yticks=np.arange(len(PLAYERS)))
        ax.set_yticklabels([SHORT[p] for p in PLAYERS] if col == 0 else [])
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.tick_params(axis="x", length=2, labelsize=7.5, colors=style.TICK_LABEL)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(style.BAR_SPINE)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.6, color=style.BAR_GRID)
        if metric == "human_gap":
            ax.set(xlim=(-.155, .305), xticks=[-.1, 0, .1, .2, .3])
            ax.axvline(0, color=style.ZERO_LINE, linewidth=.8, zorder=1)
        else:
            labels = ["0%", "50%", "100%"] if metric in ("repeat", "hit_share") else ["0", "0.5", "1"]
            ax.set(xlim=(0, 1), xticks=[0, .5, 1], xticklabels=labels)
    handles = [Patch(facecolor=style.GRAY, edgecolor=style.GRAY, label=condition_labels[0]),
               Patch(facecolor=style.WHITE, edgecolor=style.GRAY, hatch=style.HATCH_OTHER, label=condition_labels[1]),
               Patch(facecolor=style.INK, edgecolor=style.INK, label="Human benchmark")]
    legend(fig, handles, y=.005)
    return fig


def history_figures():
    performance = pd.read_csv(HISTORY / "performance.csv")
    save(performance_bars(performance, ("One session per round", "All rounds in one session")),
         "history-performance-panels")
    by_click = pd.read_csv(HISTORY / "by_click.csv")
    progress(by_click, "coverage", "Grid clicked", panel="condition", levels=("baseline", "history"),
             name="history-coverage")


def forecast_tables():
    """Tables 3 and 4: LLM forecasts against the landscape, with the common GP benchmark."""
    summary = pd.read_csv(BELIEFS / "summary.csv")
    scores = summary.loc[summary.deadline.eq("both")].pivot(index=["group", "model"], columns="metric", values="mean")
    metrics = ["truth_gap", "truth_abs_gap", "mse", "coverage", "width"]
    header = r"Forecaster & Signed gap & Abs. gap & MSE & Coverage (\%) & Width \\"
    models = ["haiku", "luna", "sonnet", "terra"]
    for split, name in [(False, "forecast-accuracy"), (True, "forecast-by-location")]:
        groups = ["All tiles", "Revealed", "Adjacent", "Farther"] if split else ["All tiles"]
        format_cols = "llrrrrr" if split else "lrrrrr"
        lines = [r"\begin{tabular}{@{}" + format_cols + r"@{}}", r"\toprule",
                 ("Tiles & " if split else "") + header]
        for group in groups:
            lines.append(r"\midrule")
            forecasters = [*models, "GP"] if split else [*models, "All four", "GP"]
            for model in forecasters:
                # The common GP is evaluated on the matched forecasts, pooled equally over LLMs.
                source = scores.loc[group, "All four" if model == "GP" else model]
                prefix = "bayes_" if model == "GP" else "llm_"
                cells = [group if model == models[0] else ""] if split else []
                cells.append(NAMES.get(model, model))
                for metric in metrics:
                    value = source[prefix + metric] * (100 if metric == "coverage" else 1)
                    cells.append(f"${round(value, 1) + 0.:.1f}$")
                lines.append(" & ".join(cells) + r" \\")
        write_text(MAIN_RESULTS / f"{name}.tex", "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""]))


def preference_tables():
    """Tables 5 and 6: what the fitted choice models trade for a narrower interval, a new tile
    and one extra step, in expected points."""
    source = BELIEFS / "preferences"
    intervals = pd.read_csv(source / "preference_intervals.csv", dtype={"deadline": str})
    full = intervals.loc[intervals.analysis.eq("fixed GP")].set_index(["model", "metric", "deadline"]).sort_index()
    fits = pd.read_csv(source / "coefficients.csv")
    simple = fits.loc[fits.source.eq("GP") & fits.spec.eq("mean_width") & fits.prior_sd.eq(10)]
    simple = simple.set_index(["model", "deadline"])

    def points(value):
        return f"${value:.1f}$" if abs(value) >= .05 else "$0.0$"

    def point_and_interval(row, direction=1):
        if not row.identified:
            return "Weak reward slope"
        low, high = sorted([direction * row.low, direction * row.high])
        return f"{points(direction * row.plugin)} [{points(low)}, {points(high)}]"

    widths = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
              r" & \multicolumn{3}{c}{Mean and width only} & \multicolumn{3}{c}{Adding novelty and distance} \\",
              r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
              r"Model & 1 left & 21 left & Change & 1 left & 21 left & Change [95\% CI] \\", r"\midrule"]
    controls = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
                r" & \multicolumn{2}{c}{Unopened tile} & \multicolumn{2}{c}{One extra step} \\",
                r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
                r"Model & 1 click left & 21 clicks left & 1 click left & 21 clicks left \\", r"\midrule"]
    for model in ("haiku", "luna", "sonnet", "terra"):
        reduced = simple.loc[model]
        narrower = -10 * reduced.width10 / reduced.mean10
        change = narrower[21] - narrower[1]
        adjusted = full.loc[(model, "points_width10"), :]
        values = [narrower[1], narrower[21], change, -adjusted.at["1", "plugin"], -adjusted.at["21", "plugin"]]
        cells = [NAMES[model], *map(points, values), point_and_interval(adjusted.loc["change"], -1)]
        widths.append(" & ".join(cells) + r" \\")
        estimates, bounds = [NAMES[model]], [""]
        for metric in ("points_new_tile", "points_distance"):
            for deadline in ("1", "21"):
                row = full.loc[model, metric, deadline]
                estimates.append(points(row.plugin) if row.identified else "Weak reward slope")
                bounds.append(r"\footnotesize " + f"[{points(row.low)}, {points(row.high)}]" if row.identified else "")
        controls.append(" & ".join(estimates) + r" \\*")
        controls.append(" & ".join(bounds) + r" \\")
    for name, lines in [("narrower-interval", widths), ("novelty-distance", controls)]:
        write_text(MAIN_RESULTS / f"{name}.tex", "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""]))


def main(runs=RUNS) -> None:
    MAIN_RESULTS.mkdir(parents=True, exist_ok=True)
    style.use(style.EXHIBITS_RC)
    trials = pd.concat([matched_trials(runs, goal=g) for g in GOALS])
    maps = human.load_environments()
    curves, rounds = recorded_outcomes(trials, maps)
    check_free_play(curves, rounds)
    check_examples(trials, maps)
    by_click = pd.read_csv(FREE_PLAY / "by_click.csv")
    for data, metric, label in [(by_click, "global_by_click", "Rounds with hit"), (by_click, "coverage", "Grid clicked"),
                                (curves, "mean_reward", "Mean reward"), (curves, "best", "Best tile value")]:
        progress(data, metric, label)
    composition(pd.read_csv(FREE_PLAY / "peaks.csv"))
    composition(pd.read_csv(FREE_PLAY / "after_discovery.csv"), peak_moves=True)
    example_maps(trials, maps)
    forecast_grids = example_tiles(pd.read_csv(BELIEFS / "scored_forecasts.csv.gz"))
    boards(trials, maps, avoid=forecast_grids)
    history_figures()
    forecast_tables()
    preference_tables()
