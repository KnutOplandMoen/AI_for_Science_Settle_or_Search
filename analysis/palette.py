"""Every colour, line style, colormap and matplotlib setting of the paper's figures.

The figure scripts import their styles from here and nowhere else, so a re-colouring of the
figures changes this file only. One palette runs through the whole paper:

* players: every player has one colour in every figure (`COLOURS`): Haiku blue, Luna orange,
  Sonnet aqua, Terra yellow, the humans near-black ink. The reference agents (random, human
  model, GP-UCB) are neutral grey (`REFERENCE`). Colour is never the only cue: Haiku and Luna
  are dashed in the click-by-click curves, bars carry the player's name on the axis, and the
  second condition of a bar pair is hatched and outlined instead of filled, so the figures
  survive greyscale printing and colour-blind readers.
* landscapes: every board heatmap (example-paths, example-tiles-panels, boards) uses the one
  sequential colormap `reward_cmap()`, light = low, dark = high, in a muted violet that no
  player uses, so the player colours, the black paths and the white markers stay legible on it.
* stacked categories (peak-outcomes, next-move) are ordered steps of the same violet ramp, dark
  to light, with hatches; categories are not players, so they never take a player colour.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.style
from matplotlib.colors import LinearSegmentedColormap

# Neutral inks
INK = "#222222"            # text, outlines, markers, the humans
GRAY = "#666666"           # neutral legend swatches (active clicks, the two history conditions)
REFERENCE = "#6b6b6b"      # reference agents (random, human model, GP-UCB) in robustness_bars
WHITE = "white"

# One colour per player in every figure. Terra's yellow is the robustness figure's #f2a600
# darkened slightly so that thin lines and hatches stay visible on white (contrast 2.3:1
# instead of 2.05:1) without moving closer to Luna's orange (darker yellows soon look orange to
# deuteranopes); Luna is also dashed and Terra solid.
LLM_COLOURS = {"haiku": "#257de0", "luna": "#f47230", "sonnet": "#00b894", "terra": "#e0a000"}
COLOURS = {"people": INK, **LLM_COLOURS}
# Haiku and Luna dashed, Sonnet, Terra and the humans solid (the captions say so)
LINESTYLES = {"people": "-", "haiku": "--", "luna": "--", "sonnet": "-", "terra": "-"}
CURVE_WIDTH = 1.35

# Grids, axes and error bars
GRID = "#dedede"           # grid of the click-by-click panels
BAR_GRID = "#e6e6e6"       # grid of the history performance bars
ROBUSTNESS_GRID = "#e3e3e3"
ERROR_BAR = "#333333"
ZERO_LINE = "#777777"
TICK_LABEL = "#555555"
BAR_SPINE = "#bbbbbb"
FRAME = "#aaaaaa"          # spines of the forecast-target maps
TILE_GRID = "#bcbcbc"      # tile grid of the forecast-target maps
HIDDEN_TILE = "#ededed"    # unrevealed tiles of the forecast-target maps
TILE_TEXT = "#222222"

# The violet ramp (OKLCH hue 300, lightness 0.985 to 0.43): the landscapes take its light
# part, the stacked categories four ordered steps of it.
RAMP = ("#fbf9fe", "#e7e1f4", "#d2c8e8", "#bdafdb", "#a997cc", "#957fbc", "#8169aa", "#6d5496",
        "#594080")
LANDSCAPE = RAMP[:8]       # reward 0 to 1; the darkest step stays light enough for black paths

# Hatches
HATCH_OTHER = "////"       # the second condition of a bar pair (robustness_bars, history bars)
# (fill, hatch) in stack order, dark to light; the first segment carries white labels.
PEAK_MOVES = ((RAMP[8], ""), (RAMP[4], "//"), (RAMP[2], "\\\\"), (RAMP[0], ".."))
PEAK_OUTCOMES = ((RAMP[8], ""), (RAMP[3], "//"), (RAMP[0], ".."))
HUMAN_LINE = (0, (4, 2))   # dash of the human benchmark line in robustness_bars


def reward_cmap() -> LinearSegmentedColormap:
    """Higher underlying rewards are darker, with room for the paths and markers on top."""
    return LinearSegmentedColormap.from_list("reward", LANDSCAPE)


# matplotlib settings, applied on top of matplotlib's defaults
EXHIBITS_RC = {"font.size": 9, "pdf.fonttype": 42, "hatch.linewidth": .5, "axes.spines.top": False,
               "axes.spines.right": False, "axes.edgecolor": "#aaaaaa", "axes.linewidth": .6}
ROBUSTNESS_RC = {"font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False,
                 "axes.spines.right": False, "axes.spines.left": False,
                 "axes.edgecolor": "#aaaaaa", "axes.linewidth": .6,
                 "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK}
PDF_METADATA = {"CreationDate": None, "ModDate": None}  # byte-stable PDFs


def use(settings: dict) -> None:
    """Reset matplotlib to its defaults, then apply `settings` (one of the dicts above)."""
    mpl.style.use("default")
    mpl.rcParams.update(settings)
