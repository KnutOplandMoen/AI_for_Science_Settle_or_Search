"""Pieces of the analysis steps (analysis/) that need no run folders: the people's numbers
quoted in the text, the round measures of the reference agents, the comparison of committed
tables and the single place of the figure styles."""
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from analysis import baselines, check, numbers, palette


def test_the_people_with_both_horizons():
    people = numbers.people_clicks_left()
    assert people["people"] == 41 and people["short"] == pytest.approx(0.69, abs=0.005)


def test_round_measures_of_a_reference_agent_by_hand():
    field = np.zeros((11, 11))
    field.flat[5], field.flat[7] = 0.4, 0.9
    # start tile 0, then 5, 5 (a re-click) and 7, the global maximum
    m = baselines.round_measures([0, 5, 5, 7], np.array([10., 40., 42., 90.]), field)
    assert m["reward"] == pytest.approx((40 + 42 + 90) / 3 / 100)
    assert m["best"] == 0.9 and m["hit"] and m["repeat"] == pytest.approx(1 / 3)
    assert not baselines.round_measures([7, 5], np.array([90., 40.]), field)["hit"]  # the start is no click


def test_tables_are_compared_to_within_the_tolerance():
    old = pd.DataFrame({"player": ["a", "b"], "value": [0.5, 1.0]})
    assert check.compare_csv(old.assign(value=[0.5 + 1e-12, 1.0]), old) is None
    assert "value" in check.compare_csv(old.assign(value=[0.5 + 1e-6, 1.0]), old)
    assert "rows" in check.compare_csv(old.iloc[:1], old)
    assert check.compare_csv(old.assign(player=["a", "c"]), old) == "player differs"


def test_styles_reset_matplotlib_first():
    palette.use(palette.ROBUSTNESS_RC)
    assert not mpl.rcParams["axes.spines.left"]
    palette.use(palette.EXHIBITS_RC)
    assert mpl.rcParams["axes.spines.left"] and mpl.rcParams["font.size"] == 9


def test_colours_and_styles_are_defined_in_the_palette_only():
    folder = Path(palette.__file__).parent
    for path in folder.glob("*.py"):
        if path.name == "palette.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"#[0-9a-fA-F]{6}\b", text), path.name
        assert "rcParams" not in text, path.name
