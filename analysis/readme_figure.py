"""The figure at the top of the README: the paper's example paths (fig:paths) as a PNG.

    python -m analysis.readme_figure

Writes `docs/example-paths.png` from `runs/` and `data/wu2018/`. It is the same drawing as
`paper/generated/main-results/example-paths.pdf`, with a title on every panel. It is not part of
`analysis.reproduce`, because the bytes of a PNG depend on the matplotlib and font versions.
"""
from __future__ import annotations

import pandas as pd

from pipeline import human

from . import palette as style
from .common import GOALS, ROOT, RUNS, matched_trials
from .exhibits import example_maps

PNG = ROOT / "docs" / "example-paths.png"


def main(runs=RUNS) -> None:
    style.use(style.EXHIBITS_RC)
    trials = pd.concat([matched_trials(runs, goal=g) for g in GOALS])
    example_maps(trials, human.load_environments(), png=PNG)
    print(f"wrote {PNG.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
