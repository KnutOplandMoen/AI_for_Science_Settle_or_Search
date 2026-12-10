"""Rebuild every generated input of the paper from the run folders and the human data.

    python -m analysis.reproduce [--runs runs] [--workers 8] [--full] [--check]

Reads `runs/` (the LLM and reference-agent run folders) and `data/wu2018/`; calls no model.
Intermediate tables go to `results/`, the paper's tables and figures to
`paper/generated/main-results/`, its two macros to `paper/generated/behaviour_numbers.tex`.

Three steps of the forecast analysis are slow (GP benchmark of every board, belief maps, and
the bootstrap of the choice models). Their outputs are committed (`results/beliefs/
scored_forecasts.csv.gz`, `surfaces/parameters.csv`, `preferences/coefficients.csv` and
`bootstrap.csv.gz`) and are recomputed only with --full. --check then compares the outputs
with the committed copies (`analysis.check`); it can also run alone, `python -m analysis.check`.
"""
from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"  # one BLAS thread per process: identical numbers on every machine

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from pipeline import comparisons, simulate  # noqa: E402

from . import (baselines, belief_summary, beliefs, check, choice_rewards, exhibits, forecast_surfaces,  # noqa: E402
               free_play, history, numbers, preferences, robustness)
from .common import RESULTS, RUNS  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS, help="the run folders (default: runs/)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="processes")
    parser.add_argument("--full", action="store_true", help="also recompute the slow forecast steps")
    parser.add_argument("--check", action="store_true", help="compare the outputs with the committed copies")
    args = parser.parse_args(argv)
    runs, workers = args.runs, args.workers
    steps = [
        ("comparisons", lambda: comparisons.comparisons(runs, RESULTS / "comparisons")),
        ("reference gaps", lambda: simulate.gaps_main(
            ["--task", "wu2018-new", "--participants", "10", "--plays", "5", "--seed", "0",
             "--workers", str(workers), "--out", str(RESULTS / "reference_gaps")])),
    ]
    if args.full:
        steps += [
            ("forecast scores (slow)", lambda: beliefs.main(runs, workers=workers)),
            ("belief maps (slow)", lambda: forecast_surfaces.main(workers=workers)),
            ("choice models (slow)", lambda: preferences.fit(runs, workers=workers)),
        ]
    steps += [
        ("forecast summary", belief_summary.main),
        ("choice rewards", lambda: choice_rewards.main(runs)),
        ("preference intervals", preferences.intervals),
        ("free play", lambda: free_play.main(runs)),
        ("history", lambda: history.main(runs)),
        ("baselines", lambda: baselines.main(runs, workers=workers)),
        ("exhibits", lambda: exhibits.main(runs)),
        ("robustness", robustness.main),
        ("numbers", numbers.main),
    ]
    start = time.perf_counter()
    for name, step in steps:
        began = time.perf_counter()
        step()
        print(f"[{time.perf_counter() - began:6.1f} s] {name}", flush=True)
    print(f"[{time.perf_counter() - start:6.1f} s] all steps", flush=True)
    return check.main() if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
