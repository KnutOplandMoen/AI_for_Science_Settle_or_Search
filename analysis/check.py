"""Compare the regenerated tables and CSVs with the copies committed in git (HEAD).

    python -m analysis.check

Tables (.tex) must match exactly, apart from line ends; CSVs must have the same rows and
columns, with numbers equal to within 1e-9 (absolute). Figures are listed but not compared,
because their bytes depend on the matplotlib and font versions. Returns 1 if anything differs.
"""
from __future__ import annotations

import io
import subprocess
import sys

import numpy as np
import pandas as pd

from .common import GENERATED, RESULTS, ROOT

TOLERANCE = 1e-9


def committed(path) -> bytes | None:
    relative = path.relative_to(ROOT).as_posix()
    try:
        result = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=ROOT, capture_output=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout if result.returncode == 0 else None


def read_table(data: bytes, gz: bool) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data), compression="gzip" if gz else None, float_precision="round_trip")


def compare_csv(new: pd.DataFrame, old: pd.DataFrame) -> str | None:
    if list(new.columns) != list(old.columns):
        return f"columns differ: {list(new.columns)} vs {list(old.columns)}"
    if len(new) != len(old):
        return f"{len(new)} rows, committed {len(old)}"
    worst = 0.
    for column in new.columns:
        a, b = new[column], old[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            a, b = a.to_numpy(float), b.to_numpy(float)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                return f"missing values differ in {column}"
            difference = np.nanmax(np.abs(a - b), initial=0.)
            worst = max(worst, difference)
            if difference > TOLERANCE:
                return f"{column} differs by up to {difference:.3g}"
        elif not a.astype(str).equals(b.astype(str)):
            return f"{column} differs"
    return None


def main() -> int:
    files = sorted([*RESULTS.rglob("*.csv"), *RESULTS.rglob("*.csv.gz"), *GENERATED.rglob("*.tex")])
    figures = sorted(GENERATED.rglob("*.pdf"))
    differ = missing = same = 0
    for path in files:
        old = committed(path)
        name = path.relative_to(ROOT).as_posix()
        if old is None:
            print(f"no committed copy  {name}")
            missing += 1
            continue
        if path.suffix == ".tex":
            problem = None if path.read_bytes().replace(b"\r\n", b"\n") == old.replace(b"\r\n", b"\n") else "text differs"
        else:
            gz = path.suffix == ".gz"
            problem = compare_csv(read_table(path.read_bytes(), gz), read_table(old, gz))
        if problem:
            print(f"DIFFERS            {name}: {problem}")
            differ += 1
        else:
            same += 1
    print(f"{same} same, {differ} differ, {missing} without a committed copy; {len(figures)} figures not compared")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
