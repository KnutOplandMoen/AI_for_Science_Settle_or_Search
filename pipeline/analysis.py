"""Per-round measures of play and the comparisons the paper reports, with the participant as
the unit of analysis.

A play run folder (`trials.csv`), a reference agent's run folder and the human data of Wu et
al. (2018) all give one row per click with the same columns. `game_rounds` reduces each
complete round to the measures below; `paired` and `independent` compare two such tables.

Measures of a round (`GAME_MEASURES`; rounds ended early by invalid replies are left out):

    reward      mean recorded payoff of the clicks on the scale 0..1 (`z / reward_max`); the
                start tile is not a click
    best        the highest noise-free payoff among the clicked tiles, same scale
    repeat      share of clicks on a tile already revealed, the start tile included
    distinct    number of different tiles revealed, the start tile included
    step        mean grid distance (Manhattan) from one revealed tile to the next click
    far         share of clicks three or more steps from the tile before
    new_late    share of the clicks in the last quarter of the round (`quarter_of`) that open
                a new tile

Decision rule (`verdict`): a difference is a "change" if its 95% interval excludes zero and
its size is at least the smallest effect of `SMALLEST_EFFECT`, "no change" if the whole
interval lies within that size of zero, and "unresolved" otherwise.

The reference-gap statistics at the end (`structure_gaps`) summarise per-participant
differences between structured and shuffled landscapes with a percentile bootstrap interval
and a sign-flip test; `pipeline.simulate` uses them for the reference agents of robustness_bars.pdf.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import cogmodels, human, task

TRIAL_COLUMNS = ["agent", "arm", "source", "task", "rounds", "prompt", "reply", "participant",
                 "env_class", "structure", "goal", "round", "horizon", "click", "tile", "shape",
                 "z", "shown", "z_true", "env_id", "scale", "valid", "attempts",
                 "round_ended_early"]
CELL = ["agent", "arm", "task", "rounds", "prompt", "reply", "env_class", "goal", "structure"]
# What two cells share when they differ in the structure condition only.
PAIR = [column for column in CELL if column not in ("arm", "structure")]
NONE = "-"  # in `arm`, `prompt` and `reply` where there is none

STEP_KINDS = ("repeat", "edge", "diagonal", "two_step", "further")
QUARTERS = (1, 2, 3, 4)
N_BOOT = 10_000
N_PERM = 100_000
EXACT_LIMIT = 2**20  # sign patterns up to which the permutation test enumerates all of them


# --------------------------------------------------------------------------------------
# The human trial table
# --------------------------------------------------------------------------------------


def _tidy(trials: pd.DataFrame) -> pd.DataFrame:
    """Columns in the fixed order, stable types, rows sorted."""
    missing = [column for column in TRIAL_COLUMNS if column not in trials.columns]
    if missing:
        raise ValueError(f"trial table without the columns {missing}")
    out = trials[TRIAL_COLUMNS].copy()
    for column in ("tile", "z", "shown"):
        out[column] = out[column].astype("Int64")
    for column in ("valid", "round_ended_early"):
        out[column] = out[column].astype(bool)
    for column in ("participant", "round", "horizon", "click", "attempts"):
        out[column] = out[column].astype(int)
    return out.sort_values([*CELL, "participant", "round", "click"], kind="stable").reset_index(drop=True)


def human_trials(task_name: str = "wu2018") -> pd.DataFrame:
    """The human participants of Wu et al. (2018, Experiment 2) as a trial table, with the
    noise-free payoff `z_true` of every clicked tile."""
    if task_name != task.WU2018.name:
        raise ValueError(f"no human data for task {task_name!r}")
    trials = human.load_wu2018()
    z_true = np.empty(len(trials))
    for env_class, landscapes in human.load_environments().items():
        own = (trials["env_class"] == env_class).to_numpy()
        flat = landscapes.reshape(len(landscapes), -1)
        z_true[own] = human.WU_REWARD_MAX * flat[trials.loc[own, "env_id"].to_numpy(),
                                                 trials.loc[own, "tile"].to_numpy()]
    return _tidy(trials.assign(
        agent="human", arm=NONE, source=f"human_{task_name}", task=task_name, rounds="human",
        prompt=NONE, reply=NONE, structure="structured", z_true=np.round(z_true, 4), valid=True,
        attempts=(trials["click"] > 0).astype(int), round_ended_early=False))


# --------------------------------------------------------------------------------------
# Measures of a round
# --------------------------------------------------------------------------------------


def step_kinds(shape: Sequence[int], tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each click of a round: the index into `STEP_KINDS` of the step from the previous
    tile, and its grid (Manhattan) distance. `tiles` starts with the start tile."""
    coords = cogmodels.grid_coords(shape)[np.asarray(tiles, dtype=int)]
    offset = np.abs(np.diff(coords, axis=0))
    distance, reach = offset.sum(axis=1), offset.max(axis=1)
    kind = np.full(len(distance), STEP_KINDS.index("further"))
    kind[(reach == 2) & (distance == 2)] = STEP_KINDS.index("two_step")
    kind[(reach == 1) & (distance > 1)] = STEP_KINDS.index("diagonal")
    kind[distance == 1] = STEP_KINDS.index("edge")
    kind[distance == 0] = STEP_KINDS.index("repeat")
    return kind, distance


def quarter_of(clicks: np.ndarray | Sequence[int], horizon: int) -> np.ndarray:
    """The quarter (1..4) of a round with `horizon` clicks in which each click (1..horizon)
    lies: quarter `q + 1` begins after the first `floor(q * horizon / 4)` clicks."""
    clicks = np.asarray(clicks, dtype=int)
    starts = [(q * int(horizon)) // 4 for q in (1, 2, 3)]
    return 1 + sum(((clicks - 1) >= start).astype(int) for start in starts)


GAME_KEY = ["env_class", "goal", "participant", "round"]
GAME_MEASURES = ("reward", "best", "repeat", "distinct", "step", "far", "new_late")
SMALLEST_EFFECT: dict[str, float] = {"reward": 0.05, "best": 0.05, "repeat": 0.10, "far": 0.10, "new_late": 0.10}
"""Smallest difference counted as a change: 0.05 on the payoff scale of 0 to 1, 10 percentage
points for a share."""
GAME_ROUND_COLUMNS = [*GAME_KEY, "horizon", "env_id", "clicks", *GAME_MEASURES]


def game_rounds(trials: pd.DataFrame, reward_max: float = 100.0) -> pd.DataFrame:
    """One row per complete round of a trial table (`GAME_ROUND_COLUMNS`), for a model's run,
    the people (`human_trials`) or a reference agent alike."""
    rows = []
    complete = trials[~trials["round_ended_early"].astype(bool)]
    for key, frame in complete.groupby(GAME_KEY, sort=True):
        frame = frame.sort_values("click")
        shape = human.parse_shape(frame["shape"].iloc[0])
        tiles = frame["tile"].astype(int).to_numpy()
        n = len(tiles) - 1
        if n == 0:
            continue
        _, distance = step_kinds(shape, tiles)
        seen = {int(tiles[0])}
        new = []
        for tile in tiles[1:]:
            new.append(int(tile) not in seen)
            seen.add(int(tile))
        new = np.array(new)
        late = new[quarter_of(np.arange(1, n + 1), n) == QUARTERS[-1]]
        rows.append({
            **dict(zip(GAME_KEY, key)), "horizon": int(frame["horizon"].iloc[0]),
            "env_id": int(frame["env_id"].iloc[0]), "clicks": n,
            "reward": float(frame["z"].astype(float).to_numpy()[1:].mean() / reward_max),
            "best": float(frame["z_true"].astype(float).to_numpy()[1:].max() / reward_max),
            "repeat": float(1.0 - new.mean()),
            "distinct": float(len(seen)),
            "step": float(distance.mean()),
            "far": float((distance >= 3).mean()),
            "new_late": float(late.mean()) if len(late) else np.nan,
        })
    return pd.DataFrame(rows, columns=GAME_ROUND_COLUMNS)


# --------------------------------------------------------------------------------------
# Comparisons of two round tables
# --------------------------------------------------------------------------------------


def verdict(measure: str, mean: float, low: float, high: float,
            smallest: Mapping[str, float] = SMALLEST_EFFECT) -> str:
    """The decision rule of the module text for one difference and its interval."""
    size = smallest.get(measure)
    if size is None or np.isnan(low) or np.isnan(high):
        return ""
    if (low > 0 or high < 0) and abs(mean) >= size:
        return "change"
    if low > -size and high < size:
        return "no change"
    return "unresolved"


def participant_means(rounds: pd.DataFrame, measures: Sequence[str] = GAME_MEASURES) -> pd.DataFrame:
    """The mean of every measure over a participant's rounds."""
    return rounds.groupby(["env_class", "goal", "participant"])[list(measures)].mean().reset_index()


def _t_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95% t interval of the finite values."""
    values = values[~np.isnan(values)]
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    if n < 2:
        return mean, float("nan"), float("nan")
    half = float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def paired(first: pd.DataFrame, second: pd.DataFrame, rounds: Sequence[int] | None = None,
           measures: Sequence[str] = GAME_MEASURES, smallest: Mapping[str, float] = SMALLEST_EFFECT) -> pd.DataFrame:
    """`first` minus `second` (tables of `game_rounds`) on the rounds present in both
    (optionally only the 0-based round numbers in `rounds`), per measure: the two means, the
    mean paired difference over participants with its 95% t interval, the share of
    participants for whom `first` is higher, the counts, and the `verdict`."""
    a, b = first.set_index(GAME_KEY), second.set_index(GAME_KEY)
    shared = a.index.intersection(b.index)
    if rounds is not None:
        shared = shared[shared.get_level_values("round").isin(list(rounds))]
    out = []
    for m in measures:
        d = (a.loc[shared, m].astype(float) - b.loc[shared, m].astype(float)).dropna()
        people = d.groupby(["env_class", "goal", "participant"]).mean()
        mean, low, high = _t_interval(people.to_numpy())
        out.append({"measure": m, "first": float(a.loc[d.index, m].mean()) if len(d) else np.nan,
                    "second": float(b.loc[d.index, m].mean()) if len(d) else np.nan,
                    "difference": mean, "low": low, "high": high,
                    "first_higher": float((people > 0).mean()) if len(people) else np.nan,
                    "participants": int(len(people)), "rounds": int(len(d)),
                    "verdict": verdict(m, mean, low, high, smallest)})
    return pd.DataFrame(out)


def independent(first: pd.DataFrame, second: pd.DataFrame, measures: Sequence[str] = GAME_MEASURES,
                smallest: Mapping[str, float] = SMALLEST_EFFECT) -> pd.DataFrame:
    """`first` minus `second` for two independent groups of participants: the difference of
    the means of participant means, with a 95% Welch interval, and the verdict."""
    a, b = participant_means(first, measures), participant_means(second, measures)
    out = []
    for m in measures:
        x, y = a[m].dropna().to_numpy(), b[m].dropna().to_numpy()
        diff = float(x.mean() - y.mean())
        vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        se = np.sqrt(vx + vy)
        df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se > 0 else 1.0
        half = float(stats.t.ppf(0.975, df) * se)
        out.append({"measure": m, "first": float(x.mean()), "second": float(y.mean()), "difference": diff,
                    "low": diff - half, "high": diff + half, "participants_first": len(x),
                    "participants_second": len(y), "verdict": verdict(m, diff, diff - half, diff + half, smallest)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# Structured against shuffled landscapes: paired gaps with bootstrap intervals
# --------------------------------------------------------------------------------------


def bootstrap_interval(values: Sequence[float], n_boot: int = N_BOOT, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of per-participant values, resampling
    participants with a generator made from `seed`. `(nan, nan)` without values."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    resampled = values[np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))]
    low, high = np.quantile(resampled.mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def sign_flip_test(differences: Sequence[float], n_perm: int = N_PERM, seed: int = 0) -> float:
    """Two-sided paired permutation test of "the differences are symmetric around 0": the
    share of sign patterns whose sum is at least as extreme as the observed one. Exact (all
    patterns) up to `EXACT_LIMIT` patterns; otherwise `n_perm` drawn patterns and
    `(1 + hits) / (1 + n_perm)`."""
    d = np.asarray(differences, dtype=float)
    if len(d) == 0 or not np.isfinite(d).all():
        raise ValueError("the test needs at least one difference and only finite ones")
    slack = 1e-9 * max(float(np.abs(d).sum()), 1e-300)  # sums equal up to rounding count as equal

    def extreme(sums: np.ndarray) -> np.ndarray:
        return np.abs(sums) >= abs(d.sum()) - slack

    if 2 ** len(d) <= EXACT_LIMIT:
        sums = np.zeros(1)
        for value in d:
            sums = np.concatenate([sums + value, sums - value])
        return float(extreme(sums).mean())
    rng = np.random.default_rng(seed)
    hits, left = 0, n_perm
    while left:
        batch = min(left, max(1, 2_000_000 // len(d)))
        signs = rng.integers(0, 2, size=(batch, len(d)), dtype=np.int8) * 2 - 1
        hits += int(extreme(signs @ d).sum())
        left -= batch
    return (1 + hits) / (1 + n_perm)


def leave_one_out_range(values: Sequence[float]) -> tuple[float, float]:
    """Smallest and largest mean when each participant is left out in turn."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan")
    estimates = [float(np.mean(np.delete(values, i))) for i in range(len(values))]
    return min(estimates), max(estimates)


def paired_summary(differences: Sequence[float], n_boot: int = N_BOOT, n_perm: int = N_PERM,
                   seed: int = 0) -> dict[str, float]:
    """`n`, `mean`, 95% bootstrap interval (`low`, `high`), sign-flip p-value `p` and the
    leave-one-participant-out range of the mean of the finite differences."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n": 0, **{name: float("nan") for name in ("mean", "low", "high", "p", "loo_low", "loo_high")}}
    low, high = bootstrap_interval(d, n_boot, seed)
    loo_low, loo_high = leave_one_out_range(d)
    return {"n": len(d), "mean": float(d.mean()), "low": low, "high": high,
            "p": sign_flip_test(d, n_perm, seed), "loo_low": loo_low, "loo_high": loo_high}


def structure_gaps(pairs: pd.DataFrame, n_boot: int = N_BOOT, n_perm: int = N_PERM,
                   seed: int = 0) -> pd.DataFrame:
    """Per paired cell (`PAIR`) and measure of a table of per-participant pairs (columns
    `structured`, `shuffled`, `gap`): both means and `paired_summary` of the gaps."""
    rows = []
    measures = list(dict.fromkeys(pairs["measure"]))
    for key, own in pairs.groupby(PAIR, sort=True):
        for measure in measures:
            of_measure = own[(own["measure"] == measure) & np.isfinite(own["gap"])]
            summary = paired_summary(of_measure["gap"], n_boot, n_perm, seed)
            rows.append({**dict(zip(PAIR, key)), "measure": measure, "n": summary.pop("n"),
                         "structured": float(of_measure["structured"].mean()) if len(of_measure) else np.nan,
                         "shuffled": float(of_measure["shuffled"].mean()) if len(of_measure) else np.nan,
                         "gap": summary.pop("mean"), **summary})
    return pd.DataFrame(rows, columns=[*PAIR, "measure", "n", "structured", "shuffled", "gap", "low",
                                       "high", "p", "loo_low", "loo_high"])
