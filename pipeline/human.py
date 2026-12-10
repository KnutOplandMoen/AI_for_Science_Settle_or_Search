"""Human data of Experiment 2 of Wu et al. (2018) and the authors' published model fits.

Wu, Schulz, Speekenbrink, Nelson & Meder (2018), "Generalization guides human exploration in
vast decision spaces", Nature Human Behaviour 2, 915-924. The files under `data/wu2018/` come
from the authors' repository (github.com/charleywu/gridsearch, MIT licence, see the LICENSE
file there).

The experiment
--------------
80 participants each searched 8 grids of 11 x 11 tiles. A round starts with one tile revealed
for free and then allows 20 or 40 clicks (the horizon); horizons alternate over rounds and the
starting horizon differs between participants. A click on a tile returns a noisy reward.
Participants were in one of two classes of landscape (`rough`, `smooth`) and had one of two
goals (`accumulation`: collect as many points as possible; `maximization`: find the largest
reward). There is no practice round and the authors excluded nobody, so all 8 rounds of all
80 participants are analysed.

Tile index (how the authors' x and y map to it)
-----------------------------------------------
The raw data stores each observation as `x` and `y`, both 0..10. In the experiment's code `x`
is the **row counted from the top** and `y` is the **column counted from the left**, and in the
landscape files `x1` is that row and `x2` that column. Here a tile is one flat index in
row-major order,

    tile = 11 * x + y        (= numpy.ravel_multi_index((x, y), (11, 11)))

so `numpy.unravel_index(tile, (11, 11))` gives back `(x, y)` = (row, column), and
`load_environments()[cls][env_id].ravel()[tile]` is the noise-free value of that tile. The
test suite checks this orientation against the recorded rewards. (The authors' R code numbers
tiles differently, `x + 11 * y + 1`; that numbering appears nowhere in this pipeline.)

Rewards
-------
`z` is the reward on the 0-100 scale: `round(100 * landscape + N(0, 1))`, which can fall
slightly outside 0..100 (observed range -2..103). The authors' models and their behavioural
figures use `z`. The participant never saw `z` but a rescaled value, here `shown`:
`max(round(z / 100 * scale + 5), 0)` with half-up rounding, where `scale` is an integer in
60..80 drawn per round. The free start tile is click 0 of a round and has a `z` like any click.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import task

ROOT = Path(__file__).resolve().parent.parent
WU_DIR = ROOT / "data" / "wu2018"
WU_DATA = WU_DIR / "experimentData2D.csv"
WU_ENVIRONMENTS = {"rough": WU_DIR / "environments" / "kernel1_rough.json",
                   "smooth": WU_DIR / "environments" / "kernel2_smooth.json"}
WU_FITS = WU_DIR / "published_fits"

WU_SHAPE: tuple[int, int] = (11, 11)
WU_REWARD_MAX = 100.0
N_PARTICIPANTS = 80
N_ROUNDS = 8

ENV_CLASSES = ("rough", "smooth")  # raw column `kernel`: 0, 1 (length-scale 1, 2)
GOALS = ("accumulation", "maximization")  # raw column `scenario`: 0, 1

TRIAL_COLUMNS = ["participant", "env_class", "goal", "round", "horizon", "click", "tile",
                 "shape", "z", "shown", "env_id", "scale"]

# Names of the published models in this pipeline, keyed by the authors' (kernel, acq) labels in
# `paramEstimates.csv`. Kernel: RBF = Gaussian process ("function learning"), BMT = Bayesian
# mean tracker ("option learning"), a leading L = localized. Acq: UCB, GM = greedy mean (pure
# exploitation), GV = greedy variance (pure exploration).
PUBLISHED_MODEL_NAMES: dict[tuple[str, str], str] = {
    ("RBF", "UCB"): "GP-ucb", ("RBF", "GM"): "GP-exploit", ("RBF", "GV"): "GP-explore",
    ("LRBF", "UCB"): "GP*-ucb", ("LRBF", "GM"): "GP*-exploit", ("LRBF", "GV"): "GP*-explore",
    ("BMT", "UCB"): "MT-ucb", ("BMT", "GM"): "MT-exploit", ("BMT", "GV"): "MT-explore",
    ("LBMT", "UCB"): "MT*-ucb", ("LBMT", "GM"): "MT*-exploit", ("LBMT", "GV"): "MT*-explore",
    ("LocalSearch", ""): "local-search",
}


def shape_text(shape: tuple[int, ...]) -> str:
    """A grid shape as stored in the `shape` column of a trial table: `(11, 11)` -> `"11x11"`."""
    return "x".join(str(int(n)) for n in shape)


def parse_shape(text: str) -> tuple[int, ...]:
    """Inverse of `shape_text`."""
    return tuple(int(n) for n in str(text).split("x"))


def round_half_up(x: np.ndarray | float) -> np.ndarray:
    """Rounding as JavaScript's `Math.round` does it (halves go up), which the experiment used.
    `numpy.round` rounds halves to the nearest even number and would differ on some values."""
    return np.floor(np.asarray(x, dtype=float) + 0.5)


def shown_value(z: np.ndarray | float, scale: np.ndarray | float,
                reward_max: float = WU_REWARD_MAX) -> np.ndarray:
    """The number a participant saw for the reward `z` in a round with the given `scale`."""
    return np.maximum(round_half_up(np.asarray(z, dtype=float) / reward_max * scale + 5.0), 0.0)


@lru_cache(maxsize=1)
def _raw() -> pd.DataFrame:
    """The raw file: one row per participant, in the authors' order.

    Columns: `scenario` (goal, 0/1), `kernel` (class, 0/1), `horizon` (0: rounds have 20, 40,
    20, ... clicks; 1: 40, 20, 40, ...), `scale` (JSON list, one integer per round), `envOrder`
    (JSON list, the landscape of each round as an index 0..19 into the class's file) and
    `searchHistory` (JSON with `xcollect`, `ycollect`, `zcollect`, `zcollectScaled`; each is a
    list of 8 lists of length horizon + 1, entry 0 being the start tile). There is no
    participant id; the authors use the row number 1..80, and so do their result files.
    """
    return pd.read_csv(WU_DATA)


@lru_cache(maxsize=1)
def _trials() -> pd.DataFrame:
    rows: list[tuple] = []
    shape = shape_text(WU_SHAPE)
    for participant, rec in enumerate(_raw().itertuples(index=False), start=1):
        history = json.loads(rec.searchHistory)
        scales = json.loads(rec.scale)
        env_ids = json.loads(rec.envOrder)
        env_class = ENV_CLASSES[int(rec.kernel)]
        goal = GOALS[int(rec.scenario)]
        for r in range(N_ROUNDS):
            xs, ys = history["xcollect"][r], history["ycollect"][r]
            zs, shown = history["zcollect"][r], history["zcollectScaled"][r]
            horizon = len(xs) - 1  # the start tile is not a click
            for click, (x, y, z, s) in enumerate(zip(xs, ys, zs, shown, strict=True)):
                tile = int(x) * WU_SHAPE[1] + int(y)  # x = row from the top, y = column
                rows.append((participant, env_class, goal, r, horizon, click, tile, shape,
                             int(z), int(s), int(env_ids[r]), int(scales[r])))
    return pd.DataFrame(rows, columns=TRIAL_COLUMNS)


def load_wu2018() -> pd.DataFrame:
    """Trial table of the 80 participants: one row per observation, 19,840 rows.

    Columns:
        participant  1..80, the row number in the raw file (the id in the published fits)
        env_class    "rough" (length-scale 1) or "smooth" (length-scale 2)
        goal         "accumulation" or "maximization"
        round        0..7, in the order played
        horizon      number of clicks of the round, 20 or 40 (the raw file stores the order of
                     horizons per participant; here it is the count of recorded clicks)
        click        0 = the start tile revealed for free, 1..horizon = the participant's clicks
        tile         flat row-major index on the 11 x 11 grid, `11 * x + y` (module docstring)
        shape        "11x11" (see `parse_shape`)
        z            reward on the 0-100 scale; what the models are fitted to
        shown        the rescaled value displayed to the participant (recorded in the raw data
                     and equal to `shown_value(z, scale)` in every row)
        env_id       landscape of the round, 0..19 within the participant's class
        scale        the round's display scale, an integer in 60..80

    Sorted by participant, round, click. A copy is returned; changing it is safe.
    """
    return _trials().copy()


def participant_rounds() -> pd.DataFrame:
    """One row per participant and round (640 rows): `participant`, `env_class`, `goal`,
    `round`, `horizon`, `horizon_index`, `env_id`, `scale`, `start_tile`, `shape`.

    `horizon_index` (0..3) counts the rounds of the same horizon in the order played; it is
    the number the cross-validation folds refer to (see `published_fits`).
    """
    t = _trials()
    start = t[t["click"] == 0]
    out = start[["participant", "env_class", "goal", "round", "horizon", "env_id", "scale",
                 "shape"]].copy()
    out["start_tile"] = start["tile"].to_numpy()
    out["horizon_index"] = out.groupby(["participant", "horizon"]).cumcount()
    cols = ["participant", "env_class", "goal", "round", "horizon", "horizon_index", "env_id",
            "scale", "start_tile", "shape"]
    return out[cols].reset_index(drop=True)


@lru_cache(maxsize=1)
def _environments() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for env_class, path in WU_ENVIRONMENTS.items():
        with open(path) as fh:
            raw = json.load(fh)
        envs = np.full((len(raw), *WU_SHAPE), np.nan)
        for e, cells in raw.items():
            for cell in cells.values():
                envs[int(e), int(cell["x1"]), int(cell["x2"])] = cell["y"]  # x1 = row, x2 = column
        if np.isnan(envs).any():
            raise ValueError(f"{path} does not cover the whole grid")
        out[env_class] = envs
    return out


def load_environments() -> dict[str, np.ndarray]:
    """The landscapes the participants searched: `{"rough": a, "smooth": b}`, each an array of
    shape `(20, 11, 11)` with values in [0, 1] (every landscape has minimum 0 and maximum 1).

    `a[env_id, x, y]` is the noise-free value of the tile in row `x`, column `y`, so
    `a[env_id].ravel()[tile]` matches the `tile` and `env_id` columns of `load_wu2018()`; the
    expected reward of that tile is 100 times this value. Each class has 20 landscapes; a
    participant met 8 of them in the rounds and 4 others as fully revealed examples in the
    instructions.
    """
    return {k: v.copy() for k, v in _environments().items()}


def human_plan(participant: int) -> task.ParticipantPlan:
    """The rounds one participant (1..80) played, as a plan an agent can play again: the
    authors' landscapes in the participant's order, with the participant's start tiles,
    display scales and horizons.

    The plan belongs to the task `task.WU2018` and carries the participant's class and number,
    the number also as `human_participant`, which marks the plan as a human's recorded rounds.
    Two things are not the participant's own. The payoff noise is new: it comes from the
    task's seeding scheme under the key `("human", participant)`, since the raw data holds the
    noisy payoffs of the clicked tiles only. And the plan has no example grids: the raw data
    records the 8 landscapes played but not which 4 of the other 12 were shown with the
    instructions, so they cannot be recovered.
    """
    rounds = participant_rounds()
    rows = rounds[rounds["participant"] == int(participant)].sort_values("round")
    if rows.empty:
        raise KeyError(f"no participant {participant}; participants are 1..{N_PARTICIPANTS}")
    env_class = rows["env_class"].iloc[0]
    landscapes = _environments()[env_class]
    given = [task.GivenRound(env_id=int(r.env_id), landscape=landscapes[int(r.env_id)].copy(),
                             scale=int(r.scale), start=int(r.start_tile), horizon=int(r.horizon))
             for r in rows.itertuples(index=False)]
    return task.plan_from_rounds(task.WU2018, env_class, int(participant), given,
                                 noise_key=("human", int(participant)),
                                 human_participant=int(participant))


@lru_cache(maxsize=1)
def _published_fits() -> pd.DataFrame:
    """The table of `published_fits`, read and merged once per process."""
    raw = pd.read_csv(WU_FITS / "paramEstimates.csv", index_col=0)
    acq = raw["acq"].fillna("")
    out = pd.DataFrame({
        "participant": raw["participant"].astype(int),
        "env_class": raw["environment"].str.lower(),
        "goal": raw["reward"].map({"Cumulative": "accumulation", "Best": "maximization"}),
        "model": [PUBLISHED_MODEL_NAMES.get(key) for key in zip(raw["kernel"], acq)],
        "kernel": raw["kernel"],
        "acq": acq,
        "horizon": raw["horizon"].astype(int),
        "fold": raw["leaveoutindex"].astype(int),
        "lambda": raw["lambda"],
        "error_sd": raw["kError"],
        "beta": raw["beta"],
        "tau": raw["tau"],
        "nll": raw["roundnLL"],
        "participant_nll": raw["nLL"],
        "r2": raw["R2"],
    })
    rounds = participant_rounds()[["participant", "horizon", "horizon_index", "round"]].copy()
    rounds["fold"] = rounds.pop("horizon_index") + 1
    out = out.merge(rounds, on=["participant", "horizon", "fold"], how="left", validate="m:1")
    cols = ["participant", "env_class", "goal", "model", "kernel", "acq", "horizon", "fold",
            "round", "lambda", "error_sd", "beta", "tau", "nll", "participant_nll", "r2"]
    return out[cols]


def published_fits() -> pd.DataFrame:
    """The authors' cross-validated fits: one row per participant, model and fold
    (27 models x 80 participants x 8 folds = 17,280 rows), from
    `data/wu2018/published_fits/paramEstimates.csv`.

    The authors fitted every model per participant by leave-one-round-out cross-validation
    **within horizon**: the 4 rounds with 20 clicks form one set of 4 folds, the 4 rounds with
    40 clicks another. A fold's parameters are estimated on 3 rounds and evaluated on the
    fourth, giving 8 parameter sets and 8 held-out negative log-likelihoods per participant.

    Columns:
        participant      1..80
        env_class, goal  as in `load_wu2018()` (raw: `environment` Rough/Smooth, `reward`
                         Cumulative/Best)
        model            name of the model in `pipeline.cogmodels.MODELS`, or None for the 14
                         published models that are not implemented here
        kernel, acq      the authors' labels: kernel in RBF, LRBF, BMT, LBMT (GP, localized
                         GP, mean tracker, localized mean tracker), LocalSearch, WSLS, LWSLS;
                         acq in UCB, GM (exploit), GV (explore), EXI, POI, PMU, or "" for the
                         three heuristics
        horizon          20 or 40: the horizon of the fold's rounds
        fold             1..4 (raw: `leaveoutindex`): the held-out round is the fold-th round
                         with this horizon in the order played
        round            that held-out round, 0..7, as in `load_wu2018()`
        lambda           GP length-scale (NaN for other models)
        error_sd         mean tracker's error standard deviation (raw: `kError`)
        beta             exploration bonus of UCB
        tau              softmax temperature
        nll              held-out negative log-likelihood of the fold's round, natural log
                         (raw: `roundnLL`); 20 or 40 choices
        participant_nll  sum of `nll` over the participant's 8 folds (raw: `nLL`)
        r2               `1 - participant_nll / (240 ln 121)` (raw: `R2`)

    Parameters are on the natural scale; the authors optimised their logarithms within
    [-5, 5], so values of 0.0067 or 148.4 are estimates at a bound.

    The authors' repository has further files that repeat this information (per-model
    parameter files and a per-participant summary); they are not needed here and not included.

    A copy is returned; changing it is safe.
    """
    return _published_fits().copy()
