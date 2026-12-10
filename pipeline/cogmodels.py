"""The computational models of Wu et al. (2018), as the authors coded them.

The task: a grid of tiles, each with an unknown reward; nearby tiles have similar rewards. A
round starts with one tile revealed, then the participant clicks tiles (repeats allowed) and
sees a noisy reward for each click. A model of this behaviour assigns, before every click, a
probability to every tile. It has four parts:

    learner       what is believed about every tile, given the observations so far:
                  a mean and a variance per tile.
                  GP   Gaussian-process regression ("function learning"). Tiles close to an
                       observed tile are believed to be similar to it; how far this reaches is
                       the length-scale `lambda`. Generalises to tiles never clicked.
                  MT   Bayesian mean tracker ("option learning"). Every tile is learned on its
                       own; an observation says nothing about any other tile. Its parameter is
                       `error_sd`, the assumed noise of an observation.
    strategy      how belief becomes the value of clicking a tile:
                  ucb      mean + beta * sd   (upper confidence bound: uncertainty is a bonus)
                  exploit  mean
                  explore  sd
    localization  optional (a `*` in the model name): the value of a tile is multiplied by
                  1 / (Manhattan distance to the tile clicked last), with weight 1 for the
                  last tile itself. Models the strong tendency to click nearby.
    choice rule   P(tile) = softmax(value / tau); a small temperature `tau` means the tile with
                  the highest value is chosen almost surely.

That gives 12 models, {GP, MT} x {plain, localized} x {ucb, exploit, explore}, plus
`local-search`, whose value is the localization weight alone. All are in `MODELS`.

Fidelity. The models follow the authors' R code (`analysis2D/Models.R` and
`analysis2D/modelComparisonCV.R` of github.com/charleywu/gridsearch), not the paper's text,
because the code produced the published numbers. Every place where the code does something a
reader would not guess from the equations above is marked `Authors' code:` below. With the
authors' published parameters these functions reproduce the authors' published held-out
likelihoods (tests/test_cogmodels.py).

Conventions. A tile is a flat index into a grid of any `shape` (row-major, as
`numpy.ravel_multi_index`). A round is the sequence of tiles observed, start tile first, and
their rewards `z` on the scale 0..`reward_max`. Nothing here depends on the grid being 11 x 11
or two-dimensional: distances and the kernel are computed from the coordinates of the tiles.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import dtrsv

Shape = tuple[int, ...]

REWARD_MAX = 100.0  # rewards are on the scale 0..100
NOISE_VAR = 1e-4  # GP observation-noise variance on the normalised scale (sd 1 on 0..100)
SIGNAL_VAR = 1.0  # GP prior variance of the function (fixed by the authors)
MT_PRIOR_MEAN = 0.0  # mean tracker: prior mean of every tile (= 50 points)
MT_PRIOR_VAR = 5.0  # mean tracker: prior variance of every tile, normalised scale
VALUE_FLOOR = 1e-4  # values below 0 are replaced by this
VALUE_CAP = 100.0  # values above this are replaced by it
P_MIN, P_MAX = 1e-5, 0.99999  # choice probabilities are clamped to this range in the likelihood
PD_TOL = 1e-8  # eigenvalue tolerance of the positive-definiteness test
PINV_RTOL = float(np.sqrt(np.finfo(float).eps))  # relative cut-off of the pseudo-inverse


# --------------------------------------------------------------------------------------
# Grid geometry and reward scale
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _grid_coords(shape: Shape) -> np.ndarray:
    n_tiles = int(np.prod(shape))
    coords = np.stack(np.unravel_index(np.arange(n_tiles), shape), axis=1).astype(float)
    coords.setflags(write=False)
    return coords


def grid_coords(shape: Sequence[int]) -> np.ndarray:
    """Coordinates of every tile: array `[n_tiles, n_dims]`, row `t` = coordinates of flat
    index `t`. Read-only (shared between calls)."""
    return _grid_coords(tuple(int(n) for n in shape))


def normalise(z: np.ndarray | Sequence[float] | float, reward_max: float = REWARD_MAX) -> np.ndarray:
    """Rewards as the models see them: `(z - 50) / 100` for rewards on 0..100, so roughly
    -0.5..0.5 with the middle of the scale at 0.

    Authors' code: `dataMunging.R`, `z <- (z-50)/100`. All constants of the models (prior
    means of 0, noise variance 1e-4, prior variance 5, the clamps on values) are on this scale.
    """
    return (np.asarray(z, dtype=float) - reward_max / 2.0) / reward_max


def inverse_manhattan(shape: Sequence[int], previous: int | np.ndarray) -> np.ndarray:
    """Localization weights: for each tile, 1 / (Manhattan distance to the tile `previous`),
    and 1 for `previous` itself. A diagonal neighbour is at distance 2 and gets weight 1/2.

    `previous` may be one tile (result `[n_tiles]`) or an array of tiles (result
    `[len(previous), n_tiles]`).

    Authors' code: `Block_distance.r`, `dist[dist==0] <- 1; dist <- dist^-1`.
    """
    coords = grid_coords(shape)
    prev = np.atleast_1d(np.asarray(previous, dtype=int))
    dist = np.abs(coords[None, :, :] - coords[prev][:, None, :]).sum(axis=-1)
    weights = 1.0 / np.where(dist == 0, 1.0, dist)
    return weights[0] if np.ndim(previous) == 0 else weights


# --------------------------------------------------------------------------------------
# Learner 1: Gaussian-process regression
# --------------------------------------------------------------------------------------


def rbf_kernel(a: np.ndarray, b: np.ndarray, lam: float) -> np.ndarray:
    """Radial basis function kernel between two sets of points `[n, d]` and `[m, d]`:
    `k(x, x') = exp(-|x - x'|^2 / (2 lam^2))`, with |.| the Euclidean distance in any number
    of dimensions. Tiles at distance `lam` have prior correlation 0.61.

    Authors' code: `Models.R`, `rbf`, called with the same length-scale on every axis and
    signal variance 1. (The paper's main text prints the exponent without the 2 and the
    square; the code and the supplement use this form.)
    """
    sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
    return SIGNAL_VAR * np.exp(-0.5 * sq / lam**2)


def _is_positive_definite(k: np.ndarray) -> bool:
    """Authors' code: `matrixcalc::is.positive.definite` with its default tolerance: the
    eigenvalues with absolute value below 1e-8 are set to 0, and the matrix is positive
    definite if all eigenvalues are then above 0."""
    return bool(np.linalg.eigvalsh(k)[0] >= PD_TOL)


def _authors_inverse(k: np.ndarray) -> np.ndarray:
    """Inverse of the kernel matrix as the authors compute it (`Models.R`, `gpr`).

    Authors' code: if the matrix passes the positive-definiteness test, it is inverted through
    its Cholesky factor (`cov.inverse.chol`: with K = R'R, K^-1 = R^-1 R'^-1). Otherwise a
    pseudo-inverse from the singular value decomposition is used, which drops singular values
    below sqrt(machine epsilon) times the largest (`cov.inverse.svd`). Because the noise
    variance 1e-4 is added to the diagonal, the smallest eigenvalue is at least 1e-4 and the
    second branch is not reached in exact arithmetic; it is kept for fidelity.
    """
    if _is_positive_definite(k):
        r_inv = solve_triangular(cholesky(k, lower=False), np.eye(len(k)), lower=False)
        return r_inv @ r_inv.T
    u, s, vt = np.linalg.svd(k)
    keep = s > PINV_RTOL * s[0]
    return (vt[keep].T / s[keep]) @ u[:, keep].T


def gp_posterior(shape: Sequence[int], tiles: np.ndarray | Sequence[int],
                 y: np.ndarray | Sequence[float], lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and variance of the reward of every tile after the observations
    `(tiles, y)`; `y` normalised. Returns two arrays `[n_tiles]`.

    Standard GP regression with prior mean 0 (see `rbf_kernel`, `NOISE_VAR`):

        K    = k(X, X) + noise * I              X: coordinates of the observed tiles
        mean = k(x*, X) K^-1 y
        var  = k(x*, x*) + noise - k(x*, X) K^-1 k(X, x*)

    A tile observed several times appears several times in X.

    This is the direct transcription of the authors' `gpr`, with one matrix inversion per
    call. `gp_posteriors` computes the same for all prefixes of a round at once and is what
    both the likelihood and the simulation of a model use.

    Authors' code, special cases:
    - The predictive variance includes the noise variance: their kernel function adds it
      whenever its two arguments are identical, which is true for k(x*, x*).
    - Single observation: for the same reason, with one observation the cross-covariance
      between the observed tile and itself also gets the noise variance added (the two
      arguments are then identical one-row matrices). The observed tile then has posterior
      mean exactly y and variance exactly 0 instead of y / (1 + 1e-4) and about 1e-4.
    - A negative variance (rounding error) is replaced by its absolute value.
    - The inverse is computed as in `_authors_inverse`.
    """
    coords = grid_coords(shape)
    tiles = np.asarray(tiles, dtype=int)
    y = np.asarray(y, dtype=float)
    x = coords[tiles]
    k_inv = _authors_inverse(rbf_kernel(x, x, lam) + NOISE_VAR * np.eye(len(x)))
    k_star = rbf_kernel(coords, x, lam)  # [n_tiles, n_obs]
    if len(tiles) == 1:
        k_star[tiles[0], 0] += NOISE_VAR  # the single-observation case
    mean = k_star @ (k_inv @ y)
    var = (SIGNAL_VAR + NOISE_VAR) - np.einsum("ij,jk,ik->i", k_star, k_inv, k_star)
    return mean, np.abs(var)


def gp_posteriors(shape: Sequence[int], tiles: np.ndarray | Sequence[int],
                  y: np.ndarray | Sequence[float], lam: float,
                  fast: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Posterior after each prefix of the observations: arrays `[n_obs, n_tiles]` whose row
    `i` is the belief after observations `0..i`, equal to
    `gp_posterior(shape, tiles[:i + 1], y[:i + 1], lam)` up to rounding error.

    `fast=False` calls `gp_posterior` once per prefix (one matrix inversion each). The fast
    path shares the work between prefixes: with K = L L' (Cholesky, L lower triangular) the
    factor of the first i observations is the top-left block of L, so with V = L^-1 k(X, x*)
    and a = L^-1 y

        mean after i observations = sum_{j <= i} V_j a_j
        var  after i observations = k(x*, x*) + noise - sum_{j <= i} V_j^2

    which are cumulative sums over the rows of V. The two paths agree to rounding error
    (tested); the fast one is used for fitting and for simulation.

    Row `i` does not depend on what was observed later. Row `i` of L, V and a is computed here
    from the rows above it and observation `i` only, by the same operations whether or not
    more observations follow. The belief after i observations is therefore the same
    floating-point number when a model is fitted to a finished round as when it plays the
    round and has seen only these observations. (A library Cholesky routine does not have
    this property: it may order its operations by the size of the whole matrix.) It matters
    because `tile_values` has a jump at 0, where a difference in the last digit of a mean
    becomes a difference of 1e-4 in a value.

    If the kernel matrix fails the authors' positive-definiteness test, the slow path is used,
    since only it contains their pseudo-inverse. The noise variance on the diagonal keeps the
    smallest eigenvalue of the matrix, and of each of its leading blocks, at 1e-4 or more, far
    from the test's threshold of 1e-8, so this does not happen for a kernel matrix.
    """
    coords = grid_coords(shape)
    tiles = np.asarray(tiles, dtype=int)
    y = np.asarray(y, dtype=float)
    n = len(tiles)
    x = coords[tiles]
    k = rbf_kernel(x, x, lam) + NOISE_VAR * np.eye(n)
    if not fast or not _is_positive_definite(k):
        rows = [gp_posterior(shape, tiles[: i + 1], y[: i + 1], lam) for i in range(n)]
        return np.stack([m for m, _ in rows]), np.stack([v for _, v in rows])
    k_star = rbf_kernel(x, coords, lam)  # [n_obs, n_tiles]
    chol = np.zeros((n, n))  # L, filled row by row
    v = np.empty_like(k_star)
    a = np.empty(n)
    for i in range(n):
        # Row i of L solves L[:i, :i] l = K[:i, i]; its diagonal entry is the square root of
        # what remains of K[i, i]. Rows i of V and a follow by forward substitution.
        row = dtrsv(chol[:i, :i], k[:i, i], lower=1) if i else np.empty(0)
        diagonal = np.sqrt(k[i, i] - row @ row)
        chol[i, :i], chol[i, i] = row, diagonal
        v[i] = (k_star[i] - row @ v[:i]) / diagonal
        a[i] = (y[i] - row @ a[:i]) / diagonal
    mean = np.cumsum(v * a[:, None], axis=0)
    var = np.abs((SIGNAL_VAR + NOISE_VAR) - np.cumsum(v**2, axis=0))
    # The single-observation case of the authors' code (see `gp_posterior`).
    mean[0, tiles[0]] = y[0]
    var[0, tiles[0]] = 0.0
    return mean, var


# --------------------------------------------------------------------------------------
# Learner 2: Bayesian mean tracker
# --------------------------------------------------------------------------------------


def mt_posteriors(shape: Sequence[int], tiles: np.ndarray | Sequence[int],
                  y: np.ndarray | Sequence[float], error_sd: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean tracker's belief after each prefix of the observations: mean and variance,
    arrays `[n_obs, n_tiles]`; `y` normalised.

    Every tile starts at mean 0 and variance 5. An observation `y` of tile `j` updates that
    tile only:

        gain  = var_j / (var_j + error_sd^2)
        mean_j <- mean_j + gain * (y - mean_j)
        var_j  <- var_j * (1 - gain)

    Authors' code: `Models.R`, `bayesianMeanTracker`. The fitted parameter is squared in the
    gain, so it is the standard deviation of the observation error. Prior mean 0 and prior
    variance 5 are on the normalised scale (the paper's supplement states other values; the
    code's values produced the published fits). There is no drift: tiles that are not
    observed keep their belief.
    """
    tiles = np.asarray(tiles, dtype=int)
    y = np.asarray(y, dtype=float)
    n_tiles = int(np.prod(shape))
    m = np.full(n_tiles, MT_PRIOR_MEAN)
    v = np.full(n_tiles, MT_PRIOR_VAR)
    mean = np.empty((len(tiles), n_tiles))
    var = np.empty((len(tiles), n_tiles))
    for i, j in enumerate(tiles):
        gain = v[j] / (v[j] + error_sd**2)
        m[j] += gain * (y[i] - m[j])
        v[j] *= 1.0 - gain
        mean[i], var[i] = m, v
    return mean, var


# --------------------------------------------------------------------------------------
# Sampling strategies and the choice rule
# --------------------------------------------------------------------------------------


def tile_values(strategy: str, mean: np.ndarray, var: np.ndarray, beta: float = 0.0,
                value_cap: float = VALUE_CAP) -> np.ndarray:
    """Value of every tile under a sampling strategy, from the learner's mean and variance:
    `ucb` mean + beta * sd, `exploit` mean, `explore` sd.

    Authors' code (`Models.R`, `ucb`, `greedyMean`, `greedyVar`): afterwards every value below
    0 is set to 1e-4 and every value above 100 to 100. Because rewards are centred on 0, the
    first clamp makes all tiles that look worse than the middle of the reward scale equally
    (un)attractive. It is applied before localization, so the localization weight always
    multiplies a positive number. The upper clamp matters only for the mean tracker with a
    large beta (an unobserved tile has sd sqrt(5)).

    The first clamp is a jump at 0: a value of -1e-17 becomes 1e-4 and a value of +1e-17
    stays. Under `exploit` a tile whose mean is 0 in exact arithmetic (for instance one at
    equal distance from a reward of 40 and a reward of 60) is computed as rounding noise of
    either sign, in the authors' code as here, and gets one of the two values. The difference
    is visible only when all values are near 0 and tau is near its lower bound (up to 0.015
    in the log-probability of a round at tau = exp(-5)). The rule is kept as the authors
    coded it; no tolerance around 0 is added, because true means of every small size and
    either sign occur (the kernel's tail far from all observations) and a tolerance would
    change the rule for them. What is guaranteed instead is that fitting and simulation
    compute the same number (`gp_posteriors`), so a model is fitted with exactly the choice
    rule it was simulated with.
    """
    sd = np.sqrt(var)
    if strategy == "ucb":
        values = mean + beta * sd
    elif strategy == "exploit":
        values = np.array(mean, dtype=float)
    elif strategy == "explore":
        values = sd
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    values[values < 0] = VALUE_FLOOR
    values[values > value_cap] = value_cap
    return values


def softmax(values: np.ndarray, tau: float) -> np.ndarray:
    """Choice probabilities `exp(v / tau) / sum exp(v / tau)` along the last axis.

    Authors' code: the maximum is subtracted first to avoid overflow, which does not change
    the result. Tiles far below the maximum get probability exactly 0 when `exp` underflows.
    """
    scaled = (values - values.max(axis=-1, keepdims=True)) / tau
    p = np.exp(scaled)
    return p / p.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------------------
# The models
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """One model: a learner, a sampling strategy and whether values are localized.

    `learner` is "gp", "mt" or None (no learning: `local-search`); `strategy` is "ucb",
    "exploit", "explore" or None. `param_names` lists the free parameters in the authors'
    order: the learner's parameter, then beta (UCB only), then tau. All are positive.
    """

    name: str
    learner: str | None
    strategy: str | None
    localized: bool

    @property
    def param_names(self) -> tuple[str, ...]:
        names: list[str] = []
        if self.learner == "gp":
            names.append("lambda")
        elif self.learner == "mt":
            names.append("error_sd")
        if self.strategy == "ucb":
            names.append("beta")
        names.append("tau")
        return tuple(names)

    def check(self, params: Mapping[str, float]) -> None:
        """Raise if a parameter is missing or not positive."""
        for name in self.param_names:
            if name not in params:
                raise KeyError(f"model {self.name} needs parameter {name!r}")
            if not params[name] > 0:
                raise ValueError(f"parameter {name!r} of model {self.name} must be positive")


def _learning_model(learner: str, localized: bool, strategy: str) -> ModelSpec:
    label = {"gp": "GP", "mt": "MT"}[learner] + ("*" if localized else "")
    return ModelSpec(f"{label}-{strategy}", learner, strategy, localized)


MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        *[_learning_model(learner, localized, strategy)
          for learner in ("gp", "mt")
          for localized in (False, True)
          for strategy in ("ucb", "exploit", "explore")],
        ModelSpec("local-search", None, None, True),
    ]
}
"""Models by name: `GP-ucb`, `GP-exploit`, `GP-explore`, `GP*-ucb`, ..., `MT-ucb`, ...,
`MT*-explore` (`*` = localized) and `local-search`."""


def get_model(model: str | ModelSpec) -> ModelSpec:
    """A `ModelSpec` from its name (or the spec itself)."""
    if isinstance(model, ModelSpec):
        return model
    if model not in MODELS:
        raise KeyError(f"unknown model {model!r}; available: {', '.join(MODELS)}")
    return MODELS[model]


def _values_after_each_observation(spec: ModelSpec, params: Mapping[str, float], shape: Shape,
                                   tiles: np.ndarray, y: np.ndarray, fast: bool,
                                   value_cap: float) -> np.ndarray:
    """Tile values `[n_obs, n_tiles]`: row `i` is the value of every tile after observations
    `0..i`, i.e. what the next choice is made from."""
    if spec.learner is None:
        # Local search: the value is the localization weight itself.
        return inverse_manhattan(shape, tiles)
    if spec.learner == "gp":
        mean, var = gp_posteriors(shape, tiles, y, params["lambda"], fast=fast)
    else:
        mean, var = mt_posteriors(shape, tiles, y, params["error_sd"])
    values = tile_values(spec.strategy, mean, var, params.get("beta", 0.0), value_cap)
    if spec.localized:
        # Authors' code: the weight belongs to the most recent observation and multiplies the
        # values after their clamp (`modelComparisonCV.R`, `utilityVec * IMD$mu`).
        values = values * inverse_manhattan(shape, tiles)
    return values


def round_choice_probabilities(model: str | ModelSpec, params: Mapping[str, float],
                               shape: Sequence[int], tiles: np.ndarray | Sequence[int],
                               z: np.ndarray | Sequence[float], *, fast: bool = True,
                               reward_max: float = REWARD_MAX,
                               value_cap: float = VALUE_CAP) -> np.ndarray:
    """The model's choice probabilities before each choice of a round.

    `tiles` are the tiles observed in the round in order, the start tile first, and `z` their
    rewards on the scale 0..`reward_max`. Returns `[len(tiles) - 1, n_tiles]`: row `i - 1` is
    the distribution over tiles for choice `i`, computed from observations `0..i-1`. The last
    reward of the round is not used, since no choice follows it. Rows sum to 1 (the
    likelihood's clamp is not applied here).
    """
    spec = get_model(model)
    spec.check(params)
    shape = tuple(int(n) for n in shape)
    tiles = np.asarray(tiles, dtype=int)
    y = normalise(z, reward_max)
    if len(tiles) != len(y):
        raise ValueError("tiles and z must have the same length")
    if len(tiles) < 2:
        return np.empty((0, int(np.prod(shape))))
    values = _values_after_each_observation(spec, params, shape, tiles[:-1], y[:-1], fast, value_cap)
    return softmax(values, params["tau"])


def round_log_probs(model: str | ModelSpec, params: Mapping[str, float], shape: Sequence[int],
                    tiles: np.ndarray | Sequence[int], z: np.ndarray | Sequence[float], *,
                    fast: bool = True, reward_max: float = REWARD_MAX,
                    value_cap: float = VALUE_CAP) -> np.ndarray:
    """Log-probability of each choice of a round given the choices before it.

    Arguments as in `round_choice_probabilities`. Returns `[len(tiles) - 1]`: entry `i - 1` is
    `log P(tiles[i] | tiles[:i], z[:i])` for the choices `i = 1..n`; the start tile (index 0)
    is not a choice. `fast=False` uses the direct transcription of the authors' GP.

    Authors' code (`modelComparisonCV.R`, `modelFit`): the probability of the chosen tile is
    clamped to [1e-5, 0.99999] before the logarithm, without renormalising. One choice can
    therefore cost at most 11.51 nats and at least 1e-5.
    """
    tiles = np.asarray(tiles, dtype=int)
    p = round_choice_probabilities(model, params, shape, tiles, z, fast=fast,
                                   reward_max=reward_max, value_cap=value_cap)
    chosen = p[np.arange(len(tiles) - 1), tiles[1:]]
    return np.log(np.clip(chosen, P_MIN, P_MAX))


def round_nll(model: str | ModelSpec, params: Mapping[str, float], shape: Sequence[int],
              tiles: np.ndarray | Sequence[int], z: np.ndarray | Sequence[float], *,
              fast: bool = True, reward_max: float = REWARD_MAX,
              value_cap: float = VALUE_CAP) -> float:
    """Negative log-likelihood of a round: minus the sum of `round_log_probs`."""
    return float(-round_log_probs(model, params, shape, tiles, z, fast=fast,
                                  reward_max=reward_max, value_cap=value_cap).sum())


def next_choice_probabilities(model: str | ModelSpec, params: Mapping[str, float],
                              shape: Sequence[int], tiles: np.ndarray | Sequence[int],
                              z: np.ndarray | Sequence[float], *,
                              reward_max: float = REWARD_MAX,
                              value_cap: float = VALUE_CAP) -> np.ndarray:
    """Probability of every tile being chosen next, `[n_tiles]`, summing to 1.

    `tiles` and `z` are all observations of the round so far (start tile first, at least one),
    all of which are used. This is the distribution to sample from when a model plays the
    task. It is the row that `round_choice_probabilities` computes for this choice once the
    round is finished, from the same beliefs and tile values to the last bit: both take them
    from `gp_posteriors` (or `mt_posteriors`), whose result after an observation does not
    depend on later ones. The probabilities can differ in their last digit only.
    """
    spec = get_model(model)
    spec.check(params)
    shape = tuple(int(n) for n in shape)
    tiles = np.asarray(tiles, dtype=int)
    y = normalise(z, reward_max)
    if len(tiles) == 0 or len(tiles) != len(y):
        raise ValueError("need at least the start tile, and one reward per tile")
    weights = inverse_manhattan(shape, int(tiles[-1]))
    if spec.learner is None:
        return softmax(weights, params["tau"])
    if spec.learner == "gp":
        mean, var = gp_posteriors(shape, tiles, y, params["lambda"])
    else:
        mean, var = mt_posteriors(shape, tiles, y, params["error_sd"])
    values = tile_values(spec.strategy, mean[-1], var[-1], params.get("beta", 0.0), value_cap)
    if spec.localized:
        values = values * weights
    return softmax(values, params["tau"])
