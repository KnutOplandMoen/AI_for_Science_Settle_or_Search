"""Belief maps for the choice models of the deadline arms (slow step).

The stated forecasts of a board (point forecast and the two gaps to the 80% interval, over
the probed tiles and the four asks) are reconstructed over the whole grid by a Gaussian
process: per outcome a population intercept and a shift for revealed tiles, a board effect,
a spatial effect with Matern 3/2 covariance, an effect shared by the replies of one call and
residual noise. The hyperparameters are fitted on the pooled deadlines of each model in five
donor folds (the 41 people in a fixed random order, seed 512), so that the choice models in
`preferences` can validate on held-out people. All coordinates are in grid steps. Writes
`results/beliefs/surfaces/parameters.csv`.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from pipeline import human

from .common import MODELS, RESULTS, write_csv

BELIEFS = RESULTS / "beliefs"
SURFACES = BELIEFS / "surfaces"
INPUTS = ["model", "state", "participant", "round", "group", "clicks_left", "ask", "tile",
          "estimate", "low", "high", "range_valid"]
OUTCOMES = ("point", "lower_gap", "upper_gap")


@dataclass
class Board:
    state: str
    person: int
    tiles: np.ndarray          # Probed tile IDs, one per distinct location
    grid: np.ndarray           # Coordinates of every tile, indexed by tile ID
    revealed: np.ndarray       # Visible history, indexed by tile ID
    location: np.ndarray       # Index in tiles for each usable report
    call: np.ndarray           # Identifies replies in the same forecast call
    values: np.ndarray         # Point estimate, lower gap, upper gap, in displayed points

    def tile_means(self):
        counts = np.bincount(self.location, minlength=len(self.tiles))
        sums = np.zeros((len(self.tiles), 3))
        np.add.at(sums, self.location, self.values)
        return sums / counts[:, None]


@dataclass
class GP:
    length: float
    sd: np.ndarray             # Outcome x (board, spatial, call, residual)
    beta: np.ndarray           # Outcome x (population intercept, revealed shift)


def design(revealed):
    return np.column_stack((np.ones(len(revealed)), revealed))


def endpoints(values):
    """Map point and asymmetric gaps to nonnegative, ordered reports."""
    point, lower, upper = np.maximum(values, 0.).T
    return np.column_stack((point, np.maximum(0., point - lower), point + upper))


def matern(distance, length):
    r = np.sqrt(3.) * distance / length
    return (1. + r) * np.exp(-r)


def gp_groups(boards):
    by_length = defaultdict(list)
    for board in boards:
        loc = board.tiles[board.location]
        xy = board.grid[loc]
        group = (cdist(xy, xy), board.call[:, None] == board.call,
                 design(board.revealed[loc]), board.values.T)
        by_length[len(loc)].append(group)
    return [tuple(np.stack(col) for col in zip(*group)) for group in by_length.values()]


def likelihood(theta, groups, *, return_beta=False):
    """Exact Gaussian marginal NLL and gradient, profiling both fixed effects by GLS."""
    length = np.exp(theta[0])
    variances = np.exp(2 * theta[1:]).reshape(3, 4)
    board, spatial, call, noise = variances.T[:, None, :, None, None]
    xx, xy = np.zeros((3, 2, 2)), np.zeros((3, 2))
    parts = []
    value = 0.
    for distance, same_call, x, y in groups:
        r = np.sqrt(3.) * distance[:, None] / length
        exp_r = np.exp(-r)
        kernel = (1. + r) * exp_r
        v = board + spatial * kernel + call * same_call[:, None] + noise * np.eye(x.shape[1])
        sign, logdet = np.linalg.slogdet(v)
        if not np.all(sign > 0):
            raise ArithmeticError("Non-positive covariance determinant")
        precision = np.linalg.inv(v)
        qx = precision @ x[:, None]
        xx += (x.transpose(0, 2, 1)[:, None] @ qx).sum(axis=0)
        xy += (qx.swapaxes(-2, -1) @ y[..., None])[..., 0].sum(axis=0)
        parts.append((kernel, r*r*exp_r, same_call, x, y, precision))
        value += logdet.sum()
    beta = np.linalg.solve(xx, xy[..., None])[..., 0]
    if return_beta:
        return beta
    grad_length = 0.
    grad_sd = np.zeros((3, 4))
    for kernel, dlength, same_call, x, y, precision in parts:
        residual = y - (x[:, None] @ beta[None, :, :, None])[..., 0]
        z = (precision @ residual[..., None])[..., 0]
        value += (z * residual).sum()
        delta = precision - z[..., :, None] * z[..., None, :]
        axes = (0, 2, 3)
        grad_length += .5 * (delta * spatial * dlength).sum()
        grad_sd[:, 0] += delta.sum(axis=axes)
        grad_sd[:, 1] += (delta * kernel).sum(axis=axes)
        grad_sd[:, 2] += (delta * same_call[:, None]).sum(axis=axes)
        grad_sd[:, 3] += np.trace(delta, axis1=-2, axis2=-1).sum(axis=0)
    n = sum(y.size for _, _, _, y in groups)
    gradient = np.r_[grad_length, (grad_sd * variances).ravel()]
    return .5 * value / n, gradient / n


def fit_gp(boards):
    groups = gp_groups(boards)
    bounds = [(np.log(.1), np.log(40.))] + [(np.log(.01), np.log(200.))] * 12
    initial = np.log(np.r_[2., np.tile([7., 8., 1., 3.], 3)])
    fit = minimize(likelihood, initial, args=(groups,), method="L-BFGS-B", jac=True,
                   bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 350})
    if not fit.success:
        raise RuntimeError(f"GP fit failed: {fit.message}")
    beta = likelihood(fit.x, groups, return_beta=True)
    return GP(np.exp(fit.x[0]), np.exp(fit.x[1:]).reshape(3, 4), beta), fit


def gp_latent_prediction(board, fit, keep, targets, *, covariance=False):
    """Conditional latent means per outcome (point, lower gap, upper gap) of the target tiles,
    from the retained tiles (`keep`) only: new reports have zero expected call shift. With
    `covariance`, also the joint posterior covariance of the target tiles."""
    use = keep[board.location]
    loc = board.tiles[board.location[use]]
    train = board.grid[loc]
    same_call = board.call[use, None] == board.call[use]
    vb, vs, vc, ve = (fit.sd.T ** 2)[:, :, None, None]
    spatial = vb + vs * matern(cdist(train, train), fit.length)
    cov = spatial + vc * same_call + ve * np.eye(len(loc))
    cross = vb + vs * matern(cdist(board.grid[targets], train), fit.length)
    residual = board.values[use] - design(board.revealed[loc]) @ fit.beta.T
    weights = np.linalg.solve(cov, residual.T[..., None])
    pred = design(board.revealed[targets]) @ fit.beta.T + (cross @ weights)[..., 0].T
    if not covariance:
        return pred, None
    solved = np.linalg.solve(cov, cross.swapaxes(1, 2))
    target_xy = board.grid[targets]
    kernel = vb + vs * matern(cdist(target_xy, target_xy), fit.length)
    posterior = kernel - cross @ solved
    return pred, (posterior + posterior.swapaxes(1, 2)) / 2


def load_boards(model, beliefs=BELIEFS):
    """The boards of a model with their valid forecasts, both deadlines pooled."""
    data = pd.read_csv(beliefs / "scored_forecasts.csv.gz", usecols=INPUTS)
    data = data[data.model.eq(model) & data.range_valid].copy()
    trials = human.load_wu2018()
    histories = trials[trials.click.lt(20)].groupby(["participant", "round"])
    boards = []
    for state, g in data.groupby("state"):
        (person, rnd), = g[["participant", "round"]].drop_duplicates().to_numpy()
        history = histories.get_group((person, rnd))
        shape = human.parse_shape(history["shape"].iloc[0])
        grid = np.indices(shape).reshape(len(shape), -1).T
        revealed = np.isin(np.arange(len(grid)), history.tile)
        np.testing.assert_array_equal(revealed[g.tile], g.group.eq("Revealed"))
        tiles, location = np.unique(g.tile, return_inverse=True)
        values = np.column_stack((g.estimate, g.estimate - g.low, g.high - g.estimate))
        assert np.isfinite(values).all() and values.min() >= 0
        call = 2 * g.clicks_left.eq(21).to_numpy(int) + g.ask.to_numpy(int) - 1
        boards.append(Board(state, person, tiles, grid, revealed, location, call, values))
    assert len(boards) == 150 and len({b.person for b in boards}) == 41
    return boards


def folds(boards):
    people = sorted({b.person for b in boards})
    return {person: i % 5 for i, person in enumerate(np.random.default_rng(512).permutation(people))}


def fit_job(model):
    boards = load_boards(model)
    assignment = folds(boards)
    rows = []
    for fold in range(5):
        train = [b for b in boards if assignment[b.person] != fold]
        gp, optimizer = fit_gp(train)
        for i, outcome in enumerate(OUTCOMES):
            rows.append(dict(model=model, horizon="pooled", fold=fold, outcome=outcome,
                             boards=len(train), donors=len({b.person for b in train}),
                             length=gp.length, intercept=gp.beta[i, 0],
                             revealed=gp.beta[i, 1], board_sd=gp.sd[i, 0], spatial_sd=gp.sd[i, 1],
                             call_sd=gp.sd[i, 2], residual_sd=gp.sd[i, 3], iterations=optimizer.nit,
                             marginal_nll_per_value_no_constant=optimizer.fun))
    return pd.DataFrame(rows)


def fold_fits(parameters, model):
    """The fitted GP of each of the five folds of a model."""
    selected = parameters[parameters.model.eq(model)]
    fits = []
    for fold in range(5):
        p = selected[selected.fold.eq(fold)].set_index("outcome").loc[list(OUTCOMES)]
        fits.append(GP(p.length.iloc[0], p[["board_sd", "spatial_sd", "call_sd", "residual_sd"]].to_numpy(),
                       p[["intercept", "revealed"]].to_numpy()))
    return fits


def main(out=SURFACES, workers=4) -> None:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        params = pd.concat(pool.map(fit_job, MODELS), ignore_index=True)
    write_csv(params, out / "parameters.csv", float_format="%.14g")
