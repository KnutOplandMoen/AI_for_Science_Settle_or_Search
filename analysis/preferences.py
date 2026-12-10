"""Tables 5 and 6 inputs: choice models that explain the deadline arms' choices by the model's
own belief maps.

For every board of a model the fitted GP of the board's fold (`forecast_surfaces`) gives
over all tiles the forecast mean and the width of the 80% interval (both in tens of points),
and the choice features add whether a tile is unopened and its distance from the last click.
A penalized conditional logit (normal prior, sd 10) is fitted per deadline: with the mean and
width only (`mean_width`), and with all four features (`full`). The bootstrap refits the full
model 1,000 times, resampling the 41 people (seed 617).

`fit` (slow) writes `results/beliefs/preferences/coefficients.csv` and `bootstrap.csv.gz`;
`intervals` turns them into the point equivalents of each feature (`points_<feature>` =
10 x coefficient / mean coefficient) with 95% intervals, `preference_intervals.csv`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from pipeline import probes

from .common import MODELS, RUNS, write_csv
from .forecast_surfaces import BELIEFS, SURFACES, endpoints, fold_fits, folds, gp_latent_prediction, load_boards

PREFERENCES = BELIEFS / "preferences"
FEATURES = ["mean10", "width10", "new_tile", "distance"]
SPECS = {"mean_width": [0, 1], "full": [0, 1, 2, 3]}
DEADLINES = (1, 21)
ANALYSIS = "fixed GP"


def log_prob(x, menu, beta):
    return normalize(x @ beta, menu)


def normalize(utility, menu):
    masked = np.where(menu, utility, -np.inf)
    return masked - logsumexp(masked, axis=1, keepdims=True)


def fit_choice(x, menu, counts, *, weights=None, prior_sd=10., start=None):
    """Penalized conditional logit on the specified menu, counting repeated choices."""
    if np.any(counts[~menu]) or not menu.any(axis=1).all():
        raise ValueError("Counts and menu are inconsistent")
    if weights is not None:
        counts = counts * weights[:, None]
    n = counts.sum(axis=1, keepdims=True)
    if n.sum() == 0:
        raise ValueError("No choices to fit")
    x = np.ascontiguousarray(x)
    flat = x.reshape(-1, x.shape[-1])
    chosen = counts.ravel() @ flat
    penalty = 1. / prior_sd**2

    def objective(beta):
        utility = (flat @ beta).reshape(counts.shape)
        utility = np.where(menu, utility, -np.inf)
        norm = logsumexp(utility, axis=1, keepdims=True)
        p = np.exp(utility - norm)
        value = (n * norm).sum() - chosen @ beta + .5*penalty*(beta @ beta)
        grad = (n * p).ravel() @ flat - chosen + penalty*beta
        return value, grad

    start = np.zeros(x.shape[-1]) if start is None else start
    fit = minimize(objective, start, jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-13, "gtol": 2e-6, "maxiter": 300, "maxls": 50})
    # A line search can end at machine precision even when the convex score is zero.
    if not np.isfinite(fit.fun) or np.abs(fit.jac).max() > (0.002 if fit.success else 0.0001):
        def hessian(beta):
            p = np.exp(log_prob(x, menu, beta))
            centered = x - (p[:, :, None]*x).sum(axis=1, keepdims=True)
            z = (np.sqrt(n*p)[:, :, None]*centered).reshape(flat.shape)
            return z.T @ z + penalty*np.eye(x.shape[-1])
        fit = minimize(objective, fit.x, jac=True, hess=hessian, method="trust-exact",
                       options={"gtol": 1e-7})
        if not np.isfinite(fit.fun) or np.abs(fit.jac).max() > 0.002:
            raise RuntimeError(f"Conditional logit failed: {fit.message}, gradient {fit.jac}")
    return fit.x


@dataclass
class Data:
    persons: np.ndarray        # The person of each board
    x: np.ndarray              # Board x tile x feature
    counts: np.ndarray         # Deadline x board x tile: choices


def load_data(model, runs, parameters):
    """The features of every tile of every board and the recorded choices at both deadlines.
    Checks that the choice arm used the forecast arm's boards."""
    boards = load_boards(model)
    assignment = folds(boards)
    fits = fold_fits(parameters, model)
    choices = probes.arm_table("clicksleft-" + model, runs, "replays.csv", ["state", "condition", "ask"])
    units = probes.arm_units("clicksleft-" + model, runs, "replays.csv")
    belief_units = probes.arm_units("clicksleft-beliefs-" + model, runs, "probes.csv")
    assert len(probes.check_same_records(belief_units, units)) == len(boards)
    assert choices.valid.all() and len(choices) == 1200
    by_state = choices.groupby("state")
    x, counts = [], []
    for b in boards:
        g = by_state.get_group(b.state)
        ntiles = len(b.grid)
        tiles = np.arange(ntiles)
        last, = g.last_tile.unique()
        assert g.is_new.eq(~b.revealed[g.tile]).all()
        click_counts = [np.bincount(g[g.clicks_left.eq(h)].tile, minlength=ntiles) for h in DEADLINES]
        assert [v.sum() for v in click_counts] == [4, 4]
        counts.append(click_counts)
        mean, _ = gp_latent_prediction(b, fits[assignment[b.person]], np.ones(len(b.tiles), bool), tiles)
        forecast = endpoints(mean)
        x.append(np.column_stack((forecast[:, 0]/10, (forecast[:, 2]-forecast[:, 1])/10,
                                  ~b.revealed, np.linalg.norm(b.grid-b.grid[last], axis=1))))
    return Data(np.array([b.person for b in boards]), np.array(x), np.array(counts).transpose(1, 0, 2))


def coefficient_row(beta, indices):
    result = dict.fromkeys(FEATURES, np.nan)
    result.update({FEATURES[i]: v for i, v in zip(indices, beta)})
    return result


def run_model(job):
    model, runs, draws, parameters = job
    data = load_data(model, runs, parameters)
    menu = np.ones(data.x.shape[:2], bool)
    fits, starts = [], {}
    for di, h in enumerate(DEADLINES):
        for spec, idx in SPECS.items():
            beta = fit_choice(data.x[:, :, idx], menu, data.counts[di])
            fits.append(dict(model=model, source="GP", deadline=h, spec=spec, prior_sd=10.,
                             choices=data.counts[di].sum(), boards=(data.counts[di].sum(axis=1) > 0).sum(),
                             **coefficient_row(beta, idx)))
        starts[di] = beta
    donor_rng = np.random.default_rng(617)
    people, persons = np.unique(data.persons, return_inverse=True)
    samples = []
    for draw in range(draws):
        weights = donor_rng.multinomial(len(people), np.full(len(people), 1/len(people)))[persons]
        for di, h in enumerate(DEADLINES):
            beta = fit_choice(data.x, menu, data.counts[di], weights=weights, start=starts[di])
            samples.append(dict(model=model, draw=draw, analysis=ANALYSIS, deadline=h,
                                **coefficient_row(beta, range(4))))
    return pd.DataFrame(fits), pd.DataFrame(samples)


def fit(runs=RUNS, out=PREFERENCES, draws=1000, workers=4) -> None:
    parameters = pd.read_csv(SURFACES / "parameters.csv")
    jobs = [(m, runs, draws, parameters) for m in MODELS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_model, jobs))
    coefficients, bootstrap = (pd.concat(parts, ignore_index=True) for parts in zip(*results))
    write_csv(coefficients, out / "coefficients.csv", float_format="%.10g")
    write_csv(bootstrap, out / "bootstrap.csv.gz", float_format="%.10g",
              compression={"method": "gzip", "mtime": 0})


def rates(frame):
    f = frame[FEATURES].copy()
    for name in ("width10", "new_tile", "distance"):
        f["points_" + name] = 10. * f[name] / f.mean10
    return f


def preference_intervals(coefs, draws):
    """Per model and deadline (and the change from one to 21 clicks left): the fitted full
    model's coefficients and point equivalents with bootstrap 95% intervals. A point equivalent
    is `identified` only if the mean coefficient is positive in the fit and in 97.5% of draws."""
    rows = []
    for model, sample in draws.groupby("model"):
        fit = coefs.query("model==@model and source=='GP' and spec=='full' and prior_sd==10").set_index("deadline")
        point = rates(fit)
        s = [rates(sample[sample.deadline.eq(h)].set_index("draw")).sort_index() for h in DEADLINES]
        assert s[0].index.equals(s[1].index) and s[0].index.is_unique
        for label, val, dist, den in [("1", point.loc[1], s[0], s[0].mean10),
                                      ("21", point.loc[21], s[1], s[1].mean10),
                                      ("change", point.loc[21]-point.loc[1], s[1]-s[0],
                                       np.minimum(s[0].mean10, s[1].mean10))]:
            den_positive = (den.quantile(.025) > 0 and
                            (point.mean10.min() > 0 if label == "change" else point.loc[int(label), "mean10"] > 0))
            for metric in val.index:
                valid = not metric.startswith("points_") or den_positive
                lo, med, hi = np.quantile(dist[metric], [.025, .5, .975]) if valid else [np.nan]*3
                rows.append(dict(model=model, analysis=ANALYSIS, deadline=label, metric=metric,
                                 plugin=val[metric] if valid else np.nan, median=med, low=lo, high=hi,
                                 identified=valid, draws=len(dist), positive_mean_share=(den > 0).mean()))
    return pd.DataFrame(rows)


def intervals(out=PREFERENCES) -> None:
    table = preference_intervals(pd.read_csv(out / "coefficients.csv"), pd.read_csv(out / "bootstrap.csv.gz"))
    write_csv(table, out / "preference_intervals.csv", float_format="%.9g")
