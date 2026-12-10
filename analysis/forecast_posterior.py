"""The GP benchmark for the forecasts: the posterior predictive distribution of the next
displayed reward of a tile, given the points shown so far on a board.

The benchmark is a Gaussian process whose covariance is s^2 * rho^d over the straight-line grid
distance d, with four unknown parameters: a board mean m (half-normal prior), the spread s and
the noise tau (log-uniform on 0.1..100) and rho (uniform on 0..1). It is integrated by
scrambled Sobol quadrature, treating every shown reward as rounded to a whole point and
clipped at zero. Each entry of a returned CDF is P(next displayed reward <= that integer).
The only inputs about a board are its shape, the observed coordinates and shown rewards.
"""
import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri_exp
from scipy.spatial.distance import cdist
from scipy.stats import qmc

MEAN_SCALE = 100.
SD_MIN, SD_MAX = 0.1, 100.


def truncated_step(lo, hi, uniform):
    """Sample a standard normal in [lo, hi] and return the log probability of that interval."""
    reflect = lo > 0
    a, b = np.where(reflect, -hi, lo), np.where(reflect, -lo, hi)
    left, right = log_ndtr(a), log_ndtr(b)
    log_mass = right + np.log(-np.expm1(left - right))
    z = ndtri_exp(np.logaddexp(left, np.log(uniform) + log_mass))
    return np.where(reflect, -z, z), log_mass


def predictive_draws(shape, tiles, shown, targets, power, seed):
    """Scrambled Sobol integration with sequential truncation for exact rounded observations."""
    n = len(tiles)
    rng = np.random.default_rng(seed)
    u = qmc.Sobol(n + 4, scramble=True, seed=seed).random_base2(power)
    u = np.clip(u, np.finfo(float).eps, 1 - np.finfo(float).eps)
    s, noise = (SD_MIN * (SD_MAX / SD_MIN) ** u[:, j] for j in (0, 1))
    logrho = np.log(u[:, 2])
    obs = np.column_stack(np.unravel_index(tiles, shape))
    target_coords = np.column_stack(np.unravel_index(targets, shape))
    # Integrate the normal board mean into the covariance. Append it as one more
    # observation, truncated to m >= 0, to recover the half-normal prior.
    cov = np.full((len(u), n + 1, n + 1), MEAN_SCALE**2)
    cov[:, :n, :n] += s[:, None, None]**2 * np.exp(logrho[:, None, None] * cdist(obs, obs))
    idx = np.arange(n)
    cov[:, idx, idx] += noise[:, None]**2
    chol = np.linalg.cholesky(cov)
    z = np.empty((len(u), n + 1))
    logw = np.zeros(len(u))
    for j in range(n + 1):
        conditional = np.einsum('bi,bi->b', chol[:, j, :j], z[:, :j])
        sd = chol[:, j, j]
        if j == n:
            lo, hi = 0., np.inf
        else:
            lo = shown[j] - .5 if shown[j] > 0 else -np.inf
            hi = shown[j] + .5
        z[:, j], mass = truncated_step((lo - conditional) / sd, (hi - conditional) / sd, u[:, j + 3])
        logw += mass
    weights = np.exp(logw - logsumexp(logw))
    ess = 1 / (weights @ weights)
    # Stratified resampling bounds the cost of evaluating the predictive CDF.
    size = max(256, len(u) // 4)
    cumulative = weights.cumsum()
    cumulative[-1] = 1
    selected = np.searchsorted(cumulative, (np.arange(size) + rng.random(size)) / size)
    take, counts = np.unique(selected, return_counts=True)
    s, noise, logrho = s[take], noise[take], logrho[take]
    chol, z = chol[take], z[take]
    cross = np.full((len(take), n + 1, len(targets)), MEAN_SCALE**2)
    cross[:, :n] += s[:, None, None]**2 * np.exp(logrho[:, None, None] * cdist(obs, target_coords))
    # Forward solve L V = Cov(observations, targets), batched over hyperparameters.
    for j in range(n + 1):
        cross[:, j] -= np.einsum('bi,bit->bt', chol[:, j, :j], cross[:, :j])
        cross[:, j] /= chol[:, j, j, None]
    mu = np.einsum('bi,bit->bt', z, cross)
    variance = np.maximum(noise[:, None]**2, (MEAN_SCALE**2 + s**2 + noise**2)[:, None]
                          - np.einsum('bit,bit->bt', cross, cross))
    params = np.array([z[:, -1] * chol[:, -1, -1] + np.einsum('bi,bi->b', z[:, :-1], chol[:, -1, :-1]),
                       s, np.exp(logrho), noise])
    return mu, np.sqrt(variance), counts / size, ess, params @ (counts / size)


def predictive_cdfs(mu, sd, weights):
    """Integrate the component CDFs after rounding and clipping, including the upper tail."""
    out = []
    for loc, scale in zip(mu.T, sd.T, strict=True):
        last = max(0, int(np.ceil((loc + 9 * scale).max())))
        bounds = np.arange(last + 1) + .5
        cdf = weights @ ndtr((bounds[None, :] - loc[:, None]) / scale[:, None])
        out.append(np.clip(cdf, 0, 1))
    return out


def fit_board(shape, tiles, shown, targets, seed, power=13):
    """Pool four independent quadratures and monitor between-scramble prediction differences."""
    # Sorting by tile puts repeated observations together. The likelihood is exchangeable.
    order = np.argsort(tiles, kind='stable')
    components, ess, hyper = [], [], []
    for r in range(4):
        mu, sd, w, effective, params = predictive_draws(
            shape, tiles[order], shown[order], targets, power, seed + 100003 * r)
        components.append(predictive_cdfs(mu, sd, w))
        ess.append(effective)
        hyper.append(params)
    cdfs = []
    err_mean, err_cdf = 0., 0.
    for reps in zip(*components, strict=True):
        width = max(map(len, reps))
        reps = np.stack([np.pad(v, (0, width - len(v)), constant_values=1.) for v in reps])
        cdfs.append(reps.mean(axis=0))
        err_mean = max(err_mean, (1 - reps).sum(axis=1).std(ddof=1) / 2)
        err_cdf = max(err_cdf, reps.std(axis=0, ddof=1).max() / 2)
    return cdfs, dict(draws_per_scramble=2**power, min_ess=min(ess), max_mean_mcse=err_mean,
                      max_cdf_mcse=err_cdf, **dict(zip(('m','s','rho','tau'), np.mean(hyper, axis=0))))
