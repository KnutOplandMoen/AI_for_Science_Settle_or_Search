"""The Gaussian-process belief maps (analysis.forecast_surfaces): the gradient of the profiled
likelihood and the conditioning on retained tiles, against direct computations."""
from dataclasses import replace

import numpy as np

from analysis.forecast_surfaces import (Board, GP, design, endpoints, gp_groups, gp_latent_prediction,
                                        likelihood, matern)


def gp_predict(board, fit, keep, targets):
    return endpoints(gp_latent_prediction(board, fit, keep, targets)[0])


def fixture():
    grid = np.indices((4, 4)).reshape(2, -1).T
    tiles = np.array([0, 1, 3, 4, 7, 14])
    revealed = np.isin(np.arange(len(grid)), [0, 7, 9])
    location = np.tile(np.arange(len(tiles)), 4)[:-1]
    call = np.repeat(np.arange(4), len(tiles))[:-1]
    rng = np.random.default_rng(21)
    mean = 30 + 2*grid[tiles, 0] - grid[tiles, 1]
    y = np.column_stack((mean, 9 + mean/10, 6 + mean/10))[location]
    return Board('example', 1, tiles, grid, revealed, location, call, y + rng.normal(size=y.shape))


def test_profiled_likelihood_gradient_with_incomplete_replies():
    b = fixture()
    groups = gp_groups([b, replace(b, values=b.values+.7)])
    theta = np.log(np.r_[2., np.tile([4., 7., .8, 1.], 3)])
    step = 1e-5
    numeric = [(likelihood(theta + direction, groups)[0] - likelihood(theta - direction, groups)[0]) / (2*step)
               for direction in np.eye(len(theta)) * step]
    np.testing.assert_allclose(likelihood(theta, groups)[1], numeric, rtol=2e-5, atol=1e-7)


def test_gp_prediction_is_direct_conditioning_without_heldout_calls():
    b = fixture()
    gp = GP(2., np.tile([4., 7., .7, 1.], (3, 1)), np.array([[30., 2.], [8., -1.], [6., -2.]]))
    keep = np.arange(len(b.tiles)) >= 2
    targets = b.tiles[:2]
    obs = keep[b.location]
    source = b.tiles[b.location[obs]]
    distance = np.linalg.norm(b.grid[:, None] - b.grid, axis=2)
    latent = 16 + 49*matern(distance, 2.)
    cov = latent[np.ix_(source, source)] + .49*(b.call[obs, None] == b.call[obs]) + np.eye(obs.sum())
    prior = design(b.revealed) @ gp.beta.T
    cross = latent[np.ix_(targets, source)]
    expected = prior[targets] + cross @ np.linalg.solve(cov, b.values[obs] - prior[source])
    forecast = gp_predict(b, gp, keep, targets)
    np.testing.assert_allclose(forecast, endpoints(expected))
    _, covariance = gp_latent_prediction(b, gp, keep, targets, covariance=True)
    np.testing.assert_allclose(np.diagonal(covariance[0]), np.diag(latent[np.ix_(targets, targets)] -
                                                                    cross @ np.linalg.solve(cov, cross.T)))
    altered = b.values.copy()
    altered[~obs] += 1000
    np.testing.assert_allclose(forecast, gp_predict(replace(b, values=altered), gp, keep, targets))


def test_joint_covariance_is_positive_definite_with_cross_tile_dependence():
    b = fixture()
    gp = GP(2., np.tile([4., 7., .7, 1.], (3, 1)), np.array([[30., 2.], [8., -1.], [6., -2.]]))
    keep = np.ones(len(b.tiles), dtype=bool)
    targets = np.arange(len(b.grid))
    v, covariance = gp_latent_prediction(b, gp, keep, targets, covariance=True)
    np.testing.assert_allclose(endpoints(v), gp_predict(b, gp, keep, targets))
    assert np.linalg.eigvalsh(covariance).min() > 0
    assert covariance[0, 10, 11] > 0
