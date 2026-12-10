"""The GP benchmark of the stated forecasts (analysis.forecast_posterior) and the scoring
against the landscape (analysis.beliefs), against independent computations."""
import numpy as np
from scipy.special import ndtr, roots_legendre

from analysis.forecast_posterior import fit_board, truncated_step
from analysis.beliefs import mass, truth_distribution


def _nodes(cuts, n):
    x, w = roots_legendre(n)
    low, high = np.asarray(cuts[:-1]), np.asarray(cuts[1:])
    return ((low + high + (high-low)*x[:,None])/2).ravel(), (w[:,None]*(high-low)/2).ravel()


def test_repeat_click_predictive_mass_against_independent_quadrature():
    # A single unique tile eliminates rho. Its latent reward is a half-normal
    # board mean plus a normal tile effect. Integrate its skew-normal density.
    f, df = _nodes([-1500, -100, 0, 40, 64, 68.5, 69.5, 70.5, 76, 110, 300, 1500], 48)
    logs, dlog = _nodes([np.log(.1), np.log(100)], 64)
    sd = np.exp(logs)
    total = np.hypot(100, sd)
    x = f[:,None] / total
    prior = (np.exp(-x**2/2) / total * ndtr(x*100/sd)) @ dlog
    w = prior[:,None] * df[:,None] * dlog
    for shown in (69, 69, 70):
        w *= ndtr((shown+.5-f[:,None])/sd) - ndtr((shown-.5-f[:,None])/sd)
    inside = ndtr((70.5-f[:,None])/sd) - ndtr((67.5-f[:,None])/sd)
    expected = (w * inside).sum() / w.sum()
    cdfs, _ = fit_board((2,2), np.array([0,0,0]), np.array([69,69,70]), np.array([0]), 42)
    np.testing.assert_allclose(mass(cdfs[0], 68, 70), expected, atol=.012)


def test_tail_truncation_and_inclusive_integer_bounds():
    z, logmass = truncated_step(np.array([25., -np.inf, -26.]), np.array([26., -25., -25.]),
                                np.array([.3,.6,.3]))
    assert (z[0] >= 25 and z[1] < -25 and z[2] < -25) and np.isfinite(logmass).all()
    cdf = np.array([.2,.7,1.])
    np.testing.assert_allclose(mass(cdf, [-2, .1, 3, 0], [0, 1.8, 5, 9]), [.2,.5,0.,1.])


def test_landscape_reference_includes_both_rounding_steps():
    rng = np.random.default_rng(15)
    hidden = np.floor(39.7 + rng.normal(size=250000) + .5)
    clicks = np.maximum(0, np.floor(hidden / 100 * 75 + 5.5))
    pmf = truth_distribution(39.7,75)
    assert np.isclose(pmf.sum(), 1.)
    assert abs(pmf[35] - np.mean(clicks == 35)) < .004
    assert abs(pmf @ np.arange(len(pmf)) - clicks.mean()) < .01
