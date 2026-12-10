"""The penalized conditional logit of the choice models (analysis.preferences)."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from analysis.preferences import fit_choice, log_prob


def test_masked_choice_model_matches_analytic_binary_logit_and_donor_weights():
    x = np.array([[[0.], [1.], [33.]], [[0.], [1.], [-99.]]])
    menu = np.array([[1,1,0],[1,1,0]], dtype=bool)
    counts = np.array([[1,3,0],[3,1,0]])
    # With weights 3 and 1, 10 of 16 responses choose the second tile.
    beta = fit_choice(x, menu, counts, weights=np.array([3,1]), prior_sd=10.)
    exact = brentq(lambda b: 16*expit(b) - 10 + b/100, -5, 5)
    np.testing.assert_allclose(beta,[exact],atol=1e-7)
    p = np.exp(log_prob(x,menu,beta))
    np.testing.assert_allclose(p[:,1],expit(exact))
    assert not p[:,2].any()
    repeated=np.array([0,0,0,1])
    np.testing.assert_allclose(beta,fit_choice(x[repeated],menu[repeated],counts[repeated]),atol=1e-7)
