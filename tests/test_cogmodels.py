"""The published models: building blocks, agreement of the fast and the slow Gaussian-process
path, and the acceptance test: at the authors' published parameters the held-out negative
log-likelihood equals the authors' published value in every cross-validation fold.

The full acceptance test (all models, participants and folds, both paths) is marked `slow`
and runs with `python -m pytest tests -m slow`; a subset runs by default.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline import cogmodels as cm
from pipeline import human

TOLERANCE = 1e-4  # nats per fold (20 or 40 choices); published values are around 50-190
SUBSET = (1, 14, 27, 40, 53, 79)  # participants of the default check, all four cells


def _random_round(rng: np.random.Generator, shape: tuple[int, ...], n: int) -> tuple[np.ndarray, np.ndarray]:
    """A round with repeated tiles, as participants produce them."""
    n_tiles = int(np.prod(shape))
    tiles = rng.integers(0, n_tiles, size=n)
    repeats = rng.random(n) < 0.3
    tiles[1:][repeats[1:]] = tiles[:-1][repeats[1:]]
    z = np.round(rng.uniform(0, 100, size=n_tiles)[tiles] + rng.normal(size=n))
    return tiles, z


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------


def test_registry():
    assert len(cm.MODELS) == 13
    assert set(cm.MODELS) == {f"{l}{s}-{a}" for l in ("GP", "MT") for s in ("", "*")
                              for a in ("ucb", "exploit", "explore")} | {"local-search"}
    assert cm.MODELS["GP*-ucb"].param_names == ("lambda", "beta", "tau")
    assert cm.MODELS["MT-ucb"].param_names == ("error_sd", "beta", "tau")
    assert cm.MODELS["GP-exploit"].param_names == ("lambda", "tau")
    assert cm.MODELS["local-search"].param_names == ("tau",)
    assert cm.MODELS["GP*-ucb"].localized and not cm.MODELS["GP-ucb"].localized
    with pytest.raises(KeyError):
        cm.get_model("no-such-model")
    with pytest.raises(KeyError):
        cm.round_log_probs("GP-ucb", {"lambda": 1.0, "tau": 0.1}, (11, 11), [0, 1], [50, 60])
    with pytest.raises(ValueError):
        cm.round_log_probs("local-search", {"tau": 0.0}, (11, 11), [0, 1], [50, 60])


def test_normalise():
    assert np.allclose(cm.normalise([0, 50, 100]), [-0.5, 0.0, 0.5])
    assert np.allclose(cm.normalise([0, 25, 50], reward_max=50), [-0.5, 0.0, 0.5])


def test_kernel_parametrisation():
    a = np.array([[0.0, 0.0]])
    assert np.isclose(cm.rbf_kernel(a, np.array([[0.0, 1.0]]), 1.0)[0, 0], np.exp(-0.5))
    assert np.isclose(cm.rbf_kernel(a, np.array([[3.0, 4.0]]), 2.0)[0, 0], np.exp(-25 / 8))
    b = np.array([[1.0, 2.0, 2.0, 4.0]])  # four dimensions, distance 5 from the origin
    assert np.isclose(cm.rbf_kernel(np.zeros((1, 4)), b, 2.0)[0, 0], np.exp(-25 / 8))


def test_inverse_manhattan():
    w = cm.inverse_manhattan((11, 11), 5 * 11 + 5).reshape(11, 11)
    assert w[5, 5] == 1.0 and w[5, 6] == 1.0 and w[6, 6] == 0.5 and w[0, 0] == 0.1
    w3 = cm.inverse_manhattan((4, 5, 6), np.array([0, 119]))
    assert w3.shape == (2, 120)
    assert w3[0, 0] == 1.0 and np.isclose(w3[0, 119], 1 / (3 + 4 + 5)) and w3[1, 119] == 1.0


def test_grid_coords_follow_ravel_order():
    shape = (3, 4, 5)
    coords = cm.grid_coords(shape)
    assert coords.shape == (60, 3)
    assert (np.ravel_multi_index(coords.astype(int).T, shape) == np.arange(60)).all()


def test_mean_tracker_updates_only_the_observed_tile():
    tiles, y, sd = [7, 7, 3, 7], np.array([0.3, 0.1, -0.2, 0.2]), 0.5
    mean, var = cm.mt_posteriors((11, 11), tiles, y, sd)
    assert mean.shape == var.shape == (4, 121)
    untouched = np.setdiff1d(np.arange(121), [3, 7])
    assert (mean[:, untouched] == 0).all() and (var[:, untouched] == 5).all()
    # conjugate normal update: precision adds, mean is precision-weighted
    precision = 1 / 5 + 3 / sd**2
    assert np.isclose(var[-1, 7], 1 / precision)
    assert np.isclose(mean[-1, 7], (y[[0, 1, 3]].sum() / sd**2) / precision)
    assert mean[1, 3] == 0 and mean[2, 3] != 0


def test_gp_posterior_basics():
    mean, var = cm.gp_posterior((11, 11), [60, 60, 0], [0.4, 0.4, -0.3], 1.0)
    assert abs(mean[60] - 0.4) < 1e-3 and var[60] < 2e-4  # observed twice: almost known
    assert abs(mean[120]) < 1e-6 and np.isclose(var[120], 1 + cm.NOISE_VAR)  # far away: prior
    assert 0 < mean[61] < 0.4 and var[60] < var[61] < 1


def test_gp_single_observation_case():
    """With one observation the authors' kernel adds the noise variance to the covariance of
    the observed tile with itself: mean exactly y, variance exactly 0 there."""
    for fast in (True, False):
        mean, var = cm.gp_posteriors((11, 11), [17, 30], [0.25, 0.1], 1.5, fast=fast)
        assert mean[0, 17] == pytest.approx(0.25, abs=1e-15) and var[0, 17] == pytest.approx(0, abs=1e-15)
        assert mean[0, 18] == pytest.approx(0.25 * np.exp(-0.5 / 1.5**2) / (1 + 1e-4))
        assert var[1, 17] > 1e-5  # the special case is for the first observation only


@pytest.mark.parametrize("shape", [(11, 11), (30,), (5, 6, 4), (3, 3, 3, 3)])
@pytest.mark.parametrize("lam", [0.05, 0.5, 1.0, 2.0, 20.0, 148.0])
def test_gp_fast_path_equals_slow_path(shape, lam):
    rng = np.random.default_rng(len(shape) * 1000 + int(lam * 100))
    tiles, z = _random_round(rng, shape, 30)
    y = cm.normalise(z)
    mean_f, var_f = cm.gp_posteriors(shape, tiles, y, lam, fast=True)
    mean_s, var_s = cm.gp_posteriors(shape, tiles, y, lam, fast=False)
    assert np.abs(mean_f - mean_s).max() < 1e-7
    assert np.abs(var_f - var_s).max() < 1e-7
    last_mean, last_var = cm.gp_posterior(shape, tiles, y, lam)
    assert np.array_equal(last_mean, mean_s[-1]) and np.array_equal(last_var, var_s[-1])


def test_pseudo_inverse_branch():
    """A matrix that fails the authors' positive-definiteness test is inverted by a truncated
    singular value decomposition."""
    k = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-10]])
    assert not cm._is_positive_definite(k)
    assert np.allclose(cm._authors_inverse(k), np.full((2, 2), 0.25), atol=1e-8)
    good = np.array([[2.0, 0.5], [0.5, 1.0]])
    assert cm._is_positive_definite(good)
    assert np.allclose(cm._authors_inverse(good), np.linalg.inv(good))


def test_value_clamps():
    mean = np.array([-0.2, 0.0, 0.3])
    var = np.array([4.0, 0.0, 1.0])
    assert np.allclose(cm.tile_values("exploit", mean, var), [1e-4, 0.0, 0.3])
    assert np.allclose(cm.tile_values("explore", mean, var), [2.0, 0.0, 1.0])
    assert np.allclose(cm.tile_values("ucb", mean, var, beta=0.05), [1e-4, 0.0, 0.35])
    assert np.allclose(cm.tile_values("ucb", mean, var, beta=140.0), [100.0, 0.0, 100.0])
    assert mean[0] == -0.2  # the input is not modified


def test_softmax_is_stable():
    p = cm.softmax(np.array([[0.0, 1.0, 1.0], [5.0, 0.0, 0.0]]), 0.001)
    assert np.allclose(p, [[0, 0.5, 0.5], [1, 0, 0]])
    assert np.allclose(cm.softmax(np.array([1.0, 2.0]), 148.0).sum(), 1.0)


@pytest.mark.parametrize("name", sorted(cm.MODELS))
@pytest.mark.parametrize("shape", [(11, 11), (4, 5, 3)])
def test_probabilities_and_next_choice(name, shape):
    """Rows are distributions; the simulation function gives the row of the next choice."""
    rng = np.random.default_rng(3)
    tiles, z = _random_round(rng, shape, 12)
    params = {"lambda": 0.8, "error_sd": 0.3, "beta": 0.5, "tau": 0.1}
    params = {k: params[k] for k in cm.MODELS[name].param_names}
    p = cm.round_choice_probabilities(name, params, shape, tiles, z)
    assert p.shape == (11, int(np.prod(shape)))
    assert np.allclose(p.sum(axis=1), 1.0) and (p >= 0).all()
    for i in (1, 2, 7, 11):
        nxt = cm.next_choice_probabilities(name, params, shape, tiles[:i], z[:i])
        assert np.allclose(nxt, p[i - 1], atol=1e-9)
    logp = cm.round_log_probs(name, params, shape, tiles, z)
    assert logp.shape == (11,)
    assert (logp >= np.log(cm.P_MIN) - 1e-12).all() and (logp <= np.log(cm.P_MAX) + 1e-12).all()
    assert cm.round_nll(name, params, shape, tiles, z) == pytest.approx(-logp.sum())
    # the last reward of a round informs no choice
    z2 = z.copy()
    z2[-1] += 30
    assert np.array_equal(cm.round_log_probs(name, params, shape, tiles, z2), logp)


def _hard_rounds(shape: tuple[int, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rounds in which many tiles have a posterior mean of 0 up to rounding: one tile clicked
    again and again, rewards that average to the middle of the scale, a few tiles revisited."""
    rng = np.random.default_rng(6)
    n_tiles, n = int(np.prod(shape)), 41
    rounds = [(np.full(n, 5), np.round(rng.uniform(0, 100, n))) for _ in range(4)]
    rounds += [(np.full(n, n_tiles // 2), np.tile([40.0, 60.0, 50.0, 45.0, 55.0], 9)[:n])]
    rounds += [(rng.choice([0, 1, n_tiles // 2], size=n), np.round(rng.uniform(0, 100, n))) for _ in range(3)]
    return rounds


@pytest.mark.parametrize("shape", [(6, 6, 6), (11, 11)])
@pytest.mark.parametrize("lam", [0.5, 2.0, 20.0])
def test_gp_belief_does_not_depend_on_later_observations(shape, lam):
    """Row i of the prefix-sharing path is the same floating-point number whether the round
    ends after observation i or goes on."""
    for tiles, z in _hard_rounds(shape) + [_random_round(np.random.default_rng(2), shape, 41)]:
        y = cm.normalise(z)
        mean, var = cm.gp_posteriors(shape, tiles, y, lam)
        for i in (0, 1, 2, 7, 19, 33, 40):
            mean_i, var_i = cm.gp_posteriors(shape, tiles[: i + 1], y[: i + 1], lam)
            assert np.array_equal(mean_i[-1], mean[i]) and np.array_equal(var_i[-1], var[i])
            assert np.array_equal(mean_i, mean[: i + 1])


@pytest.mark.parametrize("name", ["GP-exploit", "GP*-exploit", "GP-ucb", "GP*-ucb", "GP-explore",
                                  "GP*-explore", "MT*-exploit", "MT-ucb", "local-search"])
@pytest.mark.parametrize("lam", [2.0, 20.0])
def test_simulation_and_likelihood_agree_at_the_smallest_temperature(name, lam):
    """A model plays a round with the probabilities it is fitted with. The hard case: tau at
    its lower bound exp(-5), where the jump of the value clamp at 0 turns a mean of -1e-17
    or +1e-17 into clearly different probabilities, on a 3-D grid with repeated tiles."""
    shape, tau = (6, 6, 6), float(np.exp(-5))
    params = {"lambda": lam, "error_sd": 0.5, "beta": 0.5, "tau": tau}
    params = {k: params[k] for k in cm.MODELS[name].param_names}
    near_zero = 0
    for tiles, z in _hard_rounds(shape):
        fitted = cm.round_choice_probabilities(name, params, shape, tiles, z)
        played = np.stack([cm.next_choice_probabilities(name, params, shape, tiles[:i], z[:i])
                           for i in range(1, len(tiles))])
        assert np.abs(fitted - played).max() < 1e-13
        chosen = np.arange(len(tiles) - 1), tiles[1:]
        log_fitted = np.log(np.clip(fitted[chosen], cm.P_MIN, cm.P_MAX))
        log_played = np.log(np.clip(played[chosen], cm.P_MIN, cm.P_MAX))
        assert np.abs(log_fitted - log_played).sum() < 1e-11
        assert log_fitted.sum() == pytest.approx(-cm.round_nll(name, params, shape, tiles, z), abs=1e-12)
        mean, _ = cm.gp_posteriors(shape, tiles[:-1], cm.normalise(z[:-1]), lam)
        near_zero += int(((np.abs(mean) < 1e-9) & (mean != 0)).sum())
    assert near_zero > 100  # the rounds do contain means that are rounding noise around 0


def test_probability_clamp_in_likelihood():
    # a far jump under local search with a tiny temperature has probability ~0: clamped to 1e-5
    logp = cm.round_log_probs("local-search", {"tau": 0.01}, (11, 11), [0, 120, 120], [50, 50, 50])
    assert logp[0] == pytest.approx(np.log(1e-5))
    # a certain choice is clamped to 0.99999
    logp = cm.round_log_probs("GP-exploit", {"lambda": 1.0, "tau": 0.001}, (11, 11),
                              [60, 60, 60], [90, 90, 90])
    assert logp[1] == pytest.approx(np.log(0.99999))


def test_localization_changes_only_localized_models():
    tiles, z = [60, 61, 0], [70, 80, 20]
    plain = cm.next_choice_probabilities("GP-ucb", {"lambda": 1, "beta": 0.5, "tau": 0.1}, (11, 11), tiles, z)
    local = cm.next_choice_probabilities("GP*-ucb", {"lambda": 1, "beta": 0.5, "tau": 0.1}, (11, 11), tiles, z)
    assert not np.allclose(plain, local)
    search = cm.next_choice_probabilities("local-search", {"tau": 0.2}, (11, 11), tiles, z)
    assert search[0] == search[1] == search[11] == search.max()  # last tile and its neighbours


# --------------------------------------------------------------------------------------
# Acceptance test against the authors' published held-out likelihoods
# --------------------------------------------------------------------------------------


def published_differences(participants=None, fast: bool = True) -> pd.DataFrame:
    """For every participant, published model and fold: the held-out negative log-likelihood
    of the fold's round at the fold's published parameters, next to the published value."""
    trials = human.load_wu2018()
    fits = human.published_fits()
    fits = fits[fits["model"].notna()]
    if participants is not None:
        trials = trials[trials["participant"].isin(participants)]
        fits = fits[fits["participant"].isin(participants)]
    rounds = {key: (g["tile"].to_numpy(), g["z"].to_numpy(), human.parse_shape(g["shape"].iloc[0]))
              for key, g in trials.groupby(["participant", "round"])}
    ours = []
    for row in fits.to_dict("records"):
        spec = cm.MODELS[row["model"]]
        tiles, z, shape = rounds[(row["participant"], row["round"])]
        assert len(tiles) == row["horizon"] + 1
        params = {name: row[name] for name in spec.param_names}
        ours.append(cm.round_nll(spec, params, shape, tiles, z, fast=fast))
    out = fits[["participant", "model", "horizon", "fold", "nll"]].copy()
    out["ours"] = ours
    out["abs_diff"] = (out["ours"] - out["nll"]).abs()
    return out


def test_published_likelihoods_subset():
    diff = published_differences(SUBSET)
    assert len(diff) == 13 * len(SUBSET) * 8
    assert diff["abs_diff"].max() < TOLERANCE
    one = published_differences(SUBSET[:1], fast=False)
    assert one["abs_diff"].max() < TOLERANCE


@pytest.mark.slow
def test_published_likelihoods_all(request):
    if "slow" not in request.config.getoption("-m"):
        pytest.skip("full validation: run with -m slow")
    for fast in (True, False):
        diff = published_differences(fast=fast)
        assert len(diff) == 13 * 80 * 8  # 12 learning models and local search, 8 folds each
        assert diff.groupby("model").size().eq(640).all()
        worst = diff.groupby("model")["abs_diff"].max()
        print(f"\nfast={fast}: {len(diff)} folds, largest absolute difference {worst.max():.2e}")
        print(worst.to_string(float_format=lambda v: f"{v:.2e}"))
        assert worst.max() < TOLERANCE
