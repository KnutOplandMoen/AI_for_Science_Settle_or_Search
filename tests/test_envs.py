"""The landscape generator: shapes, scaling, determinism and the covariance of the draws."""
from functools import reduce

import numpy as np
import pytest

from pipeline.envs import (
    axis_factor,
    neighbour_correlation,
    rbf_1d,
    sample_gp,
    sample_landscape,
    shuffle_landscape,
)

SHAPES = [(15,), (11, 11), (30, 30), (6, 6, 6), (5, 5, 5, 5)]


def grid_kernel(shape, lam):
    """Covariance matrix of the whole grid in ravel order: Kronecker product over the axes."""
    return reduce(np.kron, [rbf_1d(n, lam) for n in shape])


def test_rbf_1d_values():
    k = rbf_1d(4, 2.0)
    assert k.shape == (4, 4)
    assert np.allclose(np.diag(k), 1.0)
    assert np.allclose(k, k.T)
    assert k[0, 1] == pytest.approx(np.exp(-1 / 8))
    assert k[0, 3] == pytest.approx(np.exp(-9 / 8))


@pytest.mark.parametrize("n, lam", [(11, 1.0), (11, 2.0), (30, 2.0), (30, 4.0)])
def test_axis_factor_reproduces_kernel(n, lam):
    a = axis_factor(n, lam)
    assert np.all(np.isfinite(a))
    assert np.allclose(a @ a.T, rbf_1d(n, lam), atol=1e-9)


def test_axis_factor_has_canonical_signs():
    """Among the components that are (within rounding) the largest of a column, the first is
    positive. A mirrored pair of opposite sign therefore always resolves the same way."""
    for n, lam in [(11, 1.0), (11, 2.0), (6, 1.0), (30, 2.0)]:
        a = axis_factor(n, lam)
        weighted = np.abs(a) > 0
        for column in a.T[weighted.any(axis=0)]:
            magnitude = np.abs(column)
            first = int((magnitude >= magnitude.max() * (1 - 1e-6)).argmax())
            assert column[first] > 0


@pytest.mark.parametrize("n, lam", [(11, 1.0), (11, 2.0), (6, 1.0), (20, 1.0), (30, 2.0)])
def test_axis_factor_does_not_depend_on_the_eigensolver(n, lam, monkeypatch):
    """Eigenvectors come back with arbitrary signs and with rounding that differs between
    linear-algebra libraries. The factor must be the same whichever way they arrive: with
    every sign flipped at random, and from the decomposition of the mirrored matrix (whose
    rounding differs, so mirrored pairs of equal magnitude tie the other way)."""
    reference = axis_factor(n, lam)
    eigh = np.linalg.eigh

    def flipped(matrix):
        values, vectors = eigh(matrix)
        return values, vectors * np.random.default_rng(n).choice([-1.0, 1.0], len(values))

    def mirrored(matrix):
        values, vectors = eigh(matrix[::-1, ::-1].copy())
        return values, vectors[::-1].copy()

    for solver in (flipped, mirrored):
        monkeypatch.setattr(np.linalg, "eigh", solver)
        assert np.allclose(axis_factor(n, lam), reference, rtol=0, atol=1e-9)


@pytest.mark.parametrize("shape", [(11, 11), (6, 6, 6)])
@pytest.mark.parametrize("lam", [1.0, 2.0])
def test_landscape_does_not_depend_on_eigenvector_signs(shape, lam, monkeypatch):
    reference = sample_landscape(shape, lam, np.random.default_rng(3))
    eigh = np.linalg.eigh
    monkeypatch.setattr(np.linalg, "eigh", lambda m: (lambda v, w: (v, -w))(*eigh(m)))
    assert np.allclose(sample_landscape(shape, lam, np.random.default_rng(3)), reference, rtol=0, atol=1e-9)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("lam", [1.0, 2.0])
def test_landscape_shape_and_range(shape, lam):
    f = sample_landscape(shape, lam, np.random.default_rng(1))
    assert f.shape == shape
    assert f.min() == 0.0
    assert f.max() == 1.0
    assert np.all(np.isfinite(f))


def test_same_seed_same_landscape():
    a = sample_landscape((6, 6, 6), 1.0, np.random.default_rng(7))
    b = sample_landscape((6, 6, 6), 1.0, np.random.default_rng(7))
    c = sample_landscape((6, 6, 6), 1.0, np.random.default_rng(8))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_kronecker_factor_equals_full_covariance():
    """Applying the per-axis factors is the same linear map as one factor of the full kernel."""
    shape, lam = (3, 4, 5), 1.5
    factor = reduce(np.kron, [axis_factor(n, lam) for n in shape])
    assert np.allclose(factor @ factor.T, grid_kernel(shape, lam), atol=1e-9)
    noise = np.random.default_rng(0).standard_normal(shape)
    direct = (factor @ noise.ravel()).reshape(shape)
    assert np.allclose(sample_gp(shape, lam, np.random.default_rng(0)), direct, atol=1e-9)


def test_kronecker_sampler_agrees_with_dense_cholesky():
    """Both samplers give draws whose empirical covariance matches the kernel equally well."""
    shape, lam, n = (4, 5), 1.0, 40000
    kernel = grid_kernel(shape, lam)
    rng = np.random.default_rng(11)
    kron = np.stack([sample_gp(shape, lam, rng).ravel() for _ in range(n)])
    dense = rng.standard_normal((n, kernel.shape[0])) @ np.linalg.cholesky(kernel).T
    cov_kron = kron.T @ kron / n
    cov_dense = dense.T @ dense / n
    # Standard error of one covariance entry is at most sqrt(2 / n) = 0.007.
    assert np.abs(cov_kron - kernel).max() < 0.04
    assert np.abs(cov_dense - kernel).max() < 0.04
    assert np.abs(cov_kron - cov_dense).max() < 0.05
    assert np.abs(kron.mean(axis=0)).max() < 0.03


@pytest.mark.parametrize("shape", [(11, 11), (6, 6, 6), (5, 5, 5, 5)])
@pytest.mark.parametrize("lam", [1.0, 2.0])
def test_unscaled_neighbour_correlation_matches_kernel(shape, lam):
    """Before min-max scaling, values at distance 1 correlate at exp(-1 / (2 lam^2))."""
    rng = np.random.default_rng(3)
    draws = [sample_gp(shape, lam, rng) for _ in range(1500)]
    products, squares = [], []
    for f in draws:
        for axis in range(f.ndim):
            products.append(np.mean(np.delete(f, -1, axis=axis) * np.delete(f, 0, axis=axis)))
        squares.append(np.mean(f**2))
    assert np.mean(squares) == pytest.approx(1.0, abs=0.05)
    assert np.mean(products) / np.mean(squares) == pytest.approx(np.exp(-1 / (2 * lam**2)), abs=0.02)


def test_shuffle_keeps_values_and_removes_structure():
    f = sample_landscape((30, 30), 2.0, np.random.default_rng(5))
    g = shuffle_landscape(f, np.random.default_rng(6))
    assert g.shape == f.shape
    assert np.array_equal(np.sort(g.ravel()), np.sort(f.ravel()))
    assert not np.array_equal(g, f)
    assert np.array_equal(g, shuffle_landscape(f, np.random.default_rng(6)))
    assert neighbour_correlation(f) > 0.8
    assert abs(neighbour_correlation(g)) < 0.1


def test_neighbour_correlation_known_cases():
    ramp = np.add.outer(np.arange(5.0), np.arange(5.0))
    checker = np.indices((6, 6)).sum(axis=0) % 2
    assert neighbour_correlation(ramp) > 0.8
    assert neighbour_correlation(checker.astype(float)) == pytest.approx(-1.0)
    assert neighbour_correlation(np.arange(10.0)) == pytest.approx(1.0)


def test_smoother_class_has_higher_neighbour_correlation():
    rng = np.random.default_rng(9)
    rough = np.mean([neighbour_correlation(sample_landscape((11, 11), 1.0, rng)) for _ in range(40)])
    smooth = np.mean([neighbour_correlation(sample_landscape((11, 11), 2.0, rng)) for _ in range(40)])
    assert 0.4 < rough < smooth < 1.0


def test_landscape_needs_a_range_of_values():
    with pytest.raises(ValueError):
        sample_landscape((1,), 1.0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_landscape((1, 1), 2.0, np.random.default_rng(0))
    assert sample_landscape((2,), 1.0, np.random.default_rng(0)).tolist() in ([0.0, 1.0], [1.0, 0.0])
