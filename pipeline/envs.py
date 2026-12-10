"""Reward landscapes: Gaussian-process draws on a grid of any shape and dimension, and
single-peak landscapes (`sample_peak`) as a controlled environment.

A landscape is an array with one value in [0, 1] per tile of the grid. It is one draw from a
zero-mean Gaussian process with the radial basis function (RBF) kernel

    k(x, x') = exp(-||x - x'||^2 / (2 lam^2)),

evaluated at the integer grid points and then min-max scaled, so that the lowest tile is
exactly 0 and the highest exactly 1. The length-scale ``lam`` sets how similar nearby tiles
are: values at distance 1 correlate at ``exp(-1 / (2 lam^2))`` before scaling. This is how the
environments of Wu et al. (2018) were made.

The RBF kernel is a product of one factor per axis, so the covariance matrix of the whole
grid is the Kronecker product of one small matrix per axis. A draw is obtained by applying a
square-root factor of each small matrix along its own axis of a standard-normal array. That
is an exact draw from the same distribution as a factorisation of the full covariance, and it
stays cheap for large and high-dimensional grids.
"""
from __future__ import annotations

import numpy as np


def rbf_1d(n: int, lam: float) -> np.ndarray:
    """RBF kernel matrix ``exp(-d^2 / (2 lam^2))`` of the points ``0..n-1`` on a line."""
    x = np.arange(n, dtype=float)
    return np.exp(-((x[:, None] - x[None, :]) ** 2) / (2.0 * lam**2))


SIGN_TOLERANCE = 1e-6  # relative; components this close to the largest count as equally large


def axis_factor(n: int, lam: float) -> np.ndarray:
    """Matrix ``A`` with ``A @ A.T == rbf_1d(n, lam)``, from an eigendecomposition.

    Smooth kernels on long axes are numerically singular: a Cholesky factorisation fails on
    them and some computed eigenvalues are tiny negative numbers, which are clipped to zero.

    The sign of an eigenvector is arbitrary and differs between linear-algebra libraries, so
    it is fixed here: the largest-magnitude component is made positive. The kernel matrix is
    symmetric under reversal of the axis, so every eigenvector is its own mirror image or the
    negative of it. In the second case the largest magnitude occurs twice, at mirrored
    positions and with opposite signs, and which of the two is found larger is rounding
    noise that differs between machines. Therefore all components within `SIGN_TOLERANCE` of
    the largest count as equally large and the first of them (lowest index) decides. With
    that, a seed gives the same landscape on every machine up to rounding error in the last
    digits (far below the rounding of payoffs to whole numbers).

    Checked for the length-scales in use (1 and 2) on axes of up to 60 tiles: factors from
    different solvers agree to 1e-12. For smoother kernels on long axes (length-scale 3 on 30
    tiles, 4 on 20 or more) the eigenvectors of the smallest eigenvalues are themselves not
    determined to that precision and factors differ by up to 1e-5 between solvers; pin and
    compare landscapes before using such a class on more than one machine.
    """
    values, vectors = np.linalg.eigh(rbf_1d(n, lam))
    magnitude = np.abs(vectors)
    first = (magnitude >= magnitude.max(axis=0) * (1.0 - SIGN_TOLERANCE)).argmax(axis=0)
    decisive = vectors[first, np.arange(n)]
    vectors = vectors * np.where(decisive < 0, -1.0, 1.0)
    return vectors * np.sqrt(np.clip(values, 0.0, None))


def sample_gp(shape: tuple[int, ...], lam: float, rng: np.random.Generator) -> np.ndarray:
    """One unscaled draw from the zero-mean GP with the product RBF kernel on the grid."""
    f = rng.standard_normal(shape)
    for axis, n in enumerate(shape):
        f = np.moveaxis(np.tensordot(axis_factor(n, lam), f, axes=(1, axis)), 0, axis)
    return f


def sample_landscape(shape: tuple[int, ...], lam: float, rng: np.random.Generator) -> np.ndarray:
    """One landscape of the given shape: a GP draw min-max scaled to [0, 1].

    A grid with a single tile has no lowest and highest value to scale between and raises
    `ValueError`, as would a draw whose values are all equal.
    """
    f = sample_gp(tuple(shape), float(lam), rng)
    low, high = f.min(), f.max()
    if not high > low:
        raise ValueError(f"a landscape of shape {tuple(shape)} has no range of values to scale")
    return (f - low) / (high - low)


def sample_peak(shape: tuple[int, ...], width: float, rng: np.random.Generator) -> np.ndarray:
    """One landscape with a single peak: a Gaussian bump, min-max scaled to [0, 1].

    The centre is one tile, drawn uniformly over the grid, and the value of a tile at
    distance d from it (straight-line distance in tiles) is ``exp(-d^2 / (2 width^2))``
    before scaling. The value falls with distance from the centre in every direction, so
    there is one maximum and no other local maximum, and the best search is known: move
    uphill, then stay. `width` plays the role of the length-scale of a Gaussian-process
    landscape (the bump has the shape of the RBF kernel), which makes a Gaussian process
    with that length-scale the natural reference predictor for the class.

    This kind of landscape is not from Wu et al. (2018); it is a controlled environment in
    which a search strategy can be read off the clicks.
    """
    shape = tuple(int(n) for n in shape)
    centre = [int(rng.integers(n)) for n in shape]
    squared = np.zeros(shape)
    for axis, (n, c) in enumerate(zip(shape, centre)):
        along = (np.arange(n, dtype=float) - c) ** 2
        squared = squared + along.reshape([n if a == axis else 1 for a in range(len(shape))])
    f = np.exp(-squared / (2.0 * float(width) ** 2))
    low, high = f.min(), f.max()
    return (f - low) / (high - low)


GENERATORS = {"gp": sample_landscape, "peak": sample_peak}
"""How the landscapes of a task are drawn, by name: `generator(shape, parameter, rng)`. The
parameter of a class is the length-scale for "gp" and the width of the bump for "peak"."""


def shuffle_landscape(f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same values in a random arrangement.

    The control condition without spatial structure: the distribution of rewards is
    unchanged, but a tile's value says nothing about its neighbours.
    """
    return rng.permutation(f.ravel()).reshape(f.shape)


def neighbour_correlation(f: np.ndarray) -> float:
    """Pearson correlation between the values of all pairs of tiles at grid distance 1.

    A descriptive check of spatial structure: clearly positive for a GP landscape (higher for
    a larger length-scale), near zero for a shuffled one.
    """
    first, second = [], []
    for axis in range(f.ndim):
        first.append(np.delete(f, -1, axis=axis).ravel())
        second.append(np.delete(f, 0, axis=axis).ravel())
    return float(np.corrcoef(np.concatenate(first), np.concatenate(second))[0, 1])
