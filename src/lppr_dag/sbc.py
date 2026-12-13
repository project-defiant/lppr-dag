"""Simulation-based calibration: rank statistics, uniformity and coverage.

The functions here implement the parts of SBC that are independent of the
model: the rank of a true value among posterior draws, the rank histogram,
the chi-square uniformity test, central-interval coverage and the isometric
log-ratio (ILR) transform used by the composition posterior predictive check.
A calibrated posterior has uniform ranks; a rank histogram piled up at the
edges is over-confident, a dome in the middle is over-dispersed.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def rank_statistic(
    draws: np.ndarray, truth: float, rng: np.random.Generator | None = None
) -> float:
    """Rank of ``truth`` among ``draws``, in ``[0, n_draws]``.

    Ties are broken uniformly at random: with ``T`` draws exactly equal to the
    truth, the rank is ``below + Uniform{0, ..., T}``. The mid-rank
    ``below + T / 2`` is not uniform for a discrete or point-mass posterior and
    biases the SBC histogram, so a generator should be supplied for
    reproducibility; the same generator state gives the same rank.
    """
    draws = np.asarray(draws, dtype=np.float64)
    below = int(np.count_nonzero(draws < truth))
    ties = int(np.count_nonzero(draws == truth))
    if ties == 0:
        return float(below)
    rng = np.random.default_rng() if rng is None else rng
    return float(below + rng.integers(0, ties + 1))


def rank_histogram(ranks: np.ndarray, n_draws: int, n_bins: int = 10) -> np.ndarray:
    """Histogram of ranks in ``[0, n_draws]``; missing ranks are dropped.

    The ``n_draws + 1`` possible ranks are split into ``n_bins`` equal bins on
    ``[0, n_draws + 1)``, so a uniform rank distribution gives equal expected
    counts.
    """
    ranks = np.asarray(ranks, dtype=np.float64)
    ranks = ranks[np.isfinite(ranks)]
    bins = np.floor(ranks * n_bins / (n_draws + 1.0)).astype(int)
    bins = np.clip(bins, 0, n_bins - 1)
    return np.bincount(bins, minlength=n_bins)


def chi_square_uniformity(
    ranks: np.ndarray, n_draws: int, n_bins: int = 10
) -> tuple[np.ndarray, float]:
    """Chi-square test of rank uniformity.

    Returns the rank histogram and the p-value. With fewer than five expected
    counts per bin the test has no power and the p-value is ``nan``.
    """
    histogram = rank_histogram(ranks, n_draws, n_bins)
    total = int(histogram.sum())
    expected = total / n_bins
    if total == 0 or expected < 5.0:
        return histogram, float("nan")
    statistic = float(np.sum((histogram - expected) ** 2 / expected))
    return histogram, float(chi2.sf(statistic, n_bins - 1))


def interval_covered(draws: np.ndarray, truth: float, level: float) -> bool:
    """Whether ``truth`` lies in the central equal-tailed ``level`` interval."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    tail = (1.0 - level) / 2.0
    lower, upper = np.quantile(np.asarray(draws, dtype=np.float64), [tail, 1.0 - tail])
    return bool(lower <= truth <= upper)


def coverage_rate(draws: np.ndarray, truths: np.ndarray, level: float) -> float:
    """Empirical coverage over simulations.

    ``draws`` is ``n_sims x n_draws`` for one parameter and ``truths`` is
    ``n_sims``; rows with no draws are ignored.
    """
    draws = np.asarray(draws, dtype=np.float64)
    truths = np.asarray(truths, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] != truths.size:
        raise ValueError("draws must be n_sims x n_draws with one truth per row")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    tail = (1.0 - level) / 2.0
    lower = np.nanquantile(draws, tail, axis=1)
    upper = np.nanquantile(draws, 1.0 - tail, axis=1)
    covered = (lower <= truths) & (truths <= upper)
    valid = np.isfinite(lower) & np.isfinite(upper)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(covered[valid]))


def pack_constrained(params: dict[str, np.ndarray]) -> np.ndarray:
    """Flatten constrained baseline parameters to the unconstrained vector.

    Inverse of the gauge-fixed parameter expansion: ``u`` becomes log ratios
    against the last programme, ``gamma`` its free ``(k-1) x (t-1)`` block,
    ``mu0``/``phi0``/``eps0`` their first ``k-1`` rows and ``phi`` its log.
    """
    u = np.asarray(params["u"], dtype=np.float64)
    n_programmes = u.shape[1]
    gamma = np.asarray(params["gamma"], dtype=np.float64)
    return np.concatenate(
        [
            (np.log(u[:, : n_programmes - 1]) - np.log(u[:, n_programmes - 1 :])).ravel(),
            gamma[: n_programmes - 1, : gamma.shape[1] - 1].ravel(),
            np.asarray(params["zeta"], dtype=np.float64).ravel(),
            np.asarray(params["mu0"], dtype=np.float64)[: n_programmes - 1],
            np.asarray(params["phi0"], dtype=np.float64)[: n_programmes - 1],
            np.asarray(params["psi0"], dtype=np.float64).ravel(),
            np.asarray(params["eps0"], dtype=np.float64)[: n_programmes - 1].ravel(),
            [np.log(float(params["phi"]))],
        ]
    )


def permute_programmes(
    params: dict[str, np.ndarray], permutation: tuple[int, ...] | list[int]
) -> dict[str, np.ndarray]:
    """Relabel the exchangeable programmes of a constrained parameter set.

    ``permutation[j]`` is the old label of new programme ``j``; programme rows
    (``h0``, ``gamma``, ``zeta``, ``mu0``, ``phi0``, ``psi0``, ``eps0``) and
    the usage columns are reordered together.
    """
    permutation = np.asarray(permutation, dtype=int)
    n_programmes = permutation.size
    if sorted(permutation.tolist()) != list(range(n_programmes)):
        raise ValueError("permutation must contain every programme label once")
    out = dict(params)
    for key in ("h0", "gamma", "zeta", "mu0", "phi0", "psi0", "eps0"):
        if key in params:
            array = np.asarray(params[key])
            if array.ndim and array.shape[0] == n_programmes:
                out[key] = array[permutation]
    out["u"] = np.asarray(params["u"])[:, permutation]
    return out


def match_programme_labels(
    draw: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    max_permutations: int = 5040,
) -> tuple[int, ...]:
    """Best programme relabelling of ``draw`` onto ``truth``.

    The score sums the cosine similarity of the ``h0`` rows and of the ``u``
    columns, which identifies the exchangeable mixture labels. The search is
    exhaustive up to ``max_permutations``.
    """
    from itertools import permutations

    h0_draw = np.asarray(draw["h0"], dtype=np.float64)
    u_draw = np.asarray(draw["u"], dtype=np.float64)
    h0_truth = np.asarray(truth["h0"], dtype=np.float64)
    u_truth = np.asarray(truth["u"], dtype=np.float64)
    k = h0_draw.shape[0]
    candidates = permutations(range(k))
    best_score = -np.inf
    best = tuple(range(k))
    for count, permutation in enumerate(candidates):
        if count >= max_permutations:
            break
        score = 0.0
        for j in range(k):
            a = h0_draw[permutation[j]]
            b = h0_truth[j]
            denominator = np.linalg.norm(a) * np.linalg.norm(b)
            if denominator > 0.0:
                score += float(np.dot(a, b) / denominator)
            a = u_draw[:, permutation[j]]
            b = u_truth[:, j]
            denominator = np.linalg.norm(a) * np.linalg.norm(b)
            if denominator > 0.0:
                score += float(np.dot(a, b) / denominator)
        if score > best_score:
            best_score = score
            best = permutation
    return best


def _helmert_basis(n_parts: int) -> np.ndarray:
    """Orthonormal, zero-sum contrast basis of ``n_parts`` parts."""
    basis = np.zeros((n_parts, n_parts - 1))
    for column in range(n_parts - 1):
        size = column + 1
        basis[:size, column] = 1.0 / np.sqrt(size * (size + 1.0))
        basis[size, column] = -size / np.sqrt(size * (size + 1.0))
    return basis


def _closure(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    total = values.sum(axis=-1, keepdims=True)
    if np.any(total <= 0.0):
        raise ValueError("composition parts must be positive")
    return values / total


def ilr(values: np.ndarray) -> np.ndarray:
    """Isometric log-ratio coordinates of a composition.

    ``values`` is ``(..., n_parts)``; the last axis is closed to a simplex and
    mapped to ``n_parts - 1`` orthonormal coordinates.
    """
    values = _closure(values)
    if np.any(values <= 0.0):
        raise ValueError("composition parts must be strictly positive")
    basis = _helmert_basis(values.shape[-1])
    return np.log(values) @ basis


def ilr_inv(coordinates: np.ndarray) -> np.ndarray:
    """Inverse of :func:`ilr`: coordinates back to a simplex."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    basis = _helmert_basis(coordinates.shape[-1] + 1)
    log_parts = coordinates @ basis.T
    log_parts -= log_parts.max(axis=-1, keepdims=True)
    parts = np.exp(log_parts)
    return parts / parts.sum(axis=-1, keepdims=True)
