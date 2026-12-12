"""Rotation non-identifiability of loading/usage factorisations.

For a count model with mean ``mu = S W`` the likelihood depends on the two
factors only through their product.  If ``Q`` is invertible and both
``S Q`` and ``Q^{-1} W`` stay admissible (non-negative usage, finite
loadings), then ``(S, W)`` and ``(S Q, Q^{-1} W)`` have exactly the same
likelihood.  With ``Q`` orthogonal the rotation is easy to exhibit:

- a combined rotation mixes baseline and novel loadings, so the split
  between ``H0`` and ``dH`` is not identified by the likelihood;
- a novel-block rotation mixes novel programmes, and since it is a linear
  combination of rows it preserves orthogonality to ``H0``.  The
  spike-and-slab novelty prior, not the constraint alone, is what breaks
  this second symmetry.

The Dirichlet prior on ``V`` and the simplex constraint fix the column sums
of the mixing matrix, which is why :func:`novel_rotation` uses a
column-stochastic ``M^{-1}``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln


def loading_loglik(
    counts: np.ndarray,
    size_factor: np.ndarray,
    loadings: np.ndarray,
    usage: np.ndarray,
    phi: float,
) -> float:
    """Negative-binomial log likelihood of ``counts`` under ``S W``.

    ``counts`` is ``C x G``, ``usage`` is ``C x M``, ``loadings`` is
    ``M x G`` and ``phi`` is the dispersion.
    """
    counts = np.asarray(counts, dtype=float)
    mu = np.asarray(size_factor)[:, None] * (np.asarray(usage) @ np.asarray(loadings))
    total = 0.0
    for value, mean in zip(counts.ravel(), mu.ravel(), strict=True):
        if mean <= 0.0:
            if value > 0.0:
                return -np.inf
            continue
        total += (
            gammaln(value + phi)
            - gammaln(phi)
            - gammaln(value + 1.0)
            + phi * np.log(phi / (phi + mean))
            + value * np.log(mean / (phi + mean))
        )
    return float(total)


def combined_rotation(
    loadings: np.ndarray,
    usage: np.ndarray,
    *,
    angle: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate both factors by a small orthogonal ``Q``.

    Returns ``(Q W, S Q^T)`` so the product is unchanged.  ``angle`` must be
    small enough that the rotated usage stays non-negative; the caller
    checks that.
    """
    loadings = np.asarray(loadings, dtype=float)
    usage = np.asarray(usage, dtype=float)
    n = loadings.shape[0]
    skew = rng.normal(size=(n, n))
    skew = (skew - skew.T) / np.sqrt(2.0)
    q = expm(angle * skew)
    return q @ loadings, usage @ q.T


def novel_rotation(
    d_h: np.ndarray,
    v: np.ndarray,
    *,
    mixing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mix two novel programmes while keeping ``V dH`` and the simplex.

    ``M^{-1} = [[1 - a, a], [a, 1 - a]]`` has unit column sums, so
    ``V' = V M^{-1}`` stays on the simplex, and ``dH' = M dH`` keeps
    ``V' dH' = V dH``.  Orthogonality to ``H0`` is preserved because
    ``dH'`` is a linear combination of rows of ``dH``.

    Parameters
    ----------
    d_h
        ``L x G`` novel loadings with ``L >= 2``; the first two rows are
        mixed.
    v
        ``C x L`` usage.
    mixing
        ``a`` in ``[0, 0.5)``; 0 is the identity.

    Raises
    ------
    ValueError
        If ``mixing`` is outside ``[0, 0.5)`` or fewer than two programmes
        are supplied.
    """
    d_h = np.asarray(d_h, dtype=float)
    v = np.asarray(v, dtype=float)
    if d_h.shape[0] < 2:
        raise ValueError("novel_rotation needs at least two programmes")
    if not 0.0 <= mixing < 0.5:
        raise ValueError("mixing must be in [0, 0.5)")
    m_inv = np.eye(d_h.shape[0])
    m_inv[0, 0] = m_inv[1, 1] = 1.0 - mixing
    m_inv[0, 1] = m_inv[1, 0] = mixing
    m = np.linalg.inv(m_inv)
    return m @ d_h, v @ m_inv


def rotation_demo(
    counts: np.ndarray,
    size_factor: np.ndarray,
    loadings: np.ndarray,
    usage: np.ndarray,
    phi: float,
    *,
    angle: float,
    rng: np.random.Generator,
) -> dict[str, float | np.ndarray]:
    """Numerically verify that a combined rotation preserves the likelihood."""
    rotated_loadings, rotated_usage = combined_rotation(
        loadings, usage, angle=angle, rng=rng
    )
    return {
        "loadings": rotated_loadings,
        "usage": rotated_usage,
        "likelihood": loading_loglik(counts, size_factor, loadings, usage, phi),
        "rotated_likelihood": loading_loglik(
            counts, size_factor, rotated_loadings, rotated_usage, phi
        ),
        "min_usage": float(rotated_usage.min()),
    }
