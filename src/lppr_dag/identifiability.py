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
from scipy.linalg import expm, qr
from scipy.optimize import linear_sum_assignment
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


def principal_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Principal angles between the row spaces of ``a`` and ``b``, in degrees.

    The angles are the arccosines of the singular values of ``Qa Qb^T`` for
    orthonormal bases ``Qa`` and ``Qb``; the result has length
    ``min(rank(a), rank(b))`` and is sorted from smallest to largest.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("principal_angles needs two matrices")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"row spaces live in different dimensions: {a.shape[1]} and {b.shape[1]}"
        )
    qa = _row_basis(a)
    qb = _row_basis(b)
    cosines = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))


def _row_basis(matrix: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the row space, truncated to the numerical rank."""
    _, singular, right = np.linalg.svd(matrix, full_matrices=False)
    if singular.size == 0:
        return np.zeros((matrix.shape[1], 0))
    tolerance = singular[0] * max(matrix.shape) * np.finfo(float).eps
    rank = int(np.sum(singular > tolerance))
    return right[:rank].T


def match_programmes(
    estimated: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Match rows of ``estimated`` to rows of ``truth`` by absolute cosine.

    Because a programme is only identified up to scale and sign, the
    similarity is ``|cos|``.  The assignment maximises the total similarity
    (Hungarian algorithm).

    Returns
    -------
    tuple
        ``(assignment, correlations)`` with ``assignment[l]`` the truth row
        matched to estimated row ``l`` and ``correlations[l]`` the signed
        cosine between them.  A row without a match (more estimated rows than
        truth rows) gets ``assignment[l] = -1`` and ``correlations[l] = NaN``.
    """
    estimated = np.asarray(estimated, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if estimated.ndim != 2 or truth.ndim != 2:
        raise ValueError("match_programmes needs two matrices")
    if estimated.shape[1] != truth.shape[1]:
        raise ValueError("estimated and truth must have the same genes")
    norm_est = np.linalg.norm(estimated, axis=1, keepdims=True)
    norm_true = np.linalg.norm(truth, axis=1, keepdims=True)
    cosine = (estimated @ truth.T) / np.maximum(norm_est @ norm_true.T, 1e-300)
    rows, cols = linear_sum_assignment(-np.abs(cosine))
    # Rectangular problems match only min(n_estimated, n_truth) pairs; the
    # remaining estimated rows are explicitly unmatched, never uninitialised.
    assignment = np.full(estimated.shape[0], -1, dtype=np.int64)
    correlations = np.full(estimated.shape[0], np.nan)
    assignment[rows] = cols
    correlations[rows] = cosine[rows, cols]
    return assignment, correlations


def pivot_genes(d_h: np.ndarray) -> np.ndarray:
    """Anchor genes for the triangular gauge, one per programme.

    Column-pivoted QR of ``d_h.T`` orders the genes by how much new direction
    each adds to the row space; the first ``L`` pivots make the ``L x L``
    loading block invertible.
    """
    d_h = np.asarray(d_h, dtype=float)
    if d_h.ndim != 2:
        raise ValueError("pivot_genes needs a matrix")
    # Column-pivoted QR of dH itself: the pivots index genes, the columns.
    _, _, pivots = qr(d_h, mode="economic", pivoting=True)
    return np.asarray(pivots[: d_h.shape[0]], dtype=np.int64)


def triangular_pin(
    d_h: np.ndarray,
    v: np.ndarray,
    *,
    pivots: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate ``(d_h, v)`` to the triangular gauge at the pivot genes.

    Finds the transform ``M`` with ``d_h' = M d_h`` lower triangular (with
    positive diagonal) on the pivot columns and ``v' = v M^{-1}``, so the
    fitted mean ``v' d_h' = v d_h`` is unchanged.  The novel-block rotation
    ``d_h' = M d_h``, ``v' = v M^{-1}`` is exactly the non-identifiability of
    :func:`novel_rotation`; pinning fixes a representative of that orbit.

    The pin is a diagnostic gauge, not a model reparameterisation: ``v'``
    rows are not guaranteed to stay on the simplex, which is why the
    experiments report the fraction of negative usage entries it produces.

    Parameters
    ----------
    d_h
        ``L x G`` novel loadings.
    v
        ``C x L`` usage.
    pivots
        ``L`` anchor genes; defaults to :func:`pivot_genes`.

    Raises
    ------
    ValueError
        If the pivot block is singular.
    """
    d_h = np.asarray(d_h, dtype=float)
    v = np.asarray(v, dtype=float)
    if d_h.ndim != 2 or v.ndim != 2:
        raise ValueError("triangular_pin needs two matrices")
    if v.shape[1] != d_h.shape[0]:
        raise ValueError("d_h has a different number of programmes than v")
    n_novel = d_h.shape[0]
    pivots = pivot_genes(d_h) if pivots is None else np.asarray(pivots, dtype=np.int64)
    if pivots.shape != (n_novel,):
        raise ValueError(f"pivots must have length {n_novel}, got {pivots.shape}")
    block = d_h[:, pivots]
    if np.linalg.matrix_rank(block) < n_novel:
        raise ValueError("the pivot block is singular; choose different pivots")
    triangular = np.tril(block)
    # Positive diagonal: a sign flip of a programme is absorbed by its usage.
    signs = np.sign(np.diag(triangular))
    signs[signs == 0.0] = 1.0
    triangular = np.diag(signs) @ triangular
    transform = triangular @ np.linalg.inv(block)
    return transform @ d_h, v @ np.linalg.inv(transform)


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
