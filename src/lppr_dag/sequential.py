"""Sequential baseline: freeze H0, project, then NMF on the residual.

This is the fast alternative to the joint model.  It is deliberately
simple: non-negative matrix factorisation of the treated residual with
Lee-Seung multiplicative updates, followed by an NNLS refit of the usage.
The comparison in :mod:`lppr_dag.loo` evaluates both approaches with the
same held-out negative-binomial likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from lppr_dag.residual import project_onto_h0


@dataclass(frozen=True)
class SequentialFit:
    """Loadings and usage of the sequential baseline."""

    d_h: np.ndarray
    """``L x G`` non-negative novel loadings."""
    v: np.ndarray
    """``C x L`` usage; zero for unperturbed cells."""
    residual: np.ndarray
    """``C x G`` residual used for the factorisation."""
    phi: float
    """Moment-based negative-binomial dispersion estimate."""


def nmf(
    matrix: np.ndarray,
    n_components: int,
    *,
    n_iter: int = 300,
    seed: int = 0,
    tolerance: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Lee-Seung NMF of a non-negative matrix.

    Returns ``(w, h)`` with ``w`` of shape ``m x k`` and ``h`` of shape
    ``k x n`` such that ``w @ h`` approximates ``matrix``.
    """
    matrix = np.asarray(matrix, dtype=float)
    if np.any(matrix < 0.0):
        raise ValueError("NMF needs a non-negative matrix")
    m, n = matrix.shape
    rng = np.random.default_rng(seed)
    w = rng.gamma(shape=2.0, scale=1.0, size=(m, n_components)) + 0.1
    h = rng.gamma(shape=2.0, scale=1.0, size=(n_components, n)) + 0.1
    eps = 1e-12
    previous = np.inf
    floor = 1e-12
    for _ in range(n_iter):
        h *= (w.T @ matrix) / (w.T @ w @ h + eps)
        np.maximum(h, floor, out=h)
        w *= (matrix @ h.T) / (w @ h @ h.T + eps)
        np.maximum(w, floor, out=w)
        error = np.linalg.norm(matrix - w @ h)
        if previous - error < tolerance * max(1.0, previous):
            break
        previous = error
    return w, h


def fit_sequential(
    counts: np.ndarray,
    size_factor: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    n_novel: int,
    *,
    n_iter: int = 300,
    seed: int = 0,
) -> SequentialFit:
    """Project treated cells onto H0 and factorise the residual.

    Parameters
    ----------
    counts
        ``C x G`` counts.
    size_factor
        ``C`` size factors.
    treated
        ``C`` boolean mask.
    h0
        ``K x G`` baseline loadings.
    n_novel
        Number of novel programmes.
    n_iter
        NMF iterations.
    seed
        NMF initialisation seed.

    Returns
    -------
    SequentialFit
    """
    treated = np.asarray(treated, dtype=bool)
    projection = project_onto_h0(np.asarray(counts, dtype=float), size_factor, h0)
    residual = projection.residual
    w, h = nmf(residual[treated], n_novel, n_iter=n_iter, seed=seed)

    v = np.zeros((counts.shape[0], n_novel))
    for row, cell in enumerate(np.flatnonzero(treated)):
        u, _ = nnls(h.T, residual[cell])
        v[cell] = u
    # Normalise the scale ambiguity into the loadings.
    totals = v.sum(axis=0)
    totals[totals == 0.0] = 1.0
    d_h = h * totals[:, None]
    v = v / totals

    # Method-of-moments dispersion from the residual mean and variance.
    mean = residual[treated].mean()
    variance = residual[treated].var()
    phi = float(mean**2 / max(variance - mean, 1e-6)) if mean > 0 else 1.0
    return SequentialFit(d_h=d_h, v=v, residual=residual, phi=phi)
