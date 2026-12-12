"""Residual construction: project treated cells onto H0 by NNLS.

The novel stage only sees what the baseline programmes cannot explain.  For
each treated cell we solve

    u_hat[c] = argmin_{u >= 0} || y[c] / s[c] - u H0 ||

with non-negative least squares, form the baseline fit ``s[c] * u_hat H0``
and keep the positive part of the difference:

    R[c, g] = max(0, Y[c, g] - s[c] * (u_hat[c] H0)[g]).

Why the residual is not simply noise
------------------------------------
Write the true treated expression as ``Y = s (U* H0 + V dH) + eps``.  Then

    R_raw = Y - s u_hat H0 = s V dH + s (U* - u_hat) H0 + eps.

The middle term is the projection error, and it does not vanish: NNLS
only guarantees that the residual is orthogonal to the *active* columns of
H0 (the KKT conditions), not that ``u_hat = U*``.  On the active set
``A`` the estimator is ``u_A = (H_A H_A^T)^{-1} H_A y / s`` with covariance

    Cov(u_A) = (sigma^2 / s^2) (H_A H_A^T)^{-1},

so the projection error propagates into the residual with covariance
``s^2 H0^T Cov(u) H0``.  :func:`propagate_error` reports that first-order
propagation next to the observation noise; it is the standard error of the
*unclipped* residual.

Clipping at zero adds a one-sided correction: entries whose raw residual is
negative are reported as zero, which biases the residual mean upward near
zero.  ``clipped_fraction`` and ``kkt_violation`` measure the two
approximations so a caller can decide whether the residual is trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


@dataclass(frozen=True)
class ResidualFit:
    """NNLS projection of the treated cells onto ``H0``."""

    usage: np.ndarray
    """``C x K`` non-negative usage estimates."""
    fitted: np.ndarray
    """``C x G`` baseline fit in count space, ``s[c] * (u_hat H0)``."""
    raw_residual: np.ndarray
    """``C x G`` signed difference ``counts - fitted``."""
    residual: np.ndarray
    """``C x G`` reported residual, the positive part of ``raw_residual``."""
    clipped_fraction: float
    """Fraction of entries whose raw residual was negative and clipped."""
    kkt_violation: float
    """Largest KKT violation over cells (zero up to solver tolerance)."""


@dataclass(frozen=True)
class ErrorPropagation:
    """First-order uncertainty of the NNLS projection."""

    usage_se: np.ndarray
    """``C x K`` standard error of the usage estimate (zero off the active set)."""
    residual_sd: np.ndarray
    """``C x G`` standard deviation of the unclipped residual."""


def project_onto_h0(
    counts: np.ndarray,
    size_factor: np.ndarray,
    h0: np.ndarray,
) -> ResidualFit:
    """Project each cell onto the baseline programmes by NNLS.

    Parameters
    ----------
    counts
        ``C x G`` non-negative expression counts.
    size_factor
        ``C`` positive size factors.
    h0
        ``K x G`` baseline programme loadings.

    Returns
    -------
    ResidualFit

    Raises
    ------
    ValueError
        If the shapes disagree, the counts are negative, or the size
        factors are not positive and finite.
    """
    counts = np.asarray(counts, dtype=float)
    size_factor = np.asarray(size_factor, dtype=float)
    h0 = np.asarray(h0, dtype=float)
    _validate(counts, size_factor, h0)
    n_cells, n_genes = counts.shape
    n_programmes = h0.shape[0]

    design = h0.T
    usage = np.zeros((n_cells, n_programmes))
    fitted = np.zeros_like(counts)
    raw_residual = np.zeros_like(counts)
    violation = 0.0
    for c in range(n_cells):
        target = counts[c] / size_factor[c]
        u, _ = nnls(design, target)
        usage[c] = u
        fitted[c] = size_factor[c] * (u @ h0)
        raw_residual[c] = counts[c] - fitted[c]
        gradient = h0 @ (u @ h0 - target)
        active = u > 0.0
        cell_violation = np.max(
            np.where(active, np.abs(gradient), np.maximum(-gradient, 0.0)),
            initial=0.0,
        )
        violation = max(violation, float(cell_violation))

    # Count clipping below a numerical tolerance: a noiseless projection
    # leaves residuals at the 1e-15 level, which must not be reported as
    # clipped mass.
    tolerance = 1e-12 * max(1.0, float(np.abs(counts).max()))
    clipped = raw_residual < -tolerance
    return ResidualFit(
        usage=usage,
        fitted=fitted,
        raw_residual=raw_residual,
        residual=np.clip(raw_residual, 0.0, None),
        clipped_fraction=float(clipped.mean()) if clipped.size else 0.0,
        kkt_violation=violation,
    )


def propagate_error(
    fit: ResidualFit,
    h0: np.ndarray,
    size_factor: np.ndarray,
    noise_variance: float | np.ndarray,
) -> ErrorPropagation:
    """Propagate observation noise through the NNLS projection.

    On the active set of each cell ``Cov(u) = (sigma^2 / s^2) (H_A H_A^T)^{-1}``;
    off it the non-negativity constraint pins the coefficient at zero and the
    first-order variance is zero.  The residual variance is

        Var(R) = sigma^2 + s^2 diag(H0^T Cov(u) H0).

    Parameters
    ----------
    fit
        Output of :func:`project_onto_h0`.
    h0
        ``K x G`` baseline loadings.
    size_factor
        ``C`` size factors.
    noise_variance
        Observation variance, scalar or one value per gene.

    Returns
    -------
    ErrorPropagation
    """
    h0 = np.asarray(h0, dtype=float)
    size_factor = np.asarray(size_factor, dtype=float)
    n_cells = fit.usage.shape[0]
    n_genes = h0.shape[1]
    sigma2 = np.broadcast_to(np.asarray(noise_variance, dtype=float), (n_genes,))
    if np.any(sigma2 < 0.0):
        raise ValueError("noise_variance must be non-negative")

    usage_se = np.zeros_like(fit.usage)
    residual_sd = np.zeros((n_cells, n_genes))
    for c in range(n_cells):
        active = fit.usage[c] > 0.0
        cov_u = np.zeros((h0.shape[0], h0.shape[0]))
        if np.any(active):
            h_active = h0[active]
            gram = h_active @ h_active.T
            cov_active = (sigma2.mean() / size_factor[c] ** 2) * np.linalg.inv(gram)
            idx = np.flatnonzero(active)
            cov_u[np.ix_(idx, idx)] = cov_active
            usage_se[c, active] = np.sqrt(np.diag(cov_active))
        residual_var = sigma2 + size_factor[c] ** 2 * np.diag(h0.T @ cov_u @ h0)
        residual_sd[c] = np.sqrt(np.maximum(residual_var, 0.0))
    return ErrorPropagation(usage_se=usage_se, residual_sd=residual_sd)


def _validate(counts: np.ndarray, size_factor: np.ndarray, h0: np.ndarray) -> None:
    if counts.ndim != 2:
        raise ValueError(f"counts must be two-dimensional, got shape {counts.shape}")
    if h0.ndim != 2:
        raise ValueError(f"h0 must be two-dimensional, got shape {h0.shape}")
    if counts.shape[1] != h0.shape[1]:
        raise ValueError(
            f"counts have {counts.shape[1]} genes but h0 has {h0.shape[1]}"
        )
    if size_factor.shape != (counts.shape[0],):
        raise ValueError(
            f"size_factor must have length {counts.shape[0]}, got {size_factor.shape}"
        )
    if not np.all(np.isfinite(size_factor)) or np.any(size_factor <= 0.0):
        raise ValueError("size_factor must be finite and positive")
    if not np.all(np.isfinite(counts)):
        raise ValueError("counts must be finite")
    if np.any(counts < 0.0):
        raise ValueError("counts must be non-negative")
    if not np.all(np.isfinite(h0)):
        raise ValueError("h0 must be finite")
