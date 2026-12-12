"""Spike-and-slab annotation prior and enrichment readout.

The prior on one programme's annotation weights is

.. math::

    \\psi_a \\mid z_a = 1 \\sim N(0, \\tau^2), \\qquad
    \\psi_a \\mid z_a = 0 = 0, \\qquad
    z_a \\sim \\mathrm{Bernoulli}(\\pi),

which is the sparse slab used in ``docs/dag.md`` for
``log H[k, g] = phi_k + sum_a psi[k, a] A[g, a] + eps[k, g]``.  The Rust
kernel in ``crates/lppr-core`` evaluates the log density and gradient; this
module provides the posterior readout used for reporting.

The readout is a single-site Gibbs sampler for the regression of a
programme's log loadings on the columns of ``A``.  Two details matter for
honest enrichment claims:

- **guards**: columns marked as guards are always included and are not
  reported.  Candidate columns are residualised against the guards (and the
  intercept) before sampling, so a programme dominated by mitochondrial
  genes cannot make every oxidative term look enriched: any term that is a
  subset of the mitochondrion set has no variation left, and partially
  overlapping terms are judged only on the part the guards do not explain.
- **screening**: with more terms than ``max_terms``, only the best marginal
  columns (plus all guards) enter the sampler.  Intervals are conditional on
  that screen, which is recorded in the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse

__all__ = [
    "EnrichmentResult",
    "EnrichmentTerm",
    "PosteriorSamples",
    "TermInfo",
    "enrichment_readout",
    "fit_spike_slab",
]


@dataclass(frozen=True)
class TermInfo:
    """Minimal term metadata needed by the readout."""

    term_id: str
    name: str = ""
    source: str = "unknown"


@dataclass(frozen=True)
class EnrichmentTerm:
    """Posterior summary for one annotation term."""

    term_id: str
    name: str
    source: str
    pip: float
    median: float
    lower: float
    upper: float

    @property
    def enriched(self) -> bool:
        """Whether the term has a high inclusion probability and a CI away from zero."""
        return self.pip >= 0.5 and (self.lower > 0.0 or self.upper < 0.0)


@dataclass
class EnrichmentResult:
    """Per-programme enrichment readout."""

    terms: tuple[EnrichmentTerm, ...]
    guard_terms: tuple[EnrichmentTerm, ...]
    n_draws: int
    seed: int
    n_screened: int

    def by_id(self) -> dict[str, EnrichmentTerm]:
        """Index the reported (non-guard) terms by id."""
        return {term.term_id: term for term in self.terms}


@dataclass
class PosteriorSamples:
    """Raw posterior draws from :func:`fit_spike_slab`."""

    psi: np.ndarray  # (n_draws, n_terms)
    included: np.ndarray  # (n_draws, n_terms), bool
    sigma2: np.ndarray  # (n_draws,)
    intercept: np.ndarray  # (n_draws,)
    column_index: np.ndarray  # indices of the columns that entered the sampler
    guard_mask: np.ndarray  # guard flags for `column_index`
    seed: int


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + np.exp(-x))
    exp_x = np.exp(x)
    return exp_x / (1.0 + exp_x)


def _validate_inputs(
    y: np.ndarray,
    X: sparse.spmatrix | np.ndarray,
    *,
    pi: float,
    slab_scale: float | None,
    n_iter: int,
    burn: int,
    max_terms: int,
    guard_mask: np.ndarray | None,
) -> tuple[np.ndarray, int, np.ndarray]:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.all(np.isfinite(y)):
        raise ValueError("y must be a finite one-dimensional array")
    n_genes, n_terms = X.shape
    if y.size != n_genes:
        raise ValueError(f"y has length {y.size} but X has {n_genes} rows")
    if not (0.0 < pi < 1.0):
        raise ValueError("pi must be strictly between 0 and 1")
    if slab_scale is not None and not (np.isfinite(slab_scale) and slab_scale > 0.0):
        raise ValueError("slab_scale must be finite and positive")
    if n_iter <= 0:
        raise ValueError("n_iter must be positive")
    if not (0 <= burn < n_iter):
        raise ValueError("burn must satisfy 0 <= burn < n_iter")
    if max_terms <= 0:
        raise ValueError("max_terms must be positive")
    if guard_mask is None:
        guard = np.zeros(n_terms, dtype=bool)
    else:
        guard = np.asarray(guard_mask, dtype=bool)
        if guard.shape != (n_terms,):
            raise ValueError("guard_mask must have one entry per column of X")
    return y, n_terms, guard


def _select_columns(
    X: sparse.spmatrix | np.ndarray,
    y: np.ndarray,
    guard: np.ndarray,
    max_terms: int,
) -> np.ndarray:
    n_terms = X.shape[1]
    if n_terms <= max_terms:
        return np.arange(n_terms)
    centred = y - y.mean()
    scores = np.abs(np.asarray(X.T @ centred)).ravel()
    scores[guard] = np.inf
    n_guard = int(guard.sum())
    n_extra = max(max_terms - n_guard, 0)
    candidates = np.flatnonzero(~guard)
    order = candidates[np.argsort(-scores[candidates], kind="stable")]
    kept = np.concatenate([np.flatnonzero(guard), order[:n_extra]])
    return np.sort(kept.astype(np.int64))


def fit_spike_slab(
    y: np.ndarray,
    X: sparse.spmatrix | np.ndarray,
    *,
    guard_mask: np.ndarray | None = None,
    pi: float = 0.05,
    slab_scale: float | None = None,
    n_iter: int = 4000,
    burn: int = 2000,
    seed: int = 0,
    max_terms: int = 300,
    sigma2_shape: float = 1.0,
) -> PosteriorSamples:
    """Sample the spike-and-slab posterior for one programme.

    ``y`` are the programme's log loadings, ``X`` the annotation matrix
    (genes x terms).  ``guard_mask`` marks columns that are always included
    and therefore never reported as enrichments.  ``slab_scale`` defaults to
    the standard deviation of ``y``; the residual-variance prior is
    ``InvGamma(sigma2_shape, sigma2_shape * var(y))``.
    """
    y, n_terms, guard = _validate_inputs(
        y,
        X,
        pi=pi,
        slab_scale=slab_scale,
        n_iter=n_iter,
        burn=burn,
        max_terms=max_terms,
        guard_mask=guard_mask,
    )
    kept = _select_columns(X, y, guard, max_terms)
    X_work = np.asarray(X[:, kept].toarray() if sparse.issparse(X) else X[:, kept], dtype=float)
    guard_work = guard[kept]
    n_cols = kept.size
    n_genes = y.size

    # Confounding guard: residualise candidate columns against the intercept
    # and the guard columns.  A term that is a subset of a guard set then has
    # no variation left and cannot be reported as an enrichment; partially
    # overlapping terms are judged on the part the guards do not explain.
    guard_idx = np.flatnonzero(guard_work)
    if guard_idx.size:
        basis = np.column_stack([np.ones(n_genes), X_work[:, guard_idx]])
        q, _ = np.linalg.qr(basis)
        candidates = np.flatnonzero(~guard_work)
        X_work[:, candidates] -= q @ (q.T @ X_work[:, candidates])

    scale = float(np.std(y)) if slab_scale is None else float(slab_scale)
    scale = max(scale, 1e-6)
    slab_var = scale * scale
    log_prior_odds = float(np.log(pi / (1.0 - pi)))

    rng = np.random.default_rng(seed)
    norms = np.einsum("ij,ij->j", X_work, X_work)

    psi = np.zeros(n_cols)
    included = guard_work.copy()
    intercept = float(y.mean())
    residual = y - intercept - X_work @ psi
    sigma2 = max(float(np.var(y)), 1e-6)
    base_scale = max(float(np.var(y)), 1e-6)

    n_draws = n_iter - burn
    psi_draws = np.empty((n_draws, n_cols))
    included_draws = np.empty((n_draws, n_cols), dtype=bool)
    sigma2_draws = np.empty(n_draws)
    intercept_draws = np.empty(n_draws)

    for iteration in range(n_iter):
        for a in rng.permutation(n_cols):
            n_a = norms[a]
            if n_a <= 1e-12:
                continue
            xa = X_work[:, a]
            old = psi[a]
            residual += xa * old  # residual excluding column a
            g = float(xa @ residual)
            log_bf = (
                -0.5 * np.log1p(slab_var * n_a / sigma2)
                + 0.5 * (g * g / sigma2) * (slab_var / (sigma2 + slab_var * n_a))
            )
            if guard_work[a]:
                take = True
            else:
                take = rng.random() < _sigmoid(log_prior_odds + log_bf)
            if take:
                var = 1.0 / (n_a / sigma2 + 1.0 / slab_var)
                mean = var * g / sigma2
                new = mean + np.sqrt(var) * rng.standard_normal()
            else:
                new = 0.0
            psi[a] = new
            included[a] = take
            residual -= xa * new

        intercept = float(
            rng.normal(np.mean(y - X_work @ psi), np.sqrt(sigma2 / n_genes))
        )
        residual = y - intercept - X_work @ psi
        shape = sigma2_shape + 0.5 * n_genes
        rate = sigma2_shape * base_scale + 0.5 * float(residual @ residual)
        sigma2 = rate / rng.gamma(shape)

        if iteration >= burn:
            j = iteration - burn
            psi_draws[j] = psi
            included_draws[j] = included
            sigma2_draws[j] = sigma2
            intercept_draws[j] = intercept

    return PosteriorSamples(
        psi=psi_draws,
        included=included_draws,
        sigma2=sigma2_draws,
        intercept=intercept_draws,
        column_index=kept,
        guard_mask=guard_work,
        seed=seed,
    )


def _summarise(
    samples: PosteriorSamples,
    terms: Sequence[TermInfo],
    *,
    guards: bool,
) -> tuple[EnrichmentTerm, ...]:
    summaries: list[EnrichmentTerm] = []
    for position, column in enumerate(samples.column_index):
        if bool(samples.guard_mask[position]) != guards:
            continue
        draws = samples.psi[:, position]
        term = terms[column]
        summaries.append(
            EnrichmentTerm(
                term_id=term.term_id,
                name=term.name,
                source=term.source,
                pip=float(samples.included[:, position].mean()),
                median=float(np.median(draws)),
                lower=float(np.quantile(draws, 0.025)),
                upper=float(np.quantile(draws, 0.975)),
            )
        )
    return tuple(sorted(summaries, key=lambda t: (-t.pip, t.term_id)))


def enrichment_readout(
    y: np.ndarray,
    X: sparse.spmatrix | np.ndarray,
    terms: Sequence[TermInfo],
    *,
    guard_mask: np.ndarray | None = None,
    pi: float = 0.05,
    slab_scale: float | None = None,
    n_iter: int = 4000,
    burn: int = 2000,
    seed: int = 0,
    max_terms: int = 300,
    sigma2_shape: float = 1.0,
) -> EnrichmentResult:
    """Fit the spike-and-slab prior and report per-term enrichment.

    Returns posterior inclusion probabilities, medians and 95% credible
    intervals for every non-guard term; guard columns are summarised
    separately in :attr:`EnrichmentResult.guard_terms`.
    """
    n_terms = X.shape[1]
    if len(terms) != n_terms:
        raise ValueError("terms must have one entry per column of X")
    samples = fit_spike_slab(
        y,
        X,
        guard_mask=guard_mask,
        pi=pi,
        slab_scale=slab_scale,
        n_iter=n_iter,
        burn=burn,
        seed=seed,
        max_terms=max_terms,
        sigma2_shape=sigma2_shape,
    )
    return EnrichmentResult(
        terms=_summarise(samples, terms, guards=False),
        guard_terms=_summarise(samples, terms, guards=True),
        n_draws=samples.psi.shape[0],
        seed=seed,
        n_screened=n_terms - samples.column_index.size,
    )
