"""Exact leave-one-out comparison of the joint model and the sequential baseline.

Every held-out cell is predicted from a model refitted without it.  The
fold fit is warm-started from the full-data fit (same optimum, less time),
and the held-out usage is profiled by maximising its negative-binomial
likelihood given the fold loadings.  Both methods use the same profiling
rule, so the comparison isolates the loadings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import gammaln

from lppr_dag.model import (
    FitConfig,
    NovelPriors,
    State,
    fit_map,
    initial_state_from_residual,
    model_from_arrays,
)
from lppr_dag.sequential import fit_sequential


@dataclass(frozen=True)
class LooResult:
    """Per-fold predictive log likelihoods."""

    cells: np.ndarray
    """Indices of the held-out cells."""
    loglik: np.ndarray
    """Predictive log likelihood of each held-out cell."""

    @property
    def n_folds(self) -> int:
        return int(self.cells.size)

    @property
    def total(self) -> float:
        return float(self.loglik.sum())


@dataclass(frozen=True)
class ModelComparison:
    """Joint model against the sequential baseline."""

    joint: LooResult
    sequential: LooResult

    @property
    def difference(self) -> float:
        """Total LOO advantage of the joint model."""
        return self.joint.total - self.sequential.total

    @property
    def wins(self) -> int:
        """Number of cells where the joint model predicts better."""
        return int(np.sum(self.joint.loglik > self.sequential.loglik))


def _nb_cell_loglik(counts: np.ndarray, mu: np.ndarray, phi: float) -> float:
    total = 0.0
    for value, mean in zip(counts, mu, strict=True):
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


def _profile_usage(
    counts: np.ndarray,
    size_factor: float,
    loadings: np.ndarray,
    phi: float,
) -> float:
    """Maximise the held-out negative-binomial likelihood over factor scores.

    The scores are profiled as real numbers, not constrained to the simplex:
    the held-out cell's usage is a nuisance quantity and both methods use the
    same rule, so the comparison isolates the loadings.
    """
    counts = np.asarray(counts, dtype=float)
    loadings = np.asarray(loadings, dtype=float)
    n_components = loadings.shape[0]
    least_squares, *_ = np.linalg.lstsq(loadings.T, counts / size_factor, rcond=None)
    non_negative, _ = nnls(loadings.T, counts / size_factor)
    starts = [non_negative, least_squares]

    def objective(usage: np.ndarray) -> tuple[float, np.ndarray]:
        mu = size_factor * (usage @ loadings)
        # A zero mean is a limit point for zero counts; a negative mean or a
        # zero mean where a count was observed is outside the support.
        if np.any(mu < 0.0) or np.any((mu == 0.0) & (counts > 0.0)):
            return 1e300, np.zeros(n_components)
        value = _nb_cell_loglik(counts, mu, phi)
        if not np.isfinite(value):
            return 1e300, np.zeros(n_components)
        grad_mu = np.empty_like(mu)
        positive = mu > 0.0
        grad_mu[positive] = (
            phi
            * (counts[positive] - mu[positive])
            / (mu[positive] * (phi + mu[positive]))
        )
        grad_mu[~positive] = -phi / (phi + mu[~positive])
        grad_usage = size_factor * (grad_mu @ loadings.T)
        return -value, -grad_usage

    best = -np.inf
    for start in starts:
        if not np.all(np.isfinite(start)):
            continue
        result = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 500},
        )
        if np.isfinite(result.fun) and result.fun < 1e299:
            best = max(best, float(-result.fun))
    return best


def exact_loo_joint(
    *,
    residual: np.ndarray,
    size_factor: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    n_novel: int,
    n_types: int,
    priors: NovelPriors,
    cell_type: np.ndarray,
    baseline_usage: np.ndarray,
    config: FitConfig | None = None,
    seed: int = 0,
) -> LooResult:
    """Exact LOO for the constrained joint model.

    Raises
    ------
    TypeError
        If ``priors`` is not a :class:`NovelPriors`.
    """
    if not isinstance(priors, NovelPriors):
        raise TypeError("priors must be a NovelPriors instance")
    residual = np.asarray(residual, dtype=float)
    size_factor = np.asarray(size_factor, dtype=float)
    treated = np.asarray(treated, dtype=bool)
    h0 = np.asarray(h0, dtype=float)
    cell_type = np.asarray(cell_type, dtype=int)
    baseline_usage = np.asarray(baseline_usage, dtype=float)
    config = config or FitConfig(max_iter=200)
    included = np.ones((n_novel, h0.shape[1]), dtype=bool)

    model = model_from_arrays(
        residual=residual,
        size_factor=size_factor,
        treated=treated,
        h0=h0,
        n_novel=n_novel,
        n_types=n_types,
        priors=priors,
    )
    rng = np.random.default_rng(seed)
    init = initial_state_from_residual(residual, treated, h0, n_novel, n_types, rng)
    full = fit_map(model, init, cell_type, baseline_usage, included, config)

    cells = np.flatnonzero(treated)
    loglik = np.empty(cells.size)
    for fold, cell in enumerate(cells):
        keep = np.arange(residual.shape[0]) != cell
        fold_model = model_from_arrays(
            residual=residual[keep],
            size_factor=size_factor[keep],
            treated=treated[keep],
            h0=h0,
            n_novel=n_novel,
            n_types=n_types,
            priors=priors,
        )
        fold_init = State(
            a=full.state.a.copy(),
            v=full.state.v[keep].copy(),
            phi=full.state.phi,
            nu0=full.state.nu0.copy(),
            gamma1=full.state.gamma1.copy(),
            beta=full.state.beta.copy(),
            log_tau_gamma1=full.state.log_tau_gamma1,
            log_tau_beta=full.state.log_tau_beta,
        )
        fold_fit = fit_map(
            fold_model,
            fold_init,
            cell_type[keep],
            baseline_usage[keep],
            included,
            config,
        )
        loadings = np.vstack([h0, fold_model.d_h(fold_fit.state.a, included)])
        loglik[fold] = _profile_usage(
            residual[cell], size_factor[cell], loadings, fold_fit.state.phi
        )
    return LooResult(cells=cells, loglik=loglik)


def exact_loo_sequential(
    *,
    counts: np.ndarray,
    size_factor: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    n_novel: int,
    seed: int = 0,
) -> LooResult:
    """Exact LOO for the sequential NMF-on-residual baseline."""
    counts = np.asarray(counts, dtype=float)
    size_factor = np.asarray(size_factor, dtype=float)
    treated = np.asarray(treated, dtype=bool)
    h0 = np.asarray(h0, dtype=float)

    cells = np.flatnonzero(treated)
    loglik = np.empty(cells.size)
    for fold, cell in enumerate(cells):
        keep = np.arange(counts.shape[0]) != cell
        fit = fit_sequential(
            counts[keep],
            size_factor[keep],
            treated[keep],
            h0,
            n_novel,
            seed=seed,
        )
        loadings = np.vstack([h0, fit.d_h])
        loglik[fold] = _profile_usage(
            counts[cell], size_factor[cell], loadings, fit.phi
        )
    return LooResult(cells=cells, loglik=loglik)


def compare_joint_sequential(
    *,
    residual: np.ndarray,
    size_factor: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    n_novel: int,
    n_types: int,
    priors: NovelPriors,
    cell_type: np.ndarray,
    baseline_usage: np.ndarray,
    config: FitConfig | None = None,
    seed: int = 0,
) -> ModelComparison:
    """Run both exact LOO procedures on the same data."""
    joint = exact_loo_joint(
        residual=residual,
        size_factor=size_factor,
        treated=treated,
        h0=h0,
        n_novel=n_novel,
        n_types=n_types,
        priors=priors,
        cell_type=cell_type,
        baseline_usage=baseline_usage,
        config=config,
        seed=seed,
    )
    sequential = exact_loo_sequential(
        counts=residual,
        size_factor=size_factor,
        treated=treated,
        h0=h0,
        n_novel=n_novel,
        seed=seed,
    )
    return ModelComparison(joint=joint, sequential=sequential)


from lppr_dag.reference import neg_binomial_logpmf


def pointwise_log_lik(
    counts: np.ndarray,
    u_draws: np.ndarray,
    h0_draws: np.ndarray,
    phi_draws: np.ndarray,
    size_factors: np.ndarray,
) -> np.ndarray:
    """Cell-level log likelihood of every draw, ``n_draws x n_cells``.

    ``u_draws`` is ``n_draws x n_cells x k``, ``h0_draws`` is
    ``n_draws x k x n_genes`` and ``phi_draws`` is ``n_draws``.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n_draws = u_draws.shape[0]
    mean = np.einsum("dnk,dkg->dng", u_draws, h0_draws) * np.asarray(
        size_factors
    )[None, :, None]
    log_lik = np.empty((n_draws, counts.shape[0]))
    for draw in range(n_draws):
        log_lik[draw] = neg_binomial_logpmf(
            counts, mean[draw], phi_draws[draw]
        ).sum(axis=1)
    return log_lik


def log_mean_exp(x: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable ``log(mean(exp(x)))``."""
    x = np.asarray(x, dtype=np.float64)
    peak = np.max(x, axis=axis, keepdims=True)
    return (
        peak + np.log(np.mean(np.exp(x - peak), axis=axis, keepdims=True))
    ).squeeze(axis)


def exact_loo(heldout_log_lik: np.ndarray) -> float:
    """Exact LOO ELPD from ``n_cells x n_draws`` held-out log likelihoods.

    Each row comes from a posterior fitted without that cell, so
    ``log mean_d p(y_c | theta_d^{-c})`` is the leave-one-out predictive
    density up to Monte Carlo error.
    """
    return float(np.sum(log_mean_exp(np.asarray(heldout_log_lik), axis=1)))


def psis_loo(log_lik: np.ndarray) -> dict:
    """PSIS-LOO of a ``n_draws x n_cells`` log-likelihood matrix."""
    import arviz as az

    log_lik = np.asarray(log_lik)
    idata = az.from_dict(
        {
            "posterior": {"dummy": np.zeros((1, log_lik.shape[0]))},
            "log_likelihood": {"log_lik": log_lik[None]},
        }
    )
    loo = az.loo(idata, pointwise=True)
    pareto_k = np.asarray(loo.pareto_k).ravel()
    return {
        "elpd_loo": float(loo.elpd),
        "p_loo": float(loo.p),
        "se": float(loo.se),
        "n_pareto_k_above_0_7": int(np.sum(pareto_k > 0.7)),
        "max_pareto_k": float(np.max(pareto_k)),
    }
