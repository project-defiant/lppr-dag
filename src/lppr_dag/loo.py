"""Held-out predictive checks for the baseline model.

Exact leave-one-cell-out needs one refit per held-out cell, so it is only
affordable on the small synthetic data set. On the real panel the cheap
alternative is PSIS-LOO on the pointwise log likelihood of the draws.
"""

from __future__ import annotations

import numpy as np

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
