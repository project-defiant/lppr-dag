"""Held-out predictive checks: exact LOO and the PSIS proxy."""

from __future__ import annotations

import numpy as np

from lppr_dag.loo import exact_loo, log_mean_exp, pointwise_log_lik, psis_loo
from lppr_dag.reference import neg_binomial_logpmf


def test_pointwise_log_lik_is_the_summed_nb_density():
    rng = np.random.default_rng(0)
    counts = rng.poisson(3.0, size=(4, 3)).astype(np.float64)
    u = rng.dirichlet(np.ones(2), size=(5, 4))
    h0 = rng.dirichlet(np.ones(2), size=(5, 3)).transpose(0, 2, 1)
    phi = np.full(5, 4.0)
    sf = np.array([1.0, 1.5, 0.8, 2.0])
    log_lik = pointwise_log_lik(counts, u, h0, phi, sf)
    assert log_lik.shape == (5, 4)
    for draw in range(5):
        mean = sf[:, None] * (u[draw] @ h0[draw])
        want = neg_binomial_logpmf(counts, mean, phi[draw]).sum(axis=1)
        assert np.allclose(log_lik[draw], want)


def test_log_mean_exp_matches_the_direct_value():
    x = np.array([[-1.0, 2.0], [0.0, -3.0]])
    assert np.allclose(log_mean_exp(x, axis=0), np.log(np.mean(np.exp(x), axis=0)))


def test_exact_loo_sums_the_cell_predictive_densities():
    heldout = np.log(np.array([[0.1, 0.3], [0.5, 0.5]]))
    # cell 0: log((0.1+0.3)/2), cell 1: log(0.5)
    want = np.log(0.2) + np.log(0.5)
    assert np.isclose(exact_loo(heldout), want)


def test_psis_loo_returns_finite_summaries():
    rng = np.random.default_rng(1)
    log_lik = rng.normal(-3.0, 0.5, size=(200, 10))
    result = psis_loo(log_lik)
    assert np.isfinite(result["elpd_loo"])
    assert result["p_loo"] > 0
    assert 0 <= result["n_pareto_k_above_0_7"] <= 10
