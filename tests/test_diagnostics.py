"""Diagnostics: posterior predictive checks, convergence and recovery."""

from __future__ import annotations

import numpy as np

from lppr_dag.diagnostics import (
    best_match_cosine,
    cosine,
    ess,
    posterior_predictive_check,
    rhat,
)


def test_ppc_is_calibrated_when_replicates_match_the_observation():
    rng = np.random.default_rng(0)
    mean = rng.gamma(2.0, 2.0, size=(50, 4, 6))
    phi = np.full(50, 8.0)
    counts = rng.negative_binomial(8.0, 8.0 / (8.0 + mean[0]))
    groups = np.array([0, 0, 1, 1])
    results = posterior_predictive_check(counts, mean, phi, groups)
    assert len(results) == 2 * 3
    # The observation is one draw from the same model: no systematic rejection.
    assert all(0.0 <= r.p_value <= 1.0 for r in results)
    assert np.mean([r.p_value for r in results]) > 0.05


def test_ppc_detects_a_shifted_mean():
    rng = np.random.default_rng(1)
    mean = rng.gamma(2.0, 2.0, size=(30, 2, 3))
    phi = np.full(30, 10.0)
    shifted = 3.0 * mean[0]
    counts = rng.negative_binomial(10.0, 10.0 / (10.0 + shifted))
    groups = np.array([0, 0])
    results = posterior_predictive_check(
        counts, mean, phi, groups, statistics=("mean",)
    )
    assert results[0].p_value < 0.1


def test_rhat_detects_stuck_chains():
    rng = np.random.default_rng(0)
    good = rng.normal(size=(4, 200, 3))
    assert np.all(rhat(good) < 1.05)
    stuck = good.copy()
    stuck[0] += 5.0
    assert np.any(rhat(stuck) > 1.1)


def test_ess_of_iid_draws_is_close_to_the_sample_size():
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(1000, 2))
    values = ess(draws)
    assert np.all(values > 500)
    assert np.all(values <= 1000)


def test_cosine_and_best_match():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert cosine(a[0], b[1]) == 1.0
    score, perm = best_match_cosine(a, b)
    assert score > 0.99
    assert perm == (1, 0)
