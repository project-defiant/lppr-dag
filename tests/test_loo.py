"""Exact leave-one-out comparison of the joint model and the sequential baseline.

"Exact" means brute force: every held-out cell is predicted from a model
refitted without it (a warm start from the full fit is used for speed, and
the held-out usage is profiled), not a PSIS approximation.
"""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.loo import (
    LooResult,
    ModelComparison,
    compare_joint_sequential,
    exact_loo_joint,
    exact_loo_sequential,
)
from lppr_dag.model import NovelPriors
from lppr_dag.simulate import simulate_novel


def _problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_genes = 16
    h0 = np.zeros((2, n_genes))
    h0[0, :3] = [1.0, 0.8, 0.6]
    h0[1, 3:6] = [0.9, 1.1, 0.7]
    d_h = np.zeros((1, n_genes))
    d_h[0, 6:14] = [1.0, 0.6, 0.4, 0.3, 0.2, 0.4, 0.7, 1.0]
    return simulate_novel(
        rng,
        h0=h0,
        d_h=d_h,
        n_cells=16,
        n_treated=12,
        n_types=2,
        phi=10.0,
    )


def test_loo_visits_every_treated_cell_and_sums_its_folds() -> None:
    sim = _problem()
    result = exact_loo_joint(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=1,
        n_types=2,
        priors=sim.priors,
        cell_type=sim.cell_type,
        baseline_usage=sim.baseline_usage,
    )

    assert isinstance(result, LooResult)
    assert result.n_folds == int(sim.treated.sum())
    np.testing.assert_array_equal(result.cells, np.flatnonzero(sim.treated))
    assert np.all(np.isfinite(result.loglik))
    assert result.total == pytest.approx(result.loglik.sum())


def test_sequential_loo_visits_every_treated_cell() -> None:
    sim = _problem(seed=1)
    result = exact_loo_sequential(
        counts=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=1,
    )
    assert result.n_folds == int(sim.treated.sum())
    assert np.all(np.isfinite(result.loglik))


def test_joint_model_beats_the_sequential_baseline_on_joint_data() -> None:
    sim = _problem(seed=2)
    comparison = compare_joint_sequential(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=1,
        n_types=2,
        priors=sim.priors,
        cell_type=sim.cell_type,
        baseline_usage=sim.baseline_usage,
    )

    assert isinstance(comparison, ModelComparison)
    assert comparison.difference > 0.0, comparison
    assert comparison.wins >= comparison.joint.n_folds // 2


def test_priors_must_be_a_novel_priors_instance() -> None:
    with pytest.raises(TypeError):
        exact_loo_joint(
            residual=np.ones((2, 3)),
            size_factor=np.ones(2),
            treated=np.array([True, False]),
            h0=np.ones((1, 3)),
            n_novel=1,
            n_types=1,
            priors="not priors",  # type: ignore[arg-type]
            cell_type=np.zeros(2, dtype=int),
            baseline_usage=np.ones((2, 1)),
        )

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
