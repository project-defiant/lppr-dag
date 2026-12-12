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
