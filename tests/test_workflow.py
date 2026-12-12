"""The Bayesian-workflow gate: prior predictive, PPC and prior sensitivity."""

from __future__ import annotations

import numpy as np

from lppr_dag.model import NovelPriors, fit_map, model_from_arrays
from lppr_dag.simulate import simulate_novel
from lppr_dag.workflow import (
    PpcResult,
    PriorPredictive,
    posterior_predictive_check,
    prior_predictive,
    prior_sensitivity,
)


def _h0(n_genes: int = 12) -> np.ndarray:
    h0 = np.zeros((2, n_genes))
    h0[0, :3] = [1.0, 0.8, 0.6]
    h0[1, 3:6] = [0.9, 1.1, 0.7]
    return h0


def test_prior_predictive_respects_the_model_structure() -> None:
    pp = prior_predictive(
        np.random.default_rng(0),
        h0=_h0(),
        n_cells=20,
        n_treated=15,
        n_types=2,
        n_novel=2,
        priors=NovelPriors(),
    )

    assert isinstance(pp, PriorPredictive)
    assert pp.residual.shape == (20, 12)
    assert np.all(pp.residual >= 0.0)
    assert np.all(pp.v[~pp.treated] == 0.0)
    np.testing.assert_allclose(pp.v[pp.treated].sum(axis=1), 1.0)
    np.testing.assert_allclose(pp.d_h @ _h0().T, 0.0, atol=1e-10)
    assert pp.phi > 0.0


def test_prior_predictive_varies_across_draws() -> None:
    draws = [
        prior_predictive(
            np.random.default_rng(seed),
            h0=_h0(),
            n_cells=12,
            n_treated=9,
            n_types=2,
            n_novel=1,
            priors=NovelPriors(),
        )
        for seed in range(4)
    ]
    assert len({draw.residual.sum() for draw in draws}) > 1


def _fitted(seed: int = 2):
    rng = np.random.default_rng(seed)
    n_genes = 16
    h0 = _h0(n_genes)
    d_h = np.zeros((1, n_genes))
    d_h[0, 6:14] = [1.0, 0.6, 0.4, 0.3, 0.2, 0.4, 0.7, 1.0]
    sim = simulate_novel(
        rng, h0=h0, d_h=d_h, n_cells=40, n_treated=32, n_types=2, phi=10.0
    )
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=1,
        n_types=2,
        priors=sim.priors,
    )
    included = np.ones_like(sim.d_h, dtype=bool)
    fit = fit_map(
        model,
        sim.initial_state(np.random.default_rng(3)),
        sim.cell_type,
        sim.baseline_usage,
        included,
    )
    return sim, model, fit, included


def test_posterior_predictive_check_reports_bounded_p_values() -> None:
    sim, model, fit, included = _fitted()
    ppc = posterior_predictive_check(
        model, fit.state, np.random.default_rng(5), n_rep=40
    )

    assert isinstance(ppc, PpcResult)
    assert set(ppc.p_values) == {"mean", "variance", "zero_fraction"}
    for name, value in ppc.p_values.items():
        assert 0.0 <= value <= 1.0, name
        assert ppc.replicated[name].shape == (40,)


def test_prior_sensitivity_reports_one_run_per_prior() -> None:
    sim, _, _, _ = _fitted(seed=4)
    runs = prior_sensitivity(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=1,
        n_types=2,
        cell_type=sim.cell_type,
        baseline_usage=sim.baseline_usage,
        slab_scales=(0.5, 2.0),
        seed=1,
    )

    assert len(runs) == 2
    for run in runs:
        assert np.isfinite(run.logp)
        assert np.isfinite(run.subspace_angle)
    assert runs[0].logp != runs[1].logp

from pathlib import Path

import pytest

from lppr_dag.workflow import STEPS, StepRecord, default_records, table


def test_table_lists_all_seven_steps():
    rendered = table(default_records())
    lines = rendered.strip().splitlines()
    assert len(lines) == 2 + len(STEPS)
    for step in STEPS:
        assert step in rendered
    assert len(STEPS) == 7


def test_unknown_step_or_status_is_rejected():
    with pytest.raises(ValueError):
        StepRecord("not a step", "done", "-")
    with pytest.raises(ValueError):
        StepRecord("PPC", "maybe", "-")


def test_records_are_unique_and_cover_the_gate():
    records = default_records()
    assert len({r.step for r in records}) == len(records)
    assert {r.step for r in records} == set(STEPS)


def test_workflow_doc_records_the_same_table():
    doc = Path("docs/bayesian-workflow.md")
    if not doc.exists():
        pytest.skip("workflow documentation not written yet")
    text = doc.read_text()
    for step in STEPS:
        assert step in text, f"{step} missing from docs/bayesian-workflow.md"
