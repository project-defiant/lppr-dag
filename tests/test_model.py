"""MAP fitting of the constrained novel-programme model."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from lppr_dag.model import (
    FitConfig,
    NovelPriors,
    State,
    core_module,
    fit_map,
    initial_state_from_residual,
    model_from_arrays,
    posterior_inclusion,
)
from lppr_dag.simulate import simulate_novel


def _problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_genes = 18
    h0 = np.zeros((2, n_genes))
    h0[0, :3] = [1.0, 0.8, 0.6]
    h0[1, 3:6] = [0.9, 1.1, 0.7]
    d_h = np.zeros((1, n_genes))
    d_h[0, 6:16] = [1.0, 0.6, 0.4, 0.3, 0.2, 0.4, 0.7, 1.0, 0.5, 0.2]
    simulated = simulate_novel(
        rng,
        h0=h0,
        d_h=d_h,
        n_cells=60,
        n_treated=48,
        n_types=2,
        phi=10.0,
    )
    return simulated


def test_simulation_is_positive_and_orthogonal() -> None:
    sim = _problem()
    assert np.all(sim.residual >= 0)
    assert np.all(sim.v[~sim.treated] == 0.0)
    np.testing.assert_allclose(sim.v[sim.treated].sum(axis=1), 1.0)
    np.testing.assert_allclose(sim.d_h @ sim.h0.T, 0.0, atol=1e-10)
    assert np.all(sim.residual[sim.treated] >= 0)
    assert np.any(sim.residual[sim.treated] > 0)


def test_fit_improves_the_logp_and_recovers_the_loading_subspace() -> None:
    sim = _problem(seed=2)
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=sim.d_h.shape[0],
        n_types=sim.n_types,
        priors=sim.priors,
    )
    rng = np.random.default_rng(7)
    init = sim.initial_state(rng, scale=0.1)

    result = fit_map(
        model,
        init,
        cell_type=sim.cell_type,
        baseline_usage=sim.baseline_usage,
        included=np.ones_like(sim.d_h, dtype=bool),
        config=FitConfig(max_iter=400),
    )

    assert result.logp > model.logp(init, sim.cell_type, sim.baseline_usage, np.ones_like(sim.d_h, dtype=bool))
    np.testing.assert_allclose(result.state.v[sim.treated].sum(axis=1), 1.0, atol=1e-8)
    assert np.all(result.state.v[~sim.treated] == 0.0)
    assert result.state.phi > 0.0

    # Principal angles between the estimated and true loading subspaces.
    dh_hat = model.d_h(result.state.a)
    q_true, _ = np.linalg.qr(sim.d_h.T)
    q_hat, _ = np.linalg.qr(dh_hat.T)
    cosines = np.linalg.svd(q_true.T @ q_hat, compute_uv=False)
    angles = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
    assert angles.max() < 15.0, angles


def test_fit_is_deterministic_for_a_fixed_start() -> None:
    sim = _problem(seed=3)
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=sim.d_h.shape[0],
        n_types=sim.n_types,
        priors=sim.priors,
    )
    init = sim.initial_state(np.random.default_rng(1), scale=0.1)
    included = np.ones_like(sim.d_h, dtype=bool)
    config = FitConfig(max_iter=50)

    first = fit_map(model, init, sim.cell_type, sim.baseline_usage, included, config)
    second = fit_map(model, init, sim.cell_type, sim.baseline_usage, included, config)

    np.testing.assert_array_equal(first.state.a, second.state.a)
    assert first.logp == second.logp


def test_masked_gradient_matches_finite_differences_on_a_feasible_state() -> None:
    # The state must be feasible: at an infeasible one logp is -inf, every
    # gradient entry is zero and the finite differences are NaN, which a
    # careless max() turns into a false pass.
    sim = _problem(seed=9)
    n_genes = sim.h0.shape[1]
    included = np.ones((1, n_genes), dtype=bool)
    included[0, :6] = False  # exclude the H0 support; dH stays non-negative
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=1,
        n_types=sim.n_types,
        priors=sim.priors,
    )
    state = State(
        a=sim.d_h.copy(),
        v=sim.v.copy(),
        phi=sim.phi,
        nu0=sim.nu0.copy(),
        gamma1=sim.gamma1.copy(),
        beta=sim.beta.copy(),
    )
    value, grad = model.logp_grad(
        state, sim.cell_type, sim.baseline_usage, included
    )
    assert np.isfinite(value)

    eps = 1e-6
    errors = []
    for gene in np.flatnonzero(included[0])[:5]:
        plus, minus = state.a.copy(), state.a.copy()
        plus[0, gene] += eps
        minus[0, gene] -= eps
        fd = (
            model.logp(state.with_(a=plus), sim.cell_type, sim.baseline_usage, included)
            - model.logp(state.with_(a=minus), sim.cell_type, sim.baseline_usage, included)
        ) / (2 * eps)
        assert np.isfinite(fd)
        errors.append(abs(fd - grad.a[0, gene]) / max(1.0, abs(fd)))
    for cell in np.flatnonzero(sim.treated)[:3]:
        plus, minus = state.v.copy(), state.v.copy()
        plus[cell, 0] += eps
        minus[cell, 0] -= eps
        fd = (
            model.logp(state.with_(v=plus), sim.cell_type, sim.baseline_usage, included)
            - model.logp(state.with_(v=minus), sim.cell_type, sim.baseline_usage, included)
        ) / (2 * eps)
        assert np.isfinite(fd)
        errors.append(abs(fd - grad.v[cell, 0]) / max(1.0, abs(fd)))
    assert np.all(np.isfinite(errors))
    assert max(errors) < 1e-4


def _hard_problem():
    """Three correlated novel programmes: the harder H2 configuration."""
    rng = np.random.default_rng(8)
    n_genes = 30
    h0 = np.zeros((2, n_genes))
    h0[0, 0:10] = rng.gamma(2.0, 1.0, 10)
    h0[1, 5:15] = rng.gamma(2.0, 1.0, 10)
    d_h = np.zeros((3, n_genes))
    d_h[0, 15:20] = rng.gamma(2.0, 1.0, 5)
    d_h[1, 17:22] = 0.6 * rng.gamma(2.0, 1.0, 5)
    d_h[2, 24:28] = 0.25 * rng.gamma(2.0, 1.0, 4)
    priors = NovelPriors(phi_log_mean=np.log(10.0), phi_log_sd=0.25)
    return simulate_novel(
        rng,
        h0=h0,
        d_h=d_h,
        n_cells=160,
        n_treated=140,
        n_types=2,
        phi=10.0,
    ), priors


def test_fit_recovers_the_dispersion_with_a_tight_prior() -> None:
    # The truth has phi = 10.  A shared step size across parameter blocks
    # used to stop the optimiser at phi ~ 2 with a large gradient left.
    sim, priors = _hard_problem()
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=3,
        n_types=sim.n_types,
        priors=priors,
    )
    result = fit_map(
        model,
        sim.initial_state(np.random.default_rng(0), scale=0.3),
        sim.cell_type,
        sim.baseline_usage,
        np.ones_like(sim.d_h, dtype=bool),
        FitConfig(max_iter=400),
    )
    assert 5.0 < result.state.phi < 20.0, result.state.phi


def test_zero_baseline_programmes_are_allowed() -> None:
    sim = _problem(seed=6)
    h0 = np.zeros((0, sim.h0.shape[1]))
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=h0,
        n_novel=1,
        n_types=sim.n_types,
        priors=sim.priors,
    )
    init = initial_state_from_residual(
        sim.residual,
        sim.treated,
        h0,
        1,
        sim.n_types,
        np.random.default_rng(0),
        scale=0.1,
    )
    baseline_usage = np.zeros((sim.residual.shape[0], 0))
    result = fit_map(
        model,
        init,
        sim.cell_type,
        baseline_usage,
        np.ones((1, sim.residual.shape[1]), dtype=bool),
        FitConfig(max_iter=25),
    )
    assert np.isfinite(result.logp)


def test_infeasible_start_is_rejected() -> None:
    sim = _problem(seed=4)
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=sim.d_h.shape[0],
        n_types=sim.n_types,
        priors=sim.priors,
    )
    bad = sim.initial_state(np.random.default_rng(0), scale=0.1)
    bad = bad.with_(a=-np.abs(bad.a) - 0.5)
    included = np.ones_like(sim.d_h, dtype=bool)
    try:
        fit_map(model, bad, sim.cell_type, sim.baseline_usage, included, FitConfig(max_iter=10))
    except ValueError as err:
        assert "feasible" in str(err)
    else:
        raise AssertionError("an infeasible start must be rejected")


def _two_programme_problem(seed: int = 11):
    rng = np.random.default_rng(seed)
    n_genes = 18
    h0 = np.zeros((2, n_genes))
    h0[0, :3] = [1.0, 0.8, 0.6]
    h0[1, 3:6] = [0.9, 1.1, 0.7]
    d_h = np.zeros((2, n_genes))
    d_h[0, 6:10] = [1.0, 0.6, 0.4, 0.3]
    d_h[1, 10:16] = [0.4, 0.7, 1.0, 0.5, 0.3, 0.6]
    return simulate_novel(
        rng, h0=h0, d_h=d_h, n_cells=80, n_treated=64, n_types=2, phi=10.0
    )


def test_excluded_entries_are_zero_through_the_binding() -> None:
    sim = _problem(seed=5)
    model = model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=sim.h0,
        n_novel=sim.d_h.shape[0],
        n_types=sim.n_types,
        priors=sim.priors,
    )
    mask = np.ones_like(sim.d_h, dtype=bool)
    mask[0, 0] = False
    mask[0, 6] = False
    dh = model.d_h(np.ones_like(sim.d_h), mask)
    assert dh[0, 0] == 0.0
    assert dh[0, 6] == 0.0
    assert np.any(dh[0, 7:] != 0.0)


def test_posterior_inclusion_uses_the_gene_probability() -> None:
    d_h = np.array([[0.2, 0.2]])
    pi = np.array([[0.2, 0.8]])
    posterior = posterior_inclusion(d_h, pi, slab_scale=1.0, spike_scale=0.1)
    assert posterior[0, 0] < posterior[0, 1]
    zero = posterior_inclusion(np.zeros((1, 2)), np.full((1, 2), 0.5), 1.0, 0.1)
    assert np.all(zero < 0.5)


def test_gene_dependent_novelty_changes_inference_when_indicators_update() -> None:
    sim = _two_programme_problem()
    masks = {}
    loadings = {}
    for kappa in (0.0, 3.0):
        priors = NovelPriors(novelty_kappa=kappa)
        model = model_from_arrays(
            residual=sim.residual,
            size_factor=sim.size_factor,
            treated=sim.treated,
            h0=sim.h0,
            n_novel=2,
            n_types=2,
            priors=priors,
        )
        result = fit_map(
            model,
            sim.initial_state(np.random.default_rng(7), scale=0.5),
            sim.cell_type,
            sim.baseline_usage,
            np.ones_like(sim.d_h, dtype=bool),
            FitConfig(max_iter=300),
            update_inclusion=True,
            spike_scale=0.3,
            n_em=3,
        )
        masks[kappa] = result.included
        loadings[kappa] = model.d_h(result.state.a, result.included)

    assert not np.array_equal(masks[0.0], masks[3.0])
    assert not np.allclose(loadings[0.0], loadings[3.0])
    # The novelty prior keeps entries on genes without baseline loading more
    # often than the flat prior does.
    non_baseline = sim.h0.sum(axis=0) == 0.0
    assert masks[3.0][:, non_baseline].mean() >= masks[0.0][:, non_baseline].mean()


def test_core_module_prefers_the_installed_extension(monkeypatch) -> None:
    """A normal install exposes ``lppr_dag._core``; ``lppr_py`` is a test alias."""
    pytest.importorskip("lppr_dag._core")
    monkeypatch.delitem(sys.modules, "lppr_py", raising=False)
    assert core_module() is sys.modules["lppr_dag._core"]


def test_core_module_falls_back_to_the_test_alias(monkeypatch) -> None:
    pytest.importorskip("lppr_py")
    # A None entry makes the import machinery raise ImportError even when the
    # extension exists on disk (for example after `maturin develop`).
    monkeypatch.setitem(sys.modules, "lppr_dag._core", None)
    assert core_module() is sys.modules["lppr_py"]
