"""Tests of the structural-effects wrapper around the native extension."""

import numpy as np
import pytest

pytest.importorskip("lppr_dag._core")

from lppr_dag.structural import StructuralModel  # noqa: E402


def tiny() -> StructuralModel:
    """Four cells, two donors with disjoint cell types."""
    return StructuralModel(
        y=[[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.2, 0.8]],
        donor=[0, 0, 1, 1],
        pert=[0, 0, 1, 1],
        cell_type=[0, 0, 1, 1],
        marker_mask=[[True, False], [False, True]],
    )


def balanced() -> StructuralModel:
    """Two donors that each contain both cell types."""
    return StructuralModel(
        y=[[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.2, 0.8]],
        donor=[0, 1, 0, 1],
        pert=[0, 0, 0, 0],
        cell_type=[0, 0, 1, 1],
        marker_mask=[[True, False], [False, True]],
    )


def linear_predictor(model: StructuralModel, params: dict) -> np.ndarray:
    """Independent NumPy oracle of the cell-level linear predictor."""
    groups = model.donor * model.n_pert + model.pert
    eta = np.tile(np.asarray(params["mu0"], dtype=float), (model.n, 1))
    eta += np.asarray(params["gamma"], dtype=float)[:, model.cell_type].T
    eta += np.asarray(params["delta"], dtype=float)[groups]
    if model.covariates.shape[1]:
        eta += model.covariates @ np.asarray(params["zeta"], dtype=float)
    return eta


def softmax(eta: np.ndarray) -> np.ndarray:
    e = np.exp(eta - eta.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_param_dim_counts_markers_not_the_full_gamma() -> None:
    model = tiny()
    # k + markers + n_group * k + log_tau_d + n_cov * k + log_alpha0
    assert model.param_dim == 2 + 2 + 4 * 2 + 1 + 0 + 1


def test_identifiability_matches_the_hand_computed_components() -> None:
    report = tiny().identifiability()
    assert report["n_components"] == 2
    # columns = intercept + 2 groups + 2 cell types; null = components + 1.
    assert report["n_columns"] == 5
    assert report["rank"] == 2
    assert report["null_dim_unanchored"] == [3, 3]
    assert report["null_dim_anchored"] == [2, 2]
    components = sorted(
        (tuple(sorted(g)), tuple(sorted(t)))
        for g, t in report["components"]
    )
    assert components == [((0,), (0,)), ((3,), (1,))]


def test_a_balanced_design_has_one_component() -> None:
    report = balanced().identifiability()
    assert report["n_components"] == 1
    assert report["null_dim_anchored"] == [1, 1]


def test_pack_unpack_roundtrip() -> None:
    model = tiny()
    params = model.zeros_params()
    params["mu0"] = [0.2, -0.1]
    params["gamma"] = [[0.5, 0.0], [0.0, -0.3]]
    params["delta"] = [[0.1, -0.2], [0.3, 0.05], [-0.1, 0.2], [0.0, -0.15]]
    params["log_tau_d"] = np.log(0.4)
    params["log_alpha0"] = np.log(12.0)
    u = model.pack(params)
    assert u.shape == (model.param_dim,)
    back = model.unpack(u)
    assert np.allclose(back["mu0"], params["mu0"])
    assert np.allclose(back["gamma"], params["gamma"])
    assert np.allclose(back["delta"], params["delta"])
    assert back["log_tau_d"] == pytest.approx(params["log_tau_d"])
    assert back["log_alpha0"] == pytest.approx(params["log_alpha0"])


def test_pack_rejects_a_nonzero_non_marker_effect() -> None:
    model = tiny()
    params = model.zeros_params()
    params["gamma"] = [[0.0, 0.5], [0.0, 0.0]]
    with pytest.raises(ValueError):
        model.pack(params)


def test_gradient_matches_finite_differences() -> None:
    model = tiny()
    params = model.zeros_params()
    params["mu0"] = [0.2, -0.1]
    params["delta"] = [[0.1, -0.2], [0.3, 0.05], [-0.1, 0.2], [0.0, -0.15]]
    params["log_tau_d"] = np.log(0.4)
    params["log_alpha0"] = np.log(10.0)
    u = model.pack(params)
    _, grad = model.logp_grad(params)
    h = 1e-6
    for i in range(len(u)):
        plus = u.copy()
        minus = u.copy()
        plus[i] += h
        minus[i] -= h
        lp_plus = model.logp_grad(model.unpack(plus))[0]
        lp_minus = model.logp_grad(model.unpack(minus))[0]
        numeric = (lp_plus - lp_minus) / (2 * h)
        assert abs(numeric - grad[i]) < 1e-5 * max(1.0, abs(grad[i])), i


def test_map_fit_recovers_planted_effects() -> None:
    rng = np.random.default_rng(3)
    n, k, n_donor, n_pert, n_ct = 60, 3, 2, 2, 3
    donor = np.arange(n) % n_donor
    pert = (np.arange(n) // n_donor) % n_pert
    cell_type = (np.arange(n) // (n_donor * n_pert)) % n_ct
    covariates = ((np.arange(n) % 5) / 2.0 - 1.0)[:, None]
    marker_mask = np.array(
        [[True, True, False], [False, True, False], [False, False, True]]
    )
    model = StructuralModel(
        y=np.full((n, k), 1.0 / k),
        donor=donor,
        pert=pert,
        cell_type=cell_type,
        marker_mask=marker_mask,
        covariates=covariates,
    )
    truth = model.zeros_params()
    truth["mu0"] = [0.3, -0.2, 0.1]
    truth["gamma"] = np.array(
        [[0.5, -0.3, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, -0.5]]
    )
    truth["delta"] = np.array(
        [
            [0.5, -0.3, 0.2],
            [-0.4, 0.1, 0.3],
            [0.2, 0.4, -0.2],
            [-0.1, -0.2, 0.5],
        ]
    )
    truth["log_tau_d"] = np.log(0.35)
    truth["zeta"] = [[0.3, -0.2, 0.1]]
    truth["log_alpha0"] = np.log(25.0)
    alpha0 = np.exp(truth["log_alpha0"])
    m = softmax(linear_predictor(model, truth))
    y = np.array([rng.dirichlet(alpha0 * m[i]) for i in range(n)])
    fitted = StructuralModel(
        y=y,
        donor=donor,
        pert=pert,
        cell_type=cell_type,
        marker_mask=marker_mask,
        covariates=covariates,
    )
    estimate = fitted.map_fit(steps=3000, learning_rate=0.05)
    assert np.corrcoef(estimate["delta"].ravel(), truth["delta"].ravel())[0, 1] > 0.5
    marker = fitted.marker_mask
    assert (
        np.corrcoef(estimate["gamma"][marker], truth["gamma"][marker])[0, 1] > 0.5
    )
    assert np.exp(estimate["log_alpha0"]) == pytest.approx(25.0, rel=0.5)
    assert np.exp(estimate["log_tau_d"]) > 0.0


def test_sample_returns_finite_draws() -> None:
    model = tiny()
    init = model.map_fit(steps=500)
    init.pop("logp")
    out = model.sample(init=init, draws=30, warmup=30, seed=1)
    assert out["mu0"].shape == (30, 2)
    assert out["gamma"].shape == (30, 2, 2)
    assert out["delta"].shape == (30, 4, 2)
    assert out["log_tau_d"].shape == (30,)
    assert out["log_alpha0"].shape == (30,)
    assert np.all(np.isfinite(out["mu0"]))
    assert np.all(np.isfinite(out["delta"]))
    assert np.all(out["log_tau_d"] > -np.inf)
    assert np.all(out["gamma"][:, 0, 1] == 0.0)
    assert out["step_size"] > 0.0
