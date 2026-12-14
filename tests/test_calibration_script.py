"""The calibration driver: free-coordinate masks and prior wiring."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "run_calibration.py"
    spec = importlib.util.spec_from_file_location("run_calibration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_free_mask_counts_only_independent_coordinates():
    cal = load_script()
    n, g, k, t, b, a = 5, 4, 3, 3, 2, 2
    shape = dict(
        n_cells=n,
        n_genes=g,
        n_programmes=k,
        n_cell_type=t,
        n_batch=b,
        n_terms=a,
    )
    assert cal.free_coordinate_mask("H0", k * g, **shape).sum() == (k - 1) * g
    assert cal.free_coordinate_mask("U", n * k, **shape).sum() == n * (k - 1)
    assert cal.free_coordinate_mask("u_free", n * (k - 1), **shape).sum() == n * (k - 1)
    assert cal.free_coordinate_mask("gamma", k * t, **shape).sum() == (k - 1) * (t - 1)
    assert cal.free_coordinate_mask("mu0", k, **shape).sum() == k - 1
    assert cal.free_coordinate_mask("phi0", k, **shape).sum() == k - 1
    assert cal.free_coordinate_mask("eps0", k * g, **shape).sum() == (k - 1) * g
    assert cal.free_coordinate_mask("zeta", k * b, **shape).sum() == k * b
    assert cal.free_coordinate_mask("psi0", k * a, **shape).sum() == k * a
    assert cal.free_coordinate_mask("log_phi", 1, **shape).all()


class FakeModel:
    """Minimal stand-in for the Rust BaselineModel used by the worker."""

    def __init__(self, alpha0: float) -> None:
        self.alpha0 = alpha0
        self.n, self.g, self.k, self.t = 3, 2, 2, 2

    def sample_prior(self, seed: int) -> dict:
        self.seed = seed
        return {
            "h0": np.array([[0.7, 0.2], [0.3, 0.8]]),
            "u": np.array([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]]),
            "gamma": np.array([[0.5, -0.5], [-0.5, 0.5]]),
            "zeta": np.zeros((2, 0)),
            "mu0": np.array([0.2, -0.2]),
            "phi0": np.array([-0.1, 0.1]),
            "psi0": np.zeros((2, 0)),
            "eps0": np.array([[0.4, -0.3], [-0.4, 0.3]]),
            "phi": np.array(2.0),
        }

    def sample_prior_unconstrained(self, seed: int) -> np.ndarray:
        self.seed = seed
        return np.zeros(9)

    def constrain(self, theta: np.ndarray) -> dict:
        assert theta.shape == (9,)
        return self.sample_prior(self.seed)

    def simulate_counts(self, theta: np.ndarray, seed: int) -> np.ndarray:
        assert theta.shape == (9,)
        return np.full((self.n, self.g), 2.0)

    def sample(self, draws, warmup, seed, maxdepth, target_accept) -> dict:
        rng = np.random.default_rng(seed)
        u = np.array([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]])
        u = u * (1.0 + 0.01 * rng.random(u.shape))
        u /= u.sum(axis=1, keepdims=True)
        return {
            "h0": np.tile(np.array([0.7, 0.2, 0.3, 0.8]), (draws, 1)),
            "u": np.tile(u.ravel(), (draws, 1)),
            "gamma": np.tile(np.array([0.5, -0.5, -0.5, 0.5]), (draws, 1)),
            "zeta": np.zeros((draws, 0)),
            "mu0": np.tile(np.array([0.2, -0.2]), (draws, 1)),
            "phi0": np.tile(np.array([-0.1, 0.1]), (draws, 1)),
            "psi0": np.zeros((draws, 0)),
            "eps0": np.tile(np.array([0.4, -0.3, -0.4, 0.3]), (draws, 1)),
            "phi": np.full(draws, 2.0),
            "divergences": 0,
            "step_size": 0.5,
        }


def _task(**overrides) -> dict:
    task = {
        "design": {"n": 3, "g": 2, "k": 2, "t": 2, "b": 0},
        "seed": 1,
        "chains": 1,
        "draws": 2,
        "warmup": 2,
        "maxdepth": 4,
        "target_accept": 0.9,
        "alpha0": 4.0,
        "truth_alpha0": 4.0,
    }
    task.update(overrides)
    return task


def _fake_build(calls):
    def build(
        counts,
        size_factors,
        donor,
        cell_type,
        n_cell_type,
        k,
        batch=None,
        alpha0=1.0,
        eps0_prior="spike-slab",
        eps0_tau0=0.5,
        eps0_slab_cap=1.0,
    ):
        calls.append((float(alpha0), eps0_prior))
        return FakeModel(float(alpha0))

    return build


def test_sbc_worker_uses_one_alpha0_when_truth_and_inference_agree(monkeypatch):
    cal = load_script()
    calls: list[tuple[float, str]] = []
    monkeypatch.setattr(cal, "build_model", _fake_build(calls))
    result = cal._sbc_worker(_task())
    assert "error" not in result, result
    assert calls == [(4.0, "spike-slab"), (4.0, "spike-slab")]
    assert len(result["ranks"]) == 13


def test_sbc_worker_can_fix_the_truth_prior_and_change_only_inference(monkeypatch):
    cal = load_script()
    calls: list[tuple[float, str]] = []
    monkeypatch.setattr(cal, "build_model", _fake_build(calls))
    result = cal._sbc_worker(_task(alpha0=10.0, truth_alpha0=1.0))
    assert "error" not in result, result
    # The truth template keeps alpha0 = 1; only the fitted model is tightened.
    assert calls == [(1.0, "spike-slab"), (10.0, "spike-slab")]
    assert sum(result["ties"]) > 0


def test_sbc_worker_forwards_the_eps0_prior_to_both_models(monkeypatch):
    cal = load_script()
    calls: list[tuple[float, str]] = []
    monkeypatch.setattr(cal, "build_model", _fake_build(calls))
    result = cal._sbc_worker(_task(eps0_prior="regularised-horseshoe"))
    assert "error" not in result, result
    assert [prior for _, prior in calls] == [
        "regularised-horseshoe",
        "regularised-horseshoe",
    ]


def test_rejection_count_reports_the_first_half():
    cal = load_script()
    rng = np.random.default_rng(0)
    # 40 parameters, first 20 with wildly non-uniform ranks, last 20 uniform.
    n_sims, n_draws = 100, 10
    ranks = rng.integers(0, n_draws + 1, size=(n_sims, 40))
    ranks[:, :20] = 0
    names = [f"block{j}[0]" for j in range(40)]
    count = cal.rejection_count(ranks, names, n_draws)
    assert count["rejected"] > count["rejected_first_half"]
    assert count["rejected_first_half"] > 0
