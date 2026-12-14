"""Every hyperprior of the structural target is settable at runtime.

The native extension is built by the session fixture, so the import is done
inside the tests (the module-level skip of ``test_structural.py`` needs an
installed extension, which a source checkout does not have).
"""

from __future__ import annotations

import numpy as np
import pytest


def structural_model(**kwargs):
    pytest.importorskip("lppr_dag._core")
    from lppr_dag.structural import StructuralModel

    return StructuralModel(**kwargs)


def tiny(**kwargs):
    return structural_model(
        y=[[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.2, 0.8]],
        donor=[0, 0, 1, 1],
        pert=[0, 0, 1, 1],
        cell_type=[0, 0, 1, 1],
        marker_mask=[[True, False], [False, True]],
        **kwargs,
    )


def test_prior_defaults_cover_every_hyperprior() -> None:
    pytest.importorskip("lppr_dag._core")
    from lppr_dag.structural import StructuralModel

    assert StructuralModel.prior_defaults() == {
        "tau_mu0": 1.0,
        "tau_gamma": 0.5,
        "tau_zeta": 0.5,
        "tau_d_scale": 0.5,
        "log_alpha0_mean": pytest.approx(np.log(20.0)),
        "log_alpha0_sd": 1.0,
    }


def test_prior_is_runtime_and_strict() -> None:
    with pytest.raises(ValueError, match="unknown prior hyper-parameter"):
        tiny(prior={"tau_delta": 0.5})
    with pytest.raises(ValueError):
        tiny(prior={"tau_d_scale": -1.0})


def test_prior_reaches_the_target() -> None:
    base = tiny()
    tight = tiny(prior={"tau_d_scale": 0.05})
    params = base.zeros_params()
    params["log_tau_d"] = np.log(0.5)
    lp_base, _ = base.logp_grad(params)
    lp_tight, _ = tight.logp_grad(params)
    half_normal = lambda tau, scale: -0.5 * (tau / scale) ** 2  # noqa: E731
    expected = half_normal(0.5, 0.05) - half_normal(0.5, 0.5)
    assert lp_tight - lp_base == pytest.approx(expected)


def test_sample_prior_and_simulate_usage() -> None:
    model = tiny()
    truth = model.sample_prior(seed=3)
    assert set(truth) == {
        "mu0",
        "gamma",
        "delta",
        "log_tau_d",
        "zeta",
        "log_alpha0",
    }
    assert np.all(truth["gamma"][~np.asarray(model.marker_mask)] == 0.0)
    usage = model.simulate_usage(truth, seed=4)
    assert usage.shape == (model.n, model.k)
    assert np.all(usage > 0.0)
    np.testing.assert_allclose(usage.sum(axis=1), 1.0)
    np.testing.assert_array_equal(usage, model.simulate_usage(truth, seed=4))


def test_sample_prior_follows_the_runtime_prior() -> None:
    tight = tiny(prior={"tau_d_scale": 0.01})
    wide = tiny(prior={"tau_d_scale": 2.0})
    median_tau = lambda model: np.median(  # noqa: E731
        [np.exp(model.sample_prior(seed=seed)["log_tau_d"]) for seed in range(60)]
    )
    assert median_tau(wide) > 10.0 * median_tau(tight)
