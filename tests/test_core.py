"""The Python bindings expose the Rust novel-programme kernel faithfully."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from conftest import import_core


def _reference_logp(
    *,
    residual: np.ndarray,
    size_factor: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    a: np.ndarray,
    v: np.ndarray,
    phi: float,
    nu0: np.ndarray,
    gamma1: np.ndarray,
    beta: np.ndarray,
    baseline_usage: np.ndarray,
    cell_type: np.ndarray,
    included: np.ndarray,
    alpha1: float,
    pi0: float,
    tau: float,
    kappa: float,
    phi_log_mean: float,
    phi_log_sd: float,
    nu0_sd: float,
    nu0_shift_sd: float,
    tau_shape: float,
    tau_rate: float,
    log_tau_gamma1: float,
    log_tau_beta: float,
) -> float:
    """Independent numpy/scipy transcription of the joint density."""
    q, _ = np.linalg.qr(h0.T)
    included = np.asarray(included, dtype=bool).reshape(a.shape)
    dh = np.empty_like(a)
    for l in range(a.shape[0]):
        keep = included[l]
        masked = np.where(keep, a[l], 0.0)
        h = q[keep].T @ q[keep]
        u = np.linalg.pinv(h) @ (q.T @ masked)
        dh[l] = masked - np.where(keep, q @ u, 0.0)
    n_cells, n_genes = residual.shape
    n_novel = a.shape[0]

    # Negative binomial.
    total = 0.0
    for c in range(n_cells):
        if not treated[c]:
            continue
        for g in range(n_genes):
            mu = size_factor[c] * (v[c] @ dh[:, g])
            r = residual[c, g]
            if mu == 0.0 and r == 0.0:
                continue
            total += (
                gammaln(r + phi)
                - gammaln(phi)
                - gammaln(r + 1.0)
                + phi * np.log(phi / (phi + mu))
                + r * np.log(mu / (phi + mu))
            )

    # Dirichlet usage prior.
    eta = (
        nu0[None, :]
        + gamma1[cell_type]
        + baseline_usage @ beta
    )
    eta -= eta.max(axis=1, keepdims=True)
    mean = np.exp(eta)
    mean /= mean.sum(axis=1, keepdims=True)
    for c in range(n_cells):
        if not treated[c]:
            continue
        conc = alpha1 * mean[c]
        total += gammaln(conc.sum()) - gammaln(conc).sum()
        total += ((conc - 1.0) * np.log(v[c])).sum()

    # Novelty spike-and-slab.
    column_norm = np.sqrt((h0**2).sum(axis=0))
    novelty = 1.0 - column_norm / column_norm.max()
    pi = 1.0 / (1.0 + np.exp(-(np.log(pi0 / (1.0 - pi0)) + kappa * novelty)))
    for l in range(n_novel):
        for g in range(n_genes):
            if included[l, g]:
                total += (
                    np.log(pi[g])
                    - 0.5 * np.log(2.0 * np.pi * tau**2)
                    - 0.5 * dh[l, g] ** 2 / tau**2
                )
            else:
                total += np.log(1.0 - pi[g])

    # Log-normal prior on phi.
    z = (np.log(phi) - phi_log_mean) / phi_log_sd
    total += (
        -np.log(phi)
        - np.log(phi_log_sd * np.sqrt(2.0 * np.pi))
        - 0.5 * z**2
    )

    # Usage-regression priors: nu0 sum-zero contrast x shift, hierarchical
    # gamma1 and beta with inverse-gamma variances sampled through log tau.
    mean_nu0 = nu0.mean()
    contrast = ((nu0 - mean_nu0) ** 2).sum()
    total += -0.5 * contrast / nu0_sd**2 - 0.5 * mean_nu0**2 / nu0_shift_sd**2
    total += -0.5 * (nu0.size - 1) * np.log(2.0 * np.pi * nu0_sd**2)
    total += -0.5 * np.log(2.0 * np.pi * nu0_shift_sd**2)
    for values, log_tau in (
        (gamma1.ravel(), log_tau_gamma1),
        (beta.ravel(), log_tau_beta),
    ):
        variance = np.exp(2.0 * log_tau)
        total += -0.5 * (values**2).sum() / variance
        total += -0.5 * values.size * np.log(2.0 * np.pi * variance)
        total += -tau_shape * np.log(variance) - tau_rate / variance
        total += np.log(2.0) + tau_shape * np.log(tau_rate) - gammaln(tau_shape)
    return float(total)


def _model(core):
    return core.NovelModel(
        residual=[
            0.0, 0.0, 0.0, 3.0, 1.0,
            0.0, 0.0, 1.0, 0.0, 2.0,
            0.0, 0.0, 2.0, 2.0, 0.0,
            9.0, 9.0, 9.0, 9.0, 9.0,
        ],
        n_genes=5,
        size_factor=[1.0, 1.2, 0.8, 5.0],
        treated=[True, True, True, False],
        h0=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        n_baseline=2,
        n_novel=2,
        n_types=2,
        dirichlet_concentration=4.0,
        novelty_pi0=0.4,
        novelty_slab=1.5,
        novelty_kappa=1.0,
        phi_log_mean=0.0,
        phi_log_sd=1.0,
        nu0_sd=1.0,
        nu0_shift_sd=5.0,
        tau_shape=3.0,
        tau_rate=0.5,
    )


def _state(core):
    return core.NovelState(
        a=[0.0, 0.0, 0.5, 0.2, 0.3, 0.0, 0.0, 0.2, 0.4, 0.1],
        v=[0.4, 0.6, 0.7, 0.3, 0.2, 0.8, 0.0, 0.0],
        phi=2.5,
        nu0=[0.1, -0.2],
        gamma1=[0.3, -0.1, -0.2, 0.4],
        beta=[0.2, -0.3, 0.1, 0.5],
        log_tau_gamma1=0.0,
        log_tau_beta=0.0,
    )


def test_logp_matches_an_independent_reference() -> None:
    core = import_core()
    model = _model(core)
    state = _state(core)
    cell_type = [0, 1, 0, 1]
    baseline_usage = [0.5, 0.2, 0.1, 0.7, 0.4, 0.4, 0.0, 0.0]
    included = [True, False, True, True, False, True, True, False, True, True]

    value = model.logp(
        state,
        cell_type=cell_type,
        baseline_usage=baseline_usage,
        included=included,
    )

    expected = _reference_logp(
        residual=np.array(
            [
                [0.0, 0.0, 0.0, 3.0, 1.0],
                [0.0, 0.0, 1.0, 0.0, 2.0],
                [0.0, 0.0, 2.0, 2.0, 0.0],
                [9.0, 9.0, 9.0, 9.0, 9.0],
            ]
        ),
        size_factor=np.array([1.0, 1.2, 0.8, 5.0]),
        treated=np.array([True, True, True, False]),
        h0=np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0]]),
        a=np.array([[0.0, 0.0, 0.5, 0.2, 0.3], [0.0, 0.0, 0.2, 0.4, 0.1]]),
        v=np.array([[0.4, 0.6], [0.7, 0.3], [0.2, 0.8], [0.0, 0.0]]),
        phi=2.5,
        nu0=np.array([0.1, -0.2]),
        gamma1=np.array([[0.3, -0.1], [-0.2, 0.4]]),
        beta=np.array([[0.2, -0.3], [0.1, 0.5]]),
        baseline_usage=np.array([[0.5, 0.2], [0.1, 0.7], [0.4, 0.4], [0.0, 0.0]]),
        cell_type=np.array([0, 1, 0, 1]),
        included=included,
        alpha1=4.0,
        pi0=0.4,
        tau=1.5,
        kappa=1.0,
        phi_log_mean=0.0,
        phi_log_sd=1.0,
        nu0_sd=1.0,
        nu0_shift_sd=5.0,
        tau_shape=3.0,
        tau_rate=0.5,
        log_tau_gamma1=0.0,
        log_tau_beta=0.0,
    )
    assert value == expected or abs(value - expected) < 1e-10


def test_d_h_is_orthogonal_and_gradient_matches_finite_differences() -> None:
    core = import_core()
    model = _model(core)
    state = _state(core)
    cell_type = [0, 1, 0, 1]
    baseline_usage = [0.5, 0.2, 0.1, 0.7, 0.4, 0.4, 0.0, 0.0]
    included = [True, False, True, True, False, True, True, False, True, True]

    included = [True, False, True, True, False, True, True, False, True, True]
    dh = np.array(model.d_h(state.a, included)).reshape(2, 5)
    h0 = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0]])
    np.testing.assert_allclose(dh @ h0.T, 0.0, atol=1e-12)
    for i, keep in enumerate(included):
        if not keep:
            assert dh.ravel()[i] == 0.0

    value, grad = model.logp_grad(
        state,
        cell_type=cell_type,
        baseline_usage=baseline_usage,
        included=included,
    )
    eps = 1e-6
    for i in range(len(state.a)):
        plus = list(state.a)
        plus[i] += eps
        minus = list(state.a)
        minus[i] -= eps
        state_plus = core.NovelState(
            a=plus,
            v=list(state.v),
            phi=state.phi,
            nu0=list(state.nu0),
            gamma1=list(state.gamma1),
            beta=list(state.beta),
            log_tau_gamma1=state.log_tau_gamma1,
            log_tau_beta=state.log_tau_beta,
        )
        state_minus = core.NovelState(
            a=minus,
            v=list(state.v),
            phi=state.phi,
            nu0=list(state.nu0),
            gamma1=list(state.gamma1),
            beta=list(state.beta),
            log_tau_gamma1=state.log_tau_gamma1,
            log_tau_beta=state.log_tau_beta,
        )
        fd = (
            model.logp(state_plus, cell_type, baseline_usage, included)
            - model.logp(state_minus, cell_type, baseline_usage, included)
        ) / (2 * eps)
        assert abs(fd - grad.a[i]) < 1e-5 * max(1.0, abs(fd))


def test_inclusion_probability_favours_genes_without_baseline_loading() -> None:
    core = import_core()
    model = _model(core)
    assert model.inclusion_probability(0) < model.inclusion_probability(2)
