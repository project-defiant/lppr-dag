"""NumPyro reference validation of the baseline model on simulated data."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.reference import (
    ControlData,
    Prior,
    dim,
    numpyro_logp,
    pack,
    reference_logp,
    run_mcmc,
    simulate_counts,
    unpack,
)


def control_data(counts: np.ndarray | None = None) -> ControlData:
    n, g, k, t, b, a = 8, 6, 2, 2, 1, 2
    if counts is None:
        counts = np.arange(n * g, dtype=np.float64).reshape(n, g) % 5.0
    annotations = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [0.0, 0.0],
            [0.25, 0.75],
        ]
    )
    return ControlData(
        counts=counts,
        size_factors=np.linspace(0.8, 1.6, n),
        cell_type=np.array([0, 1] * (n // 2)),
        n_cell_type=t,
        k=k,
        donor=np.arange(n) % 2,
        batch=np.linspace(-0.5, 0.5, n).reshape(n, b),
        annotations=annotations,
    )


def random_theta(data: ControlData, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.7 * rng.standard_normal(dim(data))


def planted_params(data: ControlData) -> dict[str, np.ndarray]:
    n, g, k, t, b, a = data.n, data.g, data.k, data.t, data.b, data.a
    u_free = np.full((n, k - 1), 1.2)
    u_free[n // 2 :] = -1.2
    eps0 = np.zeros((k - 1, g))
    eps0[0, : g // 2] = 2.0
    eps0[0, g // 2 :] = -2.0
    return {
        "u_free": u_free,
        "gamma": np.zeros((k - 1, t - 1)),
        "zeta": np.zeros((k, b)),
        "mu0": np.zeros(k - 1),
        "phi0": np.zeros(k - 1),
        "psi0": np.zeros((k, a)),
        "eps0": eps0,
        "log_phi": np.log(10.0),
    }


def test_numpyro_matches_the_numpy_reference():
    data = control_data()
    theta = random_theta(data)
    assert np.isfinite(reference_logp(theta, data))
    assert numpyro_logp(theta, data) == pytest.approx(
        reference_logp(theta, data), rel=1e-10, abs=1e-10
    )


def test_numpyro_matches_the_reference_for_a_non_unit_annotation_slab():
    data = control_data()
    theta = random_theta(data, seed=2)
    prior = Prior(annotation_sd=0.25)
    assert numpyro_logp(theta, data, prior) == pytest.approx(
        reference_logp(theta, data, prior), rel=1e-10, abs=1e-10
    )


def test_annotation_slab_is_a_runtime_prior():
    from lppr_dag.reference import normal_logp, unpack

    data = control_data()
    theta = random_theta(data, seed=7)
    base = reference_logp(theta, data, Prior(annotation_sd=1.0))
    tight = reference_logp(theta, data, Prior(annotation_sd=0.25))
    psi0 = unpack(theta, data)["psi0"]
    expected = np.sum(normal_logp(psi0, 0.25) - normal_logp(psi0, 1.0))
    assert tight - base == pytest.approx(expected)


def test_sample_prior_params_uses_the_annotation_slab():
    from lppr_dag.reference import sample_prior_params

    data = control_data()
    values = np.concatenate(
        [
            sample_prior_params(data, Prior(annotation_sd=5.0), seed=seed)["psi0"].ravel()
            for seed in range(200)
        ]
    )
    assert np.std(values) == pytest.approx(5.0, rel=0.1)


def test_reference_logp_is_reproducible_from_unpack_pack():
    data = control_data()
    theta = random_theta(data, seed=3)
    params = unpack(theta, data)
    assert np.allclose(pack(params, data), theta)


def test_numpyro_recovers_the_planted_loading_matrix():
    template = control_data()
    params = planted_params(template)
    counts = simulate_counts(params, template)
    data = control_data(counts=counts)
    mcmc = run_mcmc(data, Prior(), num_warmup=200, num_samples=200, seed=1)
    samples = mcmc.get_samples()
    from lppr_dag.reference import expand_eps0, expand_sum_zero

    eta = expand_sum_zero(samples["phi0"].mean(axis=0), data.k)[:, None] + expand_eps0(
        samples["eps0"].mean(axis=0), data.k
    )
    h0_post = np.exp(eta - eta.max(axis=0, keepdims=True))
    h0_post /= h0_post.sum(axis=0, keepdims=True)
    planted = expand_eps0(params["eps0"], data.k)
    planted_h0 = np.exp(planted - planted.max(axis=0, keepdims=True))
    planted_h0 /= planted_h0.sum(axis=0, keepdims=True)
    # Programme labels are exchangeable: score the best of the two label
    # assignments for k = 2.
    identity = _mean_row_cosine(h0_post, planted_h0)
    swapped = _mean_row_cosine(h0_post[::-1], planted_h0)
    assert max(identity, swapped) > 0.7, f"identity={identity}, swapped={swapped}"
    assert np.mean(np.exp(samples["log_phi"])) > 0.0


def _mean_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    values = []
    for row_a, row_b in zip(a, b):
        values.append(float(np.dot(row_a, row_b) / (np.linalg.norm(row_a) * np.linalg.norm(row_b))))
    return float(np.mean(values))


def test_rust_binding_matches_the_reference_logp():
    core = pytest.importorskip("lppr_dag._core")
    data = control_data()
    theta = random_theta(data, seed=5)
    model = core.BaselineModel(
        np.ascontiguousarray(data.counts),
        np.ascontiguousarray(data.size_factors),
        np.ascontiguousarray(data.donor),
        np.ascontiguousarray(data.cell_type),
        data.n_cell_type,
        data.k,
        batch=np.ascontiguousarray(data.batch),
        annotations=np.ascontiguousarray(data.annotations),
        annotation_sd=1.0,
    )
    assert model.dim() == dim(data)
    assert model.logp(theta) == pytest.approx(reference_logp(theta, data), rel=1e-10)
    grad = model.grad(theta)
    h = 1e-6
    for i in range(theta.size):
        plus = theta.copy()
        minus = theta.copy()
        plus[i] += h
        minus[i] -= h
        fd = (reference_logp(plus, data) - reference_logp(minus, data)) / (2 * h)
        assert grad[i] == pytest.approx(fd, rel=1e-5, abs=1e-6), f"coordinate {i}"


def test_rust_binding_samples():
    core = pytest.importorskip("lppr_dag._core")
    data = control_data()
    model = core.BaselineModel(
        np.ascontiguousarray(data.counts),
        np.ascontiguousarray(data.size_factors),
        np.ascontiguousarray(data.donor),
        np.ascontiguousarray(data.cell_type),
        data.n_cell_type,
        data.k,
        batch=np.ascontiguousarray(data.batch),
        annotations=np.ascontiguousarray(data.annotations),
    )
    draws = model.sample(draws=20, warmup=20, seed=0, maxdepth=4)
    assert draws["h0"].shape == (20, data.k * data.g)
    assert draws["u"].shape == (20, data.n * data.k)
    assert np.allclose(draws["h0"].reshape(20, data.k, data.g).sum(axis=1), 1.0)
    assert np.allclose(draws["u"].reshape(20, data.n, data.k).sum(axis=2), 1.0)


def test_sample_prior_params_matches_the_layout():
    from lppr_dag.reference import sample_prior_params

    data = control_data()
    params = sample_prior_params(data, seed=0)
    theta = pack(params, data)
    assert theta.shape == (dim(data),)
    assert np.all(np.isfinite(theta))
    assert params["eps0"].shape == (data.k - 1, data.g)
    assert params["gamma"].shape == (data.k - 1, data.t - 1)


@pytest.mark.parametrize(
    "eps0_prior", ["regularised-horseshoe", "marginalised-indicator"]
)
def test_sample_prior_params_supports_the_eps0_variants(eps0_prior: str):
    from lppr_dag.reference import sample_prior_params

    data = control_data()
    params = sample_prior_params(data, seed=0, eps0_prior=eps0_prior)
    assert params["eps0"].shape == (data.k - 1, data.g)
    assert np.all(np.isfinite(params["eps0"]))


def test_prior_usage_follows_the_dirichlet_around_m0():
    """The prior draw of U must be Dirichlet(alpha0 * m0), not N(0, 1) logits.

    Under the correct prior the probability integral transform of every U
    component, with Beta(alpha0*m0_j, alpha0*(1-m0_j)) as its marginal, is
    uniform. An independent logit-normal draw is not.
    """
    from scipy.stats import beta, kstest

    from lppr_dag.reference import (
        expand_gamma,
        expand_sum_zero,
        sample_prior_params,
        softmax,
    )

    data = control_data()
    prior = Prior()
    pit = []
    for seed in range(200):
        params = sample_prior_params(data, prior, seed=seed)
        v = (
            expand_sum_zero(params["mu0"], data.k)[None, :]
            + expand_gamma(params["gamma"], data.k, data.t)[:, data.cell_type].T
            + data.batch @ params["zeta"].T
        )
        m0 = softmax(v, axis=1)
        u = softmax(
            np.concatenate([params["u_free"], np.zeros((data.n, 1))], axis=1), axis=1
        )
        for cell in range(data.n):
            for j in range(data.k):
                a = prior.alpha0 * m0[cell, j]
                b = prior.alpha0 * (1.0 - m0[cell, j])
                pit.append(beta.cdf(u[cell, j], a, b))
    assert kstest(pit, "uniform").pvalue > 0.01


def test_prior_usage_matches_the_rust_prior_draw():
    core = pytest.importorskip("lppr_dag._core")
    from scipy.stats import ks_2samp

    from lppr_dag.reference import sample_prior_params, softmax

    data = control_data()
    model = core.BaselineModel(
        np.ascontiguousarray(data.counts),
        np.ascontiguousarray(data.size_factors),
        np.ascontiguousarray(data.donor),
        np.ascontiguousarray(data.cell_type),
        data.n_cell_type,
        data.k,
        batch=np.ascontiguousarray(data.batch),
        annotations=np.ascontiguousarray(data.annotations),
    )
    rust = np.concatenate([model.sample_prior(seed)["u"].ravel() for seed in range(200)])
    python = np.concatenate(
        [
            softmax(
                np.concatenate(
                    [sample_prior_params(data, Prior(), seed=seed)["u_free"],
                     np.zeros((data.n, 1))],
                    axis=1,
                ),
                axis=1,
            ).ravel()
            for seed in range(200)
        ]
    )
    assert ks_2samp(rust, python).statistic < 0.05
