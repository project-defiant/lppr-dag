"""Tests of the latent cell-type mixture and its observed-label special case."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.latent import (
    adjusted_rand_index,
    dirichlet_logpmf,
    fit_mixture,
    fit_observed,
    gamma_cosine,
    match_gamma,
    softmax,
)


def planted(rng: np.random.Generator, n: int = 120, k: int = 3, t: int = 3):
    """Well-separated usage clusters with a planted gamma."""
    gamma = rng.normal(0.0, 2.0, (t, k))
    mu0 = rng.normal(0.0, 0.2, k)
    labels = rng.integers(0, t, n)
    m0 = softmax(mu0[None, :] + gamma[labels], axis=1)
    u = np.stack([rng.dirichlet(20.0 * row) for row in m0])
    return u, labels, gamma, mu0


def test_softmax_and_dirichlet_match_scipy():
    from scipy.stats import dirichlet

    rng = np.random.default_rng(0)
    u = rng.dirichlet(np.ones(4), size=6)
    concentration = rng.uniform(0.5, 3.0, (6, 4))
    ours = dirichlet_logpmf(u, concentration)
    theirs = np.array(
        [dirichlet.logpdf(u[i], concentration[i]) for i in range(6)]
    )
    np.testing.assert_allclose(ours, theirs, rtol=1e-10)

    values = rng.normal(size=(5, 3))
    m = softmax(values, axis=1)
    np.testing.assert_allclose(m.sum(axis=1), 1.0)
    assert np.all(m > 0.0)


def test_adjusted_rand_index_is_permutation_invariant():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert adjusted_rand_index(a, a) == pytest.approx(1.0)
    assert adjusted_rand_index(a, np.array([2, 2, 0, 0, 1, 1])) == pytest.approx(1.0)
    assert adjusted_rand_index(a, np.array([0, 1, 0, 1, 0, 1])) < 0.1


def test_observed_fit_recovers_a_planted_gamma():
    rng = np.random.default_rng(1)
    u, labels, gamma, _ = planted(rng)
    fit = fit_observed(u, labels, n_types=3, alpha0=20.0)
    matched, truth = match_gamma(fit.gamma, gamma)
    for a, b in zip(matched, truth):
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        assert a @ b / denominator > 0.95


def test_mixture_recovers_well_separated_labels():
    rng = np.random.default_rng(2)
    u, labels, gamma, _ = planted(rng)
    fit = fit_mixture(u, n_types=3, alpha0=20.0, restarts=3, seed=0)
    assert adjusted_rand_index(fit.labels, labels) > 0.9
    matched, truth = match_gamma(fit.gamma, gamma)
    for a, b in zip(matched, truth):
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        assert a @ b / denominator > 0.8


def test_mixture_responsibilities_are_a_distribution():
    rng = np.random.default_rng(3)
    u, _, _, _ = planted(rng, n=20)
    fit = fit_mixture(u, n_types=3, restarts=1, seed=0)
    np.testing.assert_allclose(fit.responsibilities.sum(axis=1), 1.0)
    assert np.all(fit.responsibilities >= 0.0)
    assert fit.labels.shape == (20,)


def test_mixture_with_one_component_is_the_observed_model():
    rng = np.random.default_rng(4)
    u, _, _, _ = planted(rng, n=30)
    fit = fit_mixture(u, n_types=1, restarts=1, seed=1)
    assert fit.gamma.shape == (1, 3)
    np.testing.assert_allclose(fit.responsibilities, 1.0)


def test_gamma_cosine_of_one_component_is_zero():
    # A single row double-centres to zero up to floating-point dust, and the
    # truth may still have several components: the cosine must be 0, not an
    # arbitrary ratio of the dust to a real norm.
    posterior = np.array([[0.7, -0.3, 1.1, 0.2]])
    truth = np.array(
        [[1.0, -1.0, 0.5, -0.5], [0.2, 0.3, -0.4, 0.1], [-1.0, 0.5, 0.5, 0.0]]
    )
    assert gamma_cosine(posterior, truth) == 0.0


def test_gamma_cosine_is_invariant_to_component_order():
    rng = np.random.default_rng(6)
    truth = rng.normal(size=(3, 5))
    posterior = truth[[2, 0, 1]] + 0.01 * rng.normal(size=(3, 5))
    assert gamma_cosine(posterior, truth) > 0.99
