"""NNLS projection of treated cells onto H0 and the residual it leaves."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.residual import ErrorPropagation, ResidualFit, project_onto_h0, propagate_error


def _fixture(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cells, n_genes, n_programmes = 12, 40, 3
    h0 = rng.gamma(shape=2.0, scale=1.0, size=(n_programmes, n_genes))
    usage = rng.gamma(shape=2.0, scale=1.0, size=(n_cells, n_programmes))
    size_factor = rng.uniform(0.5, 2.0, size=n_cells)
    counts = size_factor[:, None] * (usage @ h0)
    return counts, size_factor, h0, usage


def test_noiseless_projection_recovers_usage_and_leaves_no_residual() -> None:
    counts, size_factor, h0, usage = _fixture()
    fit = project_onto_h0(counts, size_factor, h0)

    assert isinstance(fit, ResidualFit)
    np.testing.assert_allclose(fit.usage, usage, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(fit.residual, 0.0, atol=1e-8)
    assert fit.clipped_fraction == 0.0
    assert fit.kkt_violation < 1e-8


def test_usage_is_non_negative() -> None:
    h0 = np.array([[1.0, 1.0, 0.0, 0.0]])
    counts = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]])
    size_factor = np.ones(2)

    fit = project_onto_h0(counts, size_factor, h0)

    assert np.all(fit.usage >= 0.0)
    assert fit.usage[0, 0] == 0.0
    assert fit.usage[1, 0] > 0.0


def test_negative_raw_residuals_are_clipped_and_counted() -> None:
    h0 = np.array([[1.0, 1.0, 0.0, 0.0]])
    counts = np.array([[1.0, 0.0, 0.0, 0.0]])
    size_factor = np.ones(1)

    fit = project_onto_h0(counts, size_factor, h0)

    # The best non-negative fit overshoots half the genes on average, so the
    # raw residual has negative entries that the reported residual clips.
    assert np.any(fit.raw_residual < 0.0)
    assert np.all(fit.residual >= 0.0)
    assert fit.clipped_fraction > 0.0
    np.testing.assert_allclose(
        fit.residual, np.clip(fit.raw_residual, 0.0, None)
    )


def test_kkt_conditions_hold_for_a_noisy_projection() -> None:
    rng = np.random.default_rng(3)
    h0 = rng.gamma(2.0, 1.0, size=(2, 15))
    counts = rng.poisson(5.0, size=(10, 15)).astype(float)
    size_factor = rng.uniform(0.5, 2.0, size=10)

    fit = project_onto_h0(counts, size_factor, h0)

    assert fit.kkt_violation < 1e-8


def test_error_propagation_closed_form() -> None:
    # One programme on one gene: Cov(u) = sigma^2 / s^2 / ||h||^2.
    h0 = np.array([[2.0, 0.0]])
    counts = np.array([[4.0, 0.0]])
    size_factor = np.array([2.0])
    fit = project_onto_h0(counts, size_factor, h0)
    sigma2 = 0.25

    prop = propagate_error(fit, h0, size_factor, sigma2)

    assert isinstance(prop, ErrorPropagation)
    expected = np.sqrt(sigma2 / size_factor[0] ** 2 / 4.0)
    np.testing.assert_allclose(prop.usage_se[0, 0], expected)
    # Residual sd: sqrt(sigma^2 + s^2 h^T Cov(u) h) = sqrt(2 * sigma^2).
    np.testing.assert_allclose(prop.residual_sd[0, 0], np.sqrt(2.0 * sigma2))
    np.testing.assert_allclose(prop.residual_sd[0, 1], np.sqrt(sigma2))


def test_error_propagation_grows_with_noise_and_vanishes_without_it() -> None:
    counts, size_factor, h0, _ = _fixture()
    fit = project_onto_h0(counts, size_factor, h0)

    zero = propagate_error(fit, h0, size_factor, 0.0)
    small = propagate_error(fit, h0, size_factor, 1e-4)
    large = propagate_error(fit, h0, size_factor, 1.0)

    np.testing.assert_allclose(zero.usage_se, 0.0)
    np.testing.assert_allclose(zero.residual_sd, 0.0)
    assert np.all(large.usage_se >= small.usage_se)
    assert np.all(large.residual_sd >= small.residual_sd)


def test_shape_validation() -> None:
    h0 = np.ones((2, 3))
    with pytest.raises(ValueError, match="size_factor"):
        project_onto_h0(np.ones((2, 3)), np.ones(3), h0)
    with pytest.raises(ValueError, match="genes"):
        project_onto_h0(np.ones((2, 4)), np.ones(2), h0)
    with pytest.raises(ValueError, match="negative"):
        project_onto_h0(-np.ones((2, 3)), np.ones(2), h0)
