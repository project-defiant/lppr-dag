"""Cross-checks of the geometry variants against the NumPy reference.

The Rust kernel owns the variants (softplus link, per-programme dispersion,
fixed usage); ``reference_logp`` is extended here to the same generative
model so the two independent implementations can be compared.
"""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag import HAS_CORE
from lppr_dag.reference import (
    ControlData,
    Prior,
    dim_variant,
    reference_logp,
)

pytestmark = pytest.mark.skipif(not HAS_CORE, reason="Rust extension not built")


def small_data() -> ControlData:
    rng = np.random.default_rng(3)
    counts = rng.poisson(3.0, size=(6, 5)).astype(np.float64)
    return ControlData(
        counts=counts,
        size_factors=np.array([1.0, 1.5, 0.7, 2.0, 1.1, 0.9]),
        cell_type=np.array([0, 0, 1, 1, 0, 1]),
        n_cell_type=2,
        k=3,
        donor=np.array([0, 1, 0, 1, 0, 1]),
        batch=np.array([[0.5], [-0.5], [0.5], [-0.5], [0.5], [-0.5]]),
    )


def theta_for(
    data: ControlData,
    dispersion: str = "scalar",
    fixed_u=None,
    eps0_prior: str = "spike-slab",
) -> np.ndarray:
    total = dim_variant(
        data, dispersion=dispersion, fixed_u=fixed_u, eps0_prior=eps0_prior
    )
    return 0.15 * np.sin(1.7 * np.arange(total)) + 0.05 * np.cos(0.31 * np.arange(total))


def rust_model(data: ControlData, **kwargs):
    from lppr_dag import BaselineModel

    return BaselineModel(
        np.ascontiguousarray(data.counts),
        np.ascontiguousarray(data.size_factors),
        np.ascontiguousarray(data.donor),
        np.ascontiguousarray(data.cell_type),
        data.n_cell_type,
        data.k,
        batch=np.ascontiguousarray(data.batch) if data.b else None,
        **kwargs,
    )


@pytest.mark.parametrize("link", ["softmax", "softplus"])
def test_link_variant_matches_the_reference(link: str) -> None:
    data = small_data()
    theta = theta_for(data)
    expected = reference_logp(theta, data, link=link)
    got = rust_model(data, link=link).logp(theta)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_per_programme_dispersion_matches_the_reference() -> None:
    data = small_data()
    theta = theta_for(data, dispersion="per-programme")
    expected = reference_logp(theta, data, dispersion="per-programme")
    got = rust_model(data, dispersion="per-programme").logp(theta)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_fixed_u_matches_the_reference() -> None:
    data = small_data()
    rng = np.random.default_rng(5)
    u = rng.dirichlet(np.ones(data.k), size=data.n)
    theta = theta_for(data, fixed_u=u)
    expected = reference_logp(theta, data, fixed_u=u)
    got = rust_model(data, fixed_u=u).logp(theta)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "eps0_prior", ["regularised-horseshoe", "marginalised-indicator"]
)
def test_eps0_prior_variant_matches_the_reference(eps0_prior: str) -> None:
    data = small_data()
    theta = theta_for(data, eps0_prior=eps0_prior)
    expected = reference_logp(theta, data, eps0_prior=eps0_prior)
    got = rust_model(data, eps0_prior=eps0_prior).logp(theta)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_eps0_prior_variants_add_their_auxiliary_coordinates() -> None:
    data = small_data()
    base = dim_variant(data)
    assert dim_variant(data, eps0_prior="regularised-horseshoe") == base + (data.k - 1) * data.g + 1
    assert dim_variant(data, eps0_prior="marginalised-indicator") == base + 1


def test_ppc_accepts_per_entry_concentration() -> None:
    from lppr_dag.diagnostics import posterior_predictive_check

    rng = np.random.default_rng(1)
    counts = rng.poisson(2.0, size=(4, 3)).astype(np.float64)
    mean = rng.uniform(1.0, 3.0, size=(5, 4, 3))
    phi = rng.uniform(1.0, 5.0, size=(5, 4, 3))
    groups = np.array([0, 0, 1, 1])
    results = posterior_predictive_check(counts, mean, phi, groups)
    assert len(results) == 2 * 3  # 2 groups x 3 statistics
    for result in results:
        assert 0.0 <= result.p_value <= 1.0
