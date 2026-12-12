"""Rotation non-identifiability of the loading/usage factorisation.

The likelihood depends on the loadings and usage only through their product.
Any invertible transformation that keeps both factors admissible leaves the
likelihood unchanged, so the split between H0 and dH (or between the novel
programmes) is not identified by the likelihood alone.
"""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.identifiability import (
    combined_rotation,
    loading_loglik,
    novel_rotation,
)


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_cells, n_genes, n_baseline, n_novel = 30, 12, 2, 2
    h0 = np.zeros((n_baseline, n_genes))
    h0[0, :3] = [1.0, 0.5, 0.3]
    h0[1, 3:6] = [0.8, 1.0, 0.4]
    d_h = np.zeros((n_novel, n_genes))
    d_h[0, 6:9] = [0.9, 0.4, 0.6]
    d_h[1, 9:12] = [0.5, 0.8, 1.0]
    u = rng.dirichlet(np.ones(n_baseline), size=n_cells)
    v = rng.dirichlet(np.ones(n_novel), size=n_cells)
    size_factor = rng.uniform(0.5, 2.0, n_cells)
    mu = size_factor[:, None] * (u @ h0 + v @ d_h)
    counts = rng.negative_binomial(8.0, 8.0 / (8.0 + mu))
    return counts, size_factor, u, v, h0, d_h


def test_combined_rotation_preserves_the_likelihood() -> None:
    counts, size_factor, u, v, h0, d_h = _data()
    loadings = np.vstack([h0, d_h])
    usage = np.hstack([u, v])
    before = loading_loglik(counts, size_factor, loadings, usage, phi=8.0)

    rotated_loadings, rotated_usage = combined_rotation(
        loadings, usage, angle=0.005, rng=np.random.default_rng(1)
    )

    after = loading_loglik(counts, size_factor, rotated_loadings, rotated_usage, phi=8.0)
    assert before == pytest.approx(after, rel=1e-10)
    assert np.all(rotated_usage >= 0.0)
    assert not np.allclose(rotated_loadings, loadings)


def test_novel_rotation_preserves_orthogonality_and_usage_positivity() -> None:
    rng = np.random.default_rng(2)
    h0 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    d_h = np.array([[0.0, 0.0, 1.0, 0.5], [0.0, 0.0, 0.2, 0.9]])
    v = rng.dirichlet(np.ones(2), size=20)

    rotated_dh, rotated_v = novel_rotation(d_h, v, mixing=0.3)

    np.testing.assert_allclose(rotated_dh @ h0.T, 0.0, atol=1e-12)
    np.testing.assert_allclose(rotated_v.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(rotated_v >= 0.0)
    np.testing.assert_allclose(rotated_v @ rotated_dh, v @ d_h, atol=1e-12)
    assert not np.allclose(rotated_dh, d_h)


def test_novel_rotation_needs_a_mixing_range() -> None:
    d_h = np.array([[1.0, 0.0], [0.0, 1.0]])
    v = np.array([[0.5, 0.5]])
    with pytest.raises(ValueError, match="mixing"):
        novel_rotation(d_h, v, mixing=0.5)
