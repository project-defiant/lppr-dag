"""Sequential baseline: NMF on the residual after projecting out H0."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.sequential import SequentialFit, fit_sequential, nmf


def test_nmf_reconstructs_a_non_negative_low_rank_matrix() -> None:
    rng = np.random.default_rng(0)
    w_true = rng.gamma(2.0, 1.0, size=(15, 3))
    h_true = rng.gamma(2.0, 1.0, size=(3, 20))
    matrix = w_true @ h_true

    w, h = nmf(matrix, 3, n_iter=500, seed=1)

    assert w.shape == (15, 3)
    assert h.shape == (3, 20)
    relative = np.linalg.norm(matrix - w @ h) / np.linalg.norm(matrix)
    assert relative < 0.05


def test_nmf_rejects_negative_entries() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        nmf(np.array([[1.0, -1.0]]), 1)


def test_fit_sequential_recovers_the_novel_subspace() -> None:
    rng = np.random.default_rng(2)
    n_cells, n_genes = 40, 25
    h0 = np.zeros((2, n_genes))
    h0[0, :4] = [1.0, 0.8, 0.5, 0.3]
    h0[1, 4:8] = [0.9, 1.1, 0.6, 0.2]
    d_h = np.zeros((2, n_genes))
    d_h[0, 8:14] = [1.0, 0.5, 0.2, 0.4, 0.8, 0.1]
    d_h[1, 14:20] = [0.3, 0.9, 0.1, 0.7, 0.2, 1.0]
    treated = np.zeros(n_cells, dtype=bool)
    treated[:30] = True
    size_factor = rng.uniform(0.5, 2.0, n_cells)
    usage = np.zeros((n_cells, 2))
    usage[treated] = rng.dirichlet(np.ones(2), size=30)
    baseline = rng.dirichlet(np.ones(2), size=n_cells)
    counts = size_factor[:, None] * (
        baseline @ h0 + usage @ d_h
    )

    fit = fit_sequential(counts, size_factor, treated, h0, 2, seed=3)

    assert isinstance(fit, SequentialFit)
    assert np.all(fit.v >= 0.0)
    assert np.all(fit.v[~treated] == 0.0)
    assert fit.phi > 0.0
    q_true, _ = np.linalg.qr(d_h.T)
    q_hat, _ = np.linalg.qr(fit.d_h.T)
    cosines = np.linalg.svd(q_true.T @ q_hat, compute_uv=False)
    angles = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
    assert angles.max() < 10.0, angles


def test_fit_sequential_is_deterministic() -> None:
    rng = np.random.default_rng(4)
    counts = rng.poisson(4.0, size=(20, 12)).astype(float)
    size_factor = np.ones(20)
    treated = np.arange(20) < 15
    h0 = np.zeros((1, 12))
    h0[0, :3] = [1.0, 0.5, 0.2]

    first = fit_sequential(counts, size_factor, treated, h0, 2, seed=9)
    second = fit_sequential(counts, size_factor, treated, h0, 2, seed=9)

    np.testing.assert_array_equal(first.d_h, second.d_h)
    np.testing.assert_array_equal(first.v, second.v)
