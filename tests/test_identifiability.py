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
    match_programmes,
    novel_rotation,
    pivot_genes,
    principal_angles,
    triangular_pin,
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


def _pinned_problem(seed: int = 5):
    rng = np.random.default_rng(seed)
    d_h = np.array(
        [
            [1.0, 0.2, 0.0, 0.0, 0.1],
            [0.3, 0.9, 0.4, 0.0, 0.0],
            [0.0, 0.2, 0.8, 0.5, 0.1],
        ]
    )
    v = rng.dirichlet(np.ones(3), size=25)
    return d_h, v


def test_principal_angles_are_zero_for_the_same_subspace() -> None:
    d_h, _ = _pinned_problem()
    np.testing.assert_allclose(principal_angles(d_h, d_h), 0.0, atol=1e-8)
    mixing = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(principal_angles(d_h, mixing @ d_h), 0.0, atol=1e-8)


def test_principal_angles_truncate_a_rank_deficient_matrix() -> None:
    a = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    b = np.array([[0.5, 0.0, 0.0], [0.0, 1.0, 0.0]])
    angles = principal_angles(a, b)
    assert angles.shape == (1,)
    np.testing.assert_allclose(angles, 0.0, atol=1e-8)


def test_principal_angles_report_a_missing_direction() -> None:
    a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b = np.array([[1.0, 0.0, 0.0]])
    angles = principal_angles(a, b)
    assert angles.shape == (1,)
    np.testing.assert_allclose(angles, 0.0, atol=1e-8)
    c = np.array([[0.0, 0.0, 1.0]])
    np.testing.assert_allclose(principal_angles(a, c), 90.0, atol=1e-6)


def test_pivot_genes_select_an_invertible_block() -> None:
    d_h, _ = _pinned_problem()
    pivots = pivot_genes(d_h)
    assert pivots.shape == (3,)
    assert np.linalg.matrix_rank(d_h[:, pivots]) == 3

    # Genes 0, 1 and 2 carry the signal: the pivots must be those genes,
    # not indices into the programme axis.
    block_structured = np.array(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]
    )
    pivots = pivot_genes(block_structured)
    np.testing.assert_array_equal(np.sort(pivots), [0, 2, 3])


def test_triangular_pin_preserves_the_product_and_is_triangular() -> None:
    d_h, v = _pinned_problem()
    pinned_d_h, pinned_v = triangular_pin(d_h, v)
    np.testing.assert_allclose(pinned_v @ pinned_d_h, v @ d_h, atol=1e-12)
    pivots = pivot_genes(d_h)
    block = pinned_d_h[:, pivots]
    np.testing.assert_allclose(np.triu(block, k=1), 0.0, atol=1e-12)
    assert np.all(np.diag(block) > 0.0)


def test_triangular_pin_is_idempotent() -> None:
    d_h, v = _pinned_problem()
    pinned_d_h, pinned_v = triangular_pin(d_h, v)
    pivots = pivot_genes(d_h)
    again_d_h, again_v = triangular_pin(pinned_d_h, pinned_v, pivots=pivots)
    np.testing.assert_allclose(again_d_h, pinned_d_h, atol=1e-12)
    np.testing.assert_allclose(again_v, pinned_v, atol=1e-12)


def test_triangular_pin_rejects_a_singular_pivot_block() -> None:
    d_h = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    v = np.array([[0.5, 0.5]])
    with pytest.raises(ValueError, match="pivot"):
        triangular_pin(d_h, v, pivots=np.array([0, 1]))


def test_match_programmes_finds_the_best_permutation() -> None:
    truth = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    estimate = np.array([[0.0, 0.9, 0.0], [0.0, 0.0, -0.8], [0.7, 0.0, 0.0]])
    assignment, correlations = match_programmes(estimate, truth)
    np.testing.assert_array_equal(assignment, [1, 2, 0])
    np.testing.assert_allclose(correlations, [1.0, -1.0, 1.0], atol=1e-12)


def test_match_programmes_leaves_extra_estimates_unmatched() -> None:
    truth = np.array([[1.0, 0.0], [0.0, 1.0]])
    estimate = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    assignment, correlations = match_programmes(estimate, truth)
    matched = assignment >= 0
    assert assignment.shape == (3,)
    assert correlations.shape == (3,)
    assert matched.sum() == 2
    assert np.all(np.isfinite(correlations[matched]))
    assert np.all(assignment[~matched] == -1)
    assert np.all(np.isnan(correlations[~matched]))
    np.testing.assert_allclose(np.abs(correlations[matched]), 1.0)


def test_match_programmes_handles_more_truth_than_estimates() -> None:
    truth = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    estimate = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    assignment, correlations = match_programmes(estimate, truth)
    np.testing.assert_array_equal(assignment, [1, 2])
    np.testing.assert_allclose(np.abs(correlations), 1.0)


def test_match_programmes_beats_a_greedy_choice() -> None:
    # Greedy would take (row 0, truth 0) at 0.6; the joint optimum is 0.8 + 0.8.
    truth = np.array([[1.0, 0.0], [0.0, 1.0]])
    estimate = np.array([[0.6, 0.8], [0.8, 0.6]])
    assignment, correlations = match_programmes(estimate, truth)
    np.testing.assert_array_equal(assignment, [1, 0])
    np.testing.assert_allclose(correlations, [0.8, 0.8], atol=1e-12)
