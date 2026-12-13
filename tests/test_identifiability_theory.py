"""Numerical confirmation of the DAG identifiability propositions.

Each experiment differentiates an expected-data map at a point, measures the
numerical null space of the Jacobian with an SVD, and checks that the
predicted invariance directions lie in it and that gauge constraints reduce
it to the expected rank.  The propositions being checked are stated in
``docs/identifiability-theory.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.identifiability_theory import (
    Layout,
    augmented_rank,
    concentration_dispersion,
    donor_scale,
    doubly_stochastic_gauge,
    finite_difference_jacobian,
    loading_rotation,
    null_space,
    numerical_rank,
    orthogonality_gauge,
    relative_residual,
    scale_gauge,
    structural_shift,
    structural_shift_disconnected,
    usage_structural,
)


def test_layout_packs_and_unpacks_named_blocks() -> None:
    layout = Layout.of(h0=(2, 3), u=(4, 2))
    values = {
        "h0": np.arange(6.0).reshape(2, 3),
        "u": np.arange(8.0).reshape(4, 2),
    }
    theta = layout.pack(values)
    assert theta.shape == (14,)
    unpacked = layout.unpack(theta)
    np.testing.assert_array_equal(unpacked["h0"], values["h0"])
    np.testing.assert_array_equal(unpacked["u"], values["u"])
    direction = layout.direction("u", np.ones((4, 2)))
    np.testing.assert_array_equal(direction[layout.slices["u"]], np.ones(8))
    assert direction[layout.slices["h0"]].sum() == 0.0


def test_finite_difference_jacobian_matches_a_linear_map() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(3, 4))
    jacobian = finite_difference_jacobian(lambda theta: matrix @ theta, np.ones(4))
    np.testing.assert_allclose(jacobian, matrix, atol=1e-8)


def test_numerical_rank_and_null_space_of_a_known_matrix() -> None:
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert numerical_rank(matrix) == 2
    basis = null_space(matrix)
    assert basis.shape == (3, 1)
    np.testing.assert_allclose(matrix @ basis, 0.0, atol=1e-12)
    assert relative_residual(matrix, np.array([0.0, 0.0, 1.0])) < 1e-12
    assert relative_residual(matrix, np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert augmented_rank(matrix, np.array([[0.0, 0.0, 1.0]])) == 3


def test_loading_rotation_is_the_full_general_linear_group() -> None:
    report = loading_rotation()
    # (k + l)(C + G) parameters, C*G data, gauge (k + l)^2.
    assert report["n_parameters"] == 50
    assert report["n_data"] == 25
    assert report["jacobian_rank"] == 25
    assert report["null_dim"] == 25
    assert report["rotation_residual"] < 1e-8
    assert report["scale_residual"] < 1e-8
    # Row-simplex usage leaves the row-stochastic subgroup m(m - 1).
    assert report["simplex_gauge_dim"] == 20
    assert report["simplex_residual"] < 1e-8
    assert report["constrained_rank"] == 50


def test_rank_deficient_loading_adds_flat_directions() -> None:
    report = loading_rotation(n_genes=7)
    # W = [U V] has rank m - 1 by construction, so for G > m the null space
    # is m^2 rotations plus (G - m) flat directions dH = z q^T with dW = 0,
    # z in ker W and q not in row(H).
    assert report["null_dim"] == 25 + (7 - 5)
    assert report["flat_dim"] == 7 - 5
    assert report["flat_residual"] < 1e-8


def test_orthogonality_leaves_only_block_diagonal_rotations() -> None:
    report = orthogonality_gauge()
    assert report["null_dim"] == 25
    assert report["exact_gauge_dim"] == 13  # k^2 + l^2
    assert report["cross_directions"] == 12  # 2kl
    assert report["block_constraint_derivative"] < 1e-8
    assert report["cross_constraint_derivative"] > 1e-3
    # To first order the constraint manifold is flat along k^2+l^2+kl.
    assert report["first_order_null_dim"] == 19
    assert report["canonical_pin_rank"] == report["n_parameters"]


def test_simplex_normalisation_fixes_the_scale_gauge() -> None:
    report = scale_gauge()
    assert report["max_diagonal_residual"] < 1e-8
    # Full-rank usage: only the trivial diagonal direction keeps the simplex.
    assert report["simplex_kernel_dim"] == 0
    # At baseline V = 0 the scale of the novel block is free.
    assert report["simplex_kernel_dim_baseline"] == 2


def test_doubly_stochastic_rotation_survives_both_simplices() -> None:
    report = doubly_stochastic_gauge()
    # The mean map has the full GL(k) rotation null space, k^2 = 9 ...
    assert report["null_dim"] == 9
    # ... of which U rows and H0 columns on their simplices leave the doubly
    # stochastic group, of dimension (k - 1)^2 = 4 at k = 3.
    assert report["doubly_stochastic_dim"] == 4
    assert report["constraint_kernel_dim"] == 4
    # Every DS(k) direction is an exact invariance of U H0 ...
    assert report["max_residual"] < 1e-8
    # ... and preserves both simplex constraints.
    assert report["max_row_sum_violation"] < 1e-12
    assert report["max_column_sum_violation"] < 1e-12
    # The diagonal scale is still a null direction of the mean, but it
    # violates both simplices, so only D = I survives them.
    assert report["diagonal_residual"] < 1e-8
    assert report["diagonal_row_sum_violation"] > 1e-2
    assert report["diagonal_column_sum_violation"] > 1e-2


def test_structural_shift_gauge_follows_the_design() -> None:
    report = structural_shift()
    # r = G + T - components = 3, null = r + k(1 + components).
    assert report["jacobian_rank"] == 6
    assert report["null_dim"] == 9
    assert report["max_shift_residual"] < 1e-8
    assert report["nonnull_residual"] > 1e-3
    # The naive coordinate pins (mu0, one gamma, one delta per programme)
    # leave two softmax directions alive, so they must not be reported as a
    # complete gauge: the corrected pin set is the one that reaches 15.
    assert report["naive_constrained_rank"] == 13
    assert report["naive_constrained_rank"] < report["n_parameters"]
    assert report["constrained_rank"] == report["n_parameters"]


def test_disconnected_design_has_one_extra_split_per_component() -> None:
    report = structural_shift_disconnected()
    # r = 2, null = r + k(1 + 2) = 11 and rank = (k - 1) r = 4.
    assert report["jacobian_rank"] == 4
    assert report["null_dim"] == 11
    assert report["max_shift_residual"] < 1e-8
    assert report["naive_constrained_rank"] < report["n_parameters"]
    assert report["constrained_rank"] == report["n_parameters"]


def test_usage_rotation_needs_the_structural_coefficient() -> None:
    report = usage_structural()
    # U -> U A, H0 -> A^{-1} H0, Beta -> A^{-1} Beta leaves (U H0, U Beta).
    assert report["coupled_max"] < 1e-8
    # Without the Beta half the novel softmax moves.
    assert report["truncated_min"] > 1e-4


def test_concentration_and_dispersion_are_confounded() -> None:
    report = concentration_dispersion()
    # The mean carries no information about either variance parameter.
    assert report["mean_rank"] == 0
    # The second moment identifies both, but weakly.
    assert report["variance_rank"] == 2
    assert report["variance_ratio"] > 1e-3
    # As the Dirichlet variance vanishes the alpha direction becomes null.
    assert report["large_alpha_rank"] == 1
    assert report["large_alpha_ratio"] < 1e-6
    # Pinning alpha restores the rank.
    assert report["pinned_rank"] == 2


def test_donor_scale_is_invisible_to_the_likelihood() -> None:
    report = donor_scale()
    assert report["log_tau_residual"] < 1e-12
    assert report["null_dim"] == 3
    assert report["constrained_rank"] == report["jacobian_rank"] + 1
