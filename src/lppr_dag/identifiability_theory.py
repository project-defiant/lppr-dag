"""Numerical confirmation of the DAG identifiability propositions.

The theory is stated in ``docs/identifiability-theory.md``.  Each experiment
here differentiates an expected-data map at a point, measures the numerical
null space of the Jacobian with an SVD, and checks that

- the predicted invariance directions lie in the null space, and
- gauge constraints reduce the null space to the expected dimension.

The DAG of ``docs/dag.md`` writes the expected counts as
``mu = s * (U H0 + V dH)`` and the structural mean usage as
``m0 = softmax(mu0 + gamma[:, t] + delta[group])``.  The experiments isolate
the blocks of that map: loading/usage rotations, the orthogonality section,
the simplex scale gauge and the doubly stochastic residual of the double
simplex, the softmax shift gauge, the usage/structural coupling through
``Beta``, the concentration/dispersion pair and the donor scale ``tau_d``.

A direction is a vector in the parameter space of a :class:`Layout`; the
relative residual of a direction ``v`` is ``||J v|| / (||J|| ||v||)``, so an
exact invariance is a direction with a residual at the finite-difference
noise level (about ``1e-9``) regardless of the scale of the parameters.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Generic linear algebra
# ---------------------------------------------------------------------------


def finite_difference_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    step: float = 1e-6,
) -> np.ndarray:
    """Central-difference Jacobian of ``function`` at ``theta``.

    Parameters
    ----------
    function
        Maps a flat parameter vector to a flat data vector.
    theta
        Point at which to differentiate.
    step
        Relative step; the absolute step is ``step * max(1, |theta[j]|)``.

    Returns
    -------
    numpy.ndarray
        ``n_data x n_parameters`` Jacobian.
    """
    theta = np.asarray(theta, dtype=float)
    base = np.asarray(function(theta), dtype=float)
    jacobian = np.empty((base.size, theta.size))
    for j in range(theta.size):
        h = step * max(1.0, abs(theta[j]))
        plus = theta.copy()
        minus = theta.copy()
        plus[j] += h
        minus[j] -= h
        jacobian[:, j] = (np.asarray(function(plus)) - np.asarray(function(minus))) / (2.0 * h)
    return jacobian


def numerical_rank(matrix: np.ndarray, rtol: float = 1e-8) -> int:
    """Rank of ``matrix`` from its singular values at relative tolerance ``rtol``."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.size == 0:
        return 0
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular.size == 0 or singular[0] == 0.0:
        return 0
    tolerance = max(rtol * singular[0], np.finfo(float).eps * max(matrix.shape) * singular[0])
    return int(np.sum(singular > tolerance))


def null_space(matrix: np.ndarray, rtol: float = 1e-8) -> np.ndarray:
    """Orthonormal basis of the numerical null space, one direction per column."""
    matrix = np.asarray(matrix, dtype=float)
    _, singular, right = np.linalg.svd(matrix, full_matrices=True)
    if singular.size == 0:
        return np.eye(matrix.shape[1])
    tolerance = max(rtol * singular[0], np.finfo(float).eps * max(matrix.shape) * singular[0])
    rank = int(np.sum(singular > tolerance))
    return right[rank:].T


def relative_residual(matrix: np.ndarray, direction: np.ndarray) -> float:
    """``||matrix @ direction|| / (||matrix||_2 ||direction||)``."""
    matrix = np.asarray(matrix, dtype=float)
    direction = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if norm == 0.0:
        return 0.0
    spectral = np.linalg.norm(matrix, 2)
    if spectral == 0.0:
        return 0.0
    return float(np.linalg.norm(matrix @ direction) / (spectral * norm))


def augmented_rank(
    jacobian: np.ndarray,
    constraints: np.ndarray,
    rtol: float = 1e-8,
) -> int:
    """Rank of the Jacobian stacked with gauge constraints."""
    stacked = np.vstack([np.asarray(jacobian, dtype=float), np.asarray(constraints, dtype=float)])
    return numerical_rank(stacked, rtol=rtol)


# ---------------------------------------------------------------------------
# Parameter layout
# ---------------------------------------------------------------------------


class Layout:
    """Named, flattened parameter blocks.

    ``Layout.of(h0=(3, 6), u=(5, 3))`` lays the blocks out in keyword order;
    ``slices`` maps a name to its slice of the flat vector and ``shapes`` to
    its array shape.  ``direction`` builds a flat vector that is zero outside
    one block.
    """

    def __init__(self, blocks: Iterable[tuple[str, tuple[int, ...]]]) -> None:
        self.blocks: tuple[tuple[str, tuple[int, ...]], ...] = tuple(blocks)
        self.shapes: dict[str, tuple[int, ...]] = dict(self.blocks)
        self.slices: dict[str, slice] = {}
        offset = 0
        for name, shape in self.blocks:
            size = int(np.prod(shape))
            self.slices[name] = slice(offset, offset + size)
            offset += size
        self.size = offset

    @classmethod
    def of(cls, **shapes: tuple[int, ...]) -> Layout:
        """Build a layout from ``name=shape`` keyword arguments."""
        return cls(shapes.items())

    def pack(self, values: dict[str, np.ndarray]) -> np.ndarray:
        """Flatten the named blocks, in layout order."""
        missing = set(self.shapes) - set(values)
        if missing:
            raise ValueError(f"missing parameter blocks: {sorted(missing)}")
        return np.concatenate(
            [np.asarray(values[name], dtype=float).reshape(-1) for name in self.shapes]
        )

    def unpack(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        """Split a flat vector into named blocks."""
        theta = np.asarray(theta, dtype=float)
        return {
            name: theta[self.slices[name]].reshape(self.shapes[name]) for name in self.shapes
        }

    def direction(self, name: str, values: np.ndarray) -> np.ndarray:
        """Flat vector with ``values`` in block ``name`` and zeros elsewhere."""
        direction = np.zeros(self.size)
        direction[self.slices[name]] = np.asarray(values, dtype=float).reshape(-1)
        return direction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _softmax(eta: np.ndarray) -> np.ndarray:
    shifted = eta - eta.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def _flat_map(layout: Layout, compute: Callable[[dict[str, np.ndarray]], np.ndarray]) -> Callable:
    def function(theta: np.ndarray) -> np.ndarray:
        return np.asarray(compute(layout.unpack(theta)), dtype=float).reshape(-1)

    return function


def _coordinate_constraints(
    layout: Layout,
    entries: Iterable[tuple[str, tuple[int, ...]]],
) -> np.ndarray:
    """Homogeneous constraint rows pinning individual coordinates to zero."""
    rows = []
    for name, index in entries:
        row = np.zeros(layout.size)
        offset = layout.slices[name].start
        row[offset + int(np.ravel_multi_index(index, layout.shapes[name]))] = 1.0
        rows.append(row)
    return np.asarray(rows)


def _shift_row(
    layout: Layout,
    n_cell_types: int,
    n_groups: int,
    programme: int,
    vector: np.ndarray,
) -> np.ndarray:
    """Constraint row for a shift of ``programme`` by a design vector.

    ``vector`` has length ``d = 1 + n_groups + n_cell_types`` and is ordered
    ``(mu0, gamma[:, t], delta[:, g])``; the row places it in the
    parameter block of ``programme``.
    """
    row = np.zeros(layout.size)
    row[layout.slices["mu0"].start + programme] = vector[0]
    gamma = layout.slices["gamma"].start
    for t in range(n_cell_types):
        row[gamma + programme * n_cell_types + t] = vector[1 + t]
    delta = layout.slices["delta"].start
    for g in range(n_groups):
        row[delta + programme * n_groups + g] = vector[1 + n_cell_types + g]
    return row


def _rotation_direction(
    layout: Layout,
    values: dict[str, np.ndarray],
    step: np.ndarray,
) -> np.ndarray:
    """Direction of the GL gauge with Lie algebra element ``step``.

    ``H -> (I + t S) H`` and ``W -> W (I + t S)^{-1}`` to first order, i.e.
    ``dH = S H`` and ``dW = -W S``.
    """
    h0 = values["h0"]
    d_h = values["d_h"]
    u = values["u"]
    v = values["v"]
    h = np.vstack([h0, d_h])
    w = np.hstack([u, v])
    dh = step @ h
    dw = -w @ step
    k = h0.shape[0]
    return (
        layout.direction("h0", dh[:k])
        + layout.direction("d_h", dh[k:])
        + layout.direction("u", dw[:, :k])
        + layout.direction("v", dw[:, k:])
    )


def _random_loading_point(
    k: int, l: int, n_genes: int, n_cells: int, seed: int
) -> tuple[dict[str, np.ndarray], Layout]:
    rng = np.random.default_rng(seed)
    values = {
        "h0": rng.normal(size=(k, n_genes)),
        "d_h": rng.normal(size=(l, n_genes)),
        "u": rng.dirichlet(np.ones(k), size=n_cells),
        "v": rng.dirichlet(np.ones(l), size=n_cells),
    }
    layout = Layout.of(h0=(k, n_genes), d_h=(l, n_genes), u=(n_cells, k), v=(n_cells, l))
    return values, layout


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def loading_rotation(
    k: int = 3,
    l: int = 2,
    n_genes: int = 5,
    n_cells: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """GL(k+l) gauge of ``U H0 + V dH`` and its reduction on the simplex.

    Returns a report with the parameter/data dimensions, the Jacobian rank,
    the null-space dimension, the largest relative residual of the predicted
    rotation directions, of a basis of row-stochastic directions, and of the
    diagonal scale directions, the number and residual of the rank-deficiency
    flat directions ``dH = z q^T`` (``dW = 0``), plus the rank after pinning
    ``H[:, :k+l]`` to the identity.
    """
    k, l = int(k), int(l)
    values, layout = _random_loading_point(k, l, n_genes, n_cells, seed)
    theta = layout.pack(values)
    m = k + l

    def compute(blocks: dict[str, np.ndarray]) -> np.ndarray:
        return blocks["u"] @ blocks["h0"] + blocks["v"] @ blocks["d_h"]

    jacobian = finite_difference_jacobian(_flat_map(layout, compute), theta)

    rotation_residual = 0.0
    for i in range(m):
        for j in range(m):
            step = np.zeros((m, m))
            step[i, j] = 1.0
            rotation_residual = max(
                rotation_residual,
                relative_residual(jacobian, _rotation_direction(layout, values, step)),
            )

    # Rank-deficiency flat directions: dH = z q^T with dW = 0, z in ker W
    # and q not in row(H) (q in ker H is a convenient complement).  W = [U V]
    # has rank m - 1, so there are dim(ker W) * (G - m) = G - m of them when
    # G > m.
    w_matrix = np.hstack([values["u"], values["v"]])
    h_matrix = np.vstack([values["h0"], values["d_h"]])
    z_basis = null_space(w_matrix)
    q_basis = null_space(h_matrix)
    flat_residual = 0.0
    for z in z_basis.T:
        for q in q_basis.T:
            dh = np.outer(z, q)
            flat_residual = max(
                flat_residual,
                relative_residual(
                    jacobian,
                    layout.direction("h0", dh[:k]) + layout.direction("d_h", dh[k:]),
                ),
            )

    # Row-stochastic tangent: S 1 = 0, a basis e_i (e_j - e_{m-1})^T.
    simplex_residual = 0.0
    simplex_dim = 0
    for i in range(m):
        for j in range(m - 1):
            step = np.zeros((m, m))
            step[i, j] = 1.0
            step[i, m - 1] = -1.0
            simplex_dim += 1
            simplex_residual = max(
                simplex_residual,
                relative_residual(jacobian, _rotation_direction(layout, values, step)),
            )

    scale_residual = 0.0
    for i in range(m):
        step = np.zeros((m, m))
        step[i, i] = 1.0
        scale_residual = max(
            scale_residual,
            relative_residual(jacobian, _rotation_direction(layout, values, step)),
        )

    pins = _coordinate_constraints(
        layout,
        [("h0", (a, b)) for a in range(k) for b in range(m)]
        + [("d_h", (a, b)) for a in range(l) for b in range(m)],
    )
    return {
        "n_parameters": int(theta.size),
        "n_data": int(jacobian.shape[0]),
        "jacobian_rank": numerical_rank(jacobian),
        "null_dim": int(null_space(jacobian).shape[1]),
        "rotation_residual": float(rotation_residual),
        "simplex_residual": float(simplex_residual),
        "simplex_gauge_dim": simplex_dim,
        "scale_residual": float(scale_residual),
        "constrained_rank": augmented_rank(jacobian, pins),
        "flat_dim": int(z_basis.shape[1] * q_basis.shape[1]),
        "flat_residual": float(flat_residual),
    }


def orthogonality_gauge(
    k: int = 3,
    l: int = 2,
    n_genes: int = 5,
    n_cells: int = 5,
    seed: int = 1,
) -> dict[str, Any]:
    """Effect of the section ``dH H0^T = 0`` on the rotation gauge.

    The exact stabiliser of the constraint is block diagonal, of dimension
    ``k^2 + l^2``; the remaining ``2kl`` cross directions are null directions
    of the mean map that violate the constraint.  To first order the
    constrained manifold is flat along ``k^2 + l^2 + kl`` directions because
    the linearised constraint couples the cross blocks.  Returns the null
    dimension, the exact gauge dimension, the constraint derivatives, the
    first-order null dimension and the rank after canonical pins.
    """
    k, l = int(k), int(l)
    rng = np.random.default_rng(seed)
    h0 = rng.normal(size=(k, n_genes))
    q, _ = np.linalg.qr(h0.T)
    projector = np.eye(n_genes) - q @ q.T
    d_h = rng.normal(size=(l, n_genes)) @ projector
    values = {
        "h0": h0,
        "d_h": d_h,
        "u": rng.dirichlet(np.ones(k), size=n_cells),
        "v": rng.dirichlet(np.ones(l), size=n_cells),
    }
    layout = Layout.of(h0=(k, n_genes), d_h=(l, n_genes), u=(n_cells, k), v=(n_cells, l))
    theta = layout.pack(values)
    m = k + l

    def compute(blocks: dict[str, np.ndarray]) -> np.ndarray:
        return blocks["u"] @ blocks["h0"] + blocks["v"] @ blocks["d_h"]

    def constraint(blocks: dict[str, np.ndarray]) -> np.ndarray:
        return (blocks["d_h"] @ blocks["h0"].T).reshape(-1)

    jacobian = finite_difference_jacobian(_flat_map(layout, compute), theta)
    constraint_jacobian = finite_difference_jacobian(_flat_map(layout, constraint), theta)

    block_derivative = 0.0
    cross_derivative = np.inf
    for i in range(m):
        for j in range(m):
            step = np.zeros((m, m))
            step[i, j] = 1.0
            derivative = float(
                np.linalg.norm(constraint_jacobian @ _rotation_direction(layout, values, step))
            )
            if (i < k) == (j < k):
                block_derivative = max(block_derivative, derivative)
            else:
                cross_derivative = min(cross_derivative, derivative)

    first_order = np.vstack([jacobian, constraint_jacobian])
    pins = _coordinate_constraints(
        layout,
        [("h0", (a, b)) for a in range(k) for b in range(m)]
        + [("d_h", (a, b)) for a in range(l) for b in range(m)],
    )
    return {
        "n_parameters": int(theta.size),
        "null_dim": int(null_space(jacobian).shape[1]),
        "exact_gauge_dim": k * k + l * l,
        "cross_directions": 2 * k * l,
        "block_constraint_derivative": float(block_derivative),
        "cross_constraint_derivative": float(cross_derivative),
        "first_order_null_dim": int(null_space(first_order).shape[1]),
        "canonical_pin_rank": augmented_rank(jacobian, pins),
    }


def scale_gauge(
    k: int = 3,
    l: int = 2,
    n_genes: int = 5,
    n_cells: int = 5,
    seed: int = 2,
) -> dict[str, Any]:
    """Diagonal scale subgroup ``H -> H D``, ``W -> W D^{-1}``.

    With full-rank simplex usage the only diagonal direction that keeps the
    rows on the simplex is the trivial one; when the novel usage is a
    structural zero the scale of ``dH`` is free.  The non-diagonal residual
    gauge of the double simplex is checked by :func:`doubly_stochastic_gauge`.
    """
    values, layout = _random_loading_point(k, l, n_genes, n_cells, seed)
    theta = layout.pack(values)

    def compute(blocks: dict[str, np.ndarray]) -> np.ndarray:
        return blocks["u"] @ blocks["h0"] + blocks["v"] @ blocks["d_h"]

    jacobian = finite_difference_jacobian(_flat_map(layout, compute), theta)
    m = k + l
    diagonal_residual = 0.0
    for i in range(m):
        step = np.zeros((m, m))
        step[i, i] = 1.0
        diagonal_residual = max(
            diagonal_residual,
            relative_residual(jacobian, _rotation_direction(layout, values, step)),
        )
    return {
        "max_diagonal_residual": float(diagonal_residual),
        # U and V are separate compositions: a diagonal direction preserves
        # both simplices only if U q_U = 0 and V q_V = 0.
        "simplex_kernel_dim": int(
            k - np.linalg.matrix_rank(values["u"]) + l - np.linalg.matrix_rank(values["v"])
        ),
        "simplex_kernel_dim_baseline": int(
            k
            - np.linalg.matrix_rank(values["u"])
            + l
            - np.linalg.matrix_rank(np.zeros_like(values["v"]))
        ),
    }


def doubly_stochastic_gauge(
    k: int = 3,
    n_genes: int = 6,
    n_cells: int = 5,
    seed: int = 7,
) -> dict[str, Any]:
    """Residual gauge of ``U H0`` when both factors are on their simplices.

    ``U`` rows and ``H0`` columns sum to one.  Every doubly stochastic ``R``
    (``R 1 = 1``, ``1^T R = 1^T``) acts by ``U -> U R^{-1}``,
    ``H0 -> R H0``, preserves both simplices and leaves ``U H0`` unchanged;
    the group has dimension ``(k - 1)^2``.  Returns that dimension, the
    dimension of the kernel of the row- and column-sum constraints on the
    rotation algebra, the largest Jacobian residual of a basis of the group,
    the largest row-sum and column-sum violations (zero for the basis), and
    the same quantities for the diagonal scale, which is a null direction of
    the mean but violates both simplices.
    """
    k = int(k)
    rng = np.random.default_rng(seed)
    values = {
        "h0": rng.dirichlet(np.ones(k), size=n_genes).T,
        "u": rng.dirichlet(np.ones(k), size=n_cells),
    }
    layout = Layout.of(h0=(k, n_genes), u=(n_cells, k))
    theta = layout.pack(values)

    def compute(blocks: dict[str, np.ndarray]) -> np.ndarray:
        return blocks["u"] @ blocks["h0"]

    jacobian = finite_difference_jacobian(_flat_map(layout, compute), theta)

    # Row- and column-sum constraints on vec(S): S 1 = 0 and 1^T S = 0.
    constraints = np.vstack(
        [np.kron(np.eye(k), np.ones((1, k))), np.kron(np.ones((1, k)), np.eye(k))]
    )
    constraint_kernel_dim = k * k - numerical_rank(constraints)

    def rotation(step: np.ndarray) -> np.ndarray:
        return layout.direction("u", -values["u"] @ step) + layout.direction(
            "h0", step @ values["h0"]
        )

    residual = 0.0
    row_violation = 0.0
    column_violation = 0.0
    basis = [np.eye(k)[i] - np.eye(k)[k - 1] for i in range(k - 1)]
    for left in basis:
        for right in basis:
            step = np.outer(left, right)
            residual = max(residual, relative_residual(jacobian, rotation(step)))
            row_violation = max(
                row_violation, float(np.abs((-values["u"] @ step).sum(axis=1)).max())
            )
            column_violation = max(
                column_violation,
                float(np.abs((step @ values["h0"]).sum(axis=0)).max()),
            )

    diagonal = np.zeros((k, k))
    diagonal[0, 0] = 1.0
    return {
        "n_parameters": int(theta.size),
        "jacobian_rank": numerical_rank(jacobian),
        "null_dim": int(null_space(jacobian).shape[1]),
        "doubly_stochastic_dim": (k - 1) ** 2,
        "constraint_kernel_dim": int(constraint_kernel_dim),
        "max_residual": float(residual),
        "max_row_sum_violation": float(row_violation),
        "max_column_sum_violation": float(column_violation),
        "diagonal_residual": relative_residual(jacobian, rotation(diagonal)),
        "diagonal_row_sum_violation": float(
            np.abs((-values["u"] @ diagonal).sum(axis=1)).max()
        ),
        "diagonal_column_sum_violation": float(
            np.abs((diagonal @ values["h0"]).sum(axis=0)).max()
        ),
    }


def structural_shift(
    k: int = 3,
    n_cell_types: int = 2,
    donors: tuple[int, ...] = (0, 0, 1, 1, 1),
    cell_types: tuple[int, ...] = (0, 1, 0, 1, 0),
) -> dict[str, Any]:
    """Softmax shift gauge of ``m0 = softmax(mu0 + gamma[:, t] + delta[g])``.

    The design has ``d = 1 + G + T`` columns and rank ``r = G + T - c`` for
    ``c`` connected components, so the Jacobian null space is
    ``r + k (1 + c)``: ``r`` cell-wise softmax reparameterisations plus
    ``1 + c`` design shifts per programme.  The corrected pin set pins one
    programme completely and projects every other programme off the design
    null space; the naive anchor set is reported alongside it because it
    leaves softmax directions alive.  The disconnected instance uses one
    cell type per donor.
    """
    k = int(k)
    donors = tuple(int(value) for value in donors)
    cell_types = tuple(int(value) for value in cell_types)
    if any(t < 0 or t >= n_cell_types for t in cell_types):
        raise ValueError(f"cell types must lie in 0..{n_cell_types}")
    n_cells = len(donors)
    group_index = {g: i for i, g in enumerate(sorted(set(donors)))}
    n_groups = len(group_index)
    groups = np.asarray([group_index[g] for g in donors])
    types = np.asarray(cell_types)
    d = 1 + n_groups + n_cell_types
    design = np.zeros((n_cells, d))
    design[:, 0] = 1.0
    design[np.arange(n_cells), 1 + groups] = 1.0
    design[np.arange(n_cells), 1 + n_groups + types] = 1.0

    layout = Layout.of(mu0=(k,), gamma=(k, n_cell_types), delta=(k, n_groups))
    rng = np.random.default_rng(3)
    values = {
        "mu0": rng.normal(size=k),
        "gamma": rng.normal(size=(k, n_cell_types)),
        "delta": rng.normal(size=(k, n_groups)),
    }
    theta = layout.pack(values)

    def compute(blocks: dict[str, np.ndarray]) -> np.ndarray:
        eta = (
            blocks["mu0"][None, :]
            + blocks["gamma"][:, types].T
            + blocks["delta"][:, groups].T
        )
        return _softmax(eta)

    jacobian = finite_difference_jacobian(_flat_map(layout, compute), theta)
    rank = numerical_rank(jacobian)
    null_dim = int(null_space(jacobian).shape[1])

    # Design shifts: one direction per (null vector of A, programme).
    _, singular, right = np.linalg.svd(design, full_matrices=True)
    design_rank = int(np.sum(singular > singular[0] * 1e-10))
    null_vectors = right[design_rank:]
    shift_residual = 0.0
    for vector in null_vectors:
        for j in range(k):
            one_hot = np.eye(k)[j]
            shift_residual = max(
                shift_residual,
                relative_residual(
                    jacobian,
                    layout.direction("mu0", one_hot * vector[0])
                    + layout.direction(
                        "gamma", np.outer(one_hot, vector[1 : 1 + n_cell_types])
                    )
                    + layout.direction(
                        "delta", np.outer(one_hot, vector[1 + n_cell_types :])
                    ),
                ),
            )
    # Softmax reparameterisations: A dTheta = a 1^T for a in col(A).
    u_basis, _, _ = np.linalg.svd(design, full_matrices=True)
    for a in u_basis[:, :design_rank].T:
        delta_theta = np.outer(np.linalg.pinv(design) @ a, np.ones(k))
        shift_residual = max(
            shift_residual,
            relative_residual(
                jacobian,
                layout.direction("mu0", delta_theta[0])
                + layout.direction("gamma", delta_theta[1 : 1 + n_cell_types].T)
                + layout.direction("delta", delta_theta[1 + n_cell_types :].T),
            ),
        )
    nonnull = relative_residual(jacobian, layout.direction("mu0", np.array([1.0, 0.0, 0.0])))

    # Naive coordinate pins: mu0 = 0 and one gamma and one delta anchor per
    # programme.  They leave the softmax kernel alive and are reported to
    # show that a pin set must be checked against the rank, not assumed.
    naive = _coordinate_constraints(
        layout,
        [("mu0", (j,)) for j in range(k)]
        + [("gamma", (j, 0)) for j in range(k)]
        + [("delta", (j, 0)) for j in range(k)],
    )
    # Correct gauge: pin programme 0 completely (d rows) and require every
    # other programme's parameter column to be orthogonal to the design null
    # space ((1 + c) rows each).  Total d + (1 + c)(k - 1) = null_dim rows;
    # this kills both the softmax kernel and the design shifts.
    pins = []
    for coordinate in range(d):
        vector = np.zeros(d)
        vector[coordinate] = 1.0
        pins.append(_shift_row(layout, n_cell_types, n_groups, 0, vector))
    for programme in range(1, k):
        for vector in null_vectors:
            pins.append(_shift_row(layout, n_cell_types, n_groups, programme, vector))
    pins = np.asarray(pins)
    return {
        "n_parameters": int(theta.size),
        "jacobian_rank": rank,
        "null_dim": null_dim,
        "max_shift_residual": float(shift_residual),
        "nonnull_residual": float(nonnull),
        "naive_constrained_rank": augmented_rank(jacobian, naive),
        "constrained_rank": augmented_rank(jacobian, pins),
    }


def structural_shift_disconnected(
    k: int = 3,
    n_cell_types: int = 2,
) -> dict[str, Any]:
    """The same shift gauge when each donor has a single cell type."""
    return structural_shift(
        k=k,
        n_cell_types=n_cell_types,
        donors=(0, 0, 1, 1, 1),
        cell_types=(0, 0, 1, 1, 1),
    )


def usage_structural(
    k: int = 3,
    l: int = 2,
    n_genes: int = 6,
    n_cells: int = 5,
    seed: int = 4,
) -> dict[str, Any]:
    """``U -> U A`` is a symmetry only when ``H0`` and ``Beta`` co-rotate.

    The map is ``(U H0, softmax(nu0 + U Beta))``.  With ``A = I + t S`` the
    coupled direction ``dU = U S``, ``dH0 = -S H0``, ``dBeta = -S Beta``
    leaves both blocks unchanged; dropping the ``Beta`` half moves the novel
    softmax.  Returns the largest coupled residual and the smallest truncated
    one.
    """
    k, l = int(k), int(l)
    rng = np.random.default_rng(seed)
    values = {
        "h0": rng.normal(size=(k, n_genes)),
        "u": rng.dirichlet(np.ones(k), size=n_cells),
        "beta": rng.normal(size=(k, l)),
    }
    nu0 = rng.normal(size=l)
    layout = Layout.of(h0=(k, n_genes), u=(n_cells, k), beta=(k, l))
    theta = layout.pack(values)

    def compute(blocks: dict[str, np.ndarray]) -> np.ndarray:
        mean = blocks["u"] @ blocks["h0"]
        novel = _softmax(nu0[None, :] + blocks["u"] @ blocks["beta"])
        return np.concatenate([mean.reshape(-1), novel.reshape(-1)])

    jacobian = finite_difference_jacobian(_flat_map(layout, compute), theta)
    coupled = 0.0
    truncated = np.inf
    for i in range(k):
        for j in range(k):
            step = np.zeros((k, k))
            step[i, j] = 1.0
            du = values["u"] @ step
            dh0 = -step @ values["h0"]
            dbeta = -step @ values["beta"]
            coupled = max(
                coupled,
                relative_residual(
                    jacobian,
                    layout.direction("u", du)
                    + layout.direction("h0", dh0)
                    + layout.direction("beta", dbeta),
                ),
            )
            truncated = min(
                truncated,
                relative_residual(
                    jacobian, layout.direction("u", du) + layout.direction("h0", dh0)
                ),
            )
    return {"coupled_max": float(coupled), "truncated_min": float(truncated)}


def _count_variance(
    m: np.ndarray,
    h: np.ndarray,
    size_factor: float,
    alpha: float,
    phi: float,
) -> np.ndarray:
    """Marginal variance of ``Y_g ~ NB(s (U h)_g, phi)``, ``U ~ Dir(alpha m)``."""
    covariance = (np.diag(m) - np.outer(m, m)) / (alpha + 1.0)
    mean = size_factor * (m @ h)
    dirichlet = np.einsum("jg,jk,kg->g", h, covariance, h)
    return mean + size_factor**2 / phi * mean**2 + size_factor**2 * (1.0 + 1.0 / phi) * dirichlet


def concentration_dispersion(
    alpha: float = 2.0,
    phi: float = 4.0,
    large_alpha: float = 1e8,
    k: int = 3,
    n_genes: int = 6,
    seed: int = 5,
) -> dict[str, Any]:
    """The mean cannot separate ``alpha`` from ``phi``; the variance barely can.

    ``alpha`` (Dirichlet concentration) and ``phi`` (negative-binomial
    dispersion) both only enter the marginal variance, so the mean Jacobian
    is zero.  Differentiating the variance with respect to ``(log alpha,
    log phi)`` gives two columns whose singular-value ratio tends to zero as
    the Dirichlet variance vanishes; pinning ``alpha`` restores full rank.
    """
    rng = np.random.default_rng(seed)
    m = rng.dirichlet(np.ones(k))
    h = rng.uniform(0.2, 1.2, size=(k, n_genes))
    size_factor = 1.3

    def mean_of(_parameters: np.ndarray) -> np.ndarray:
        return size_factor * (m @ h)

    mean_jacobian = finite_difference_jacobian(mean_of, np.log(np.array([alpha, phi])))
    mean_rank = numerical_rank(mean_jacobian)

    def variance_columns(a: float) -> np.ndarray:
        covariance = (np.diag(m) - np.outer(m, m)) / (a + 1.0)
        mean = size_factor * (m @ h)
        dirichlet = np.einsum("jg,jk,kg->g", h, covariance, h)
        d_alpha = -size_factor**2 * (1.0 + 1.0 / phi) * dirichlet
        d_phi = -size_factor**2 / phi * mean**2 - size_factor**2 / phi * dirichlet
        return np.column_stack([d_alpha, d_phi])

    columns = variance_columns(alpha)
    singular = np.linalg.svd(columns, compute_uv=False)
    variance_rank = numerical_rank(columns)
    columns_large = variance_columns(large_alpha)
    singular_large = np.linalg.svd(columns_large, compute_uv=False)
    return {
        "mean_rank": mean_rank,
        "variance_rank": variance_rank,
        "variance_ratio": float(singular[1] / singular[0]),
        "large_alpha_rank": numerical_rank(columns_large, rtol=1e-6),
        "large_alpha_ratio": float(singular_large[1] / singular_large[0]),
        "pinned_rank": numerical_rank(
            np.vstack([columns_large, np.array([1.0, 0.0])]), rtol=1e-6
        ),
    }


def donor_scale(
    k: int = 3,
    n_groups: int = 2,
    n_cells: int = 5,
    seed: int = 6,
) -> dict[str, Any]:
    """``tau_d`` does not enter the likelihood: only the prior sees it.

    The parameter ``log_tau_d`` gets an exactly zero Jacobian column, so it
    is a null direction; pinning it increases the rank by one.
    """
    k = int(k)
    rng = np.random.default_rng(seed)
    groups = np.array([0, 0, 1, 1, 1])
    values = {"delta": rng.normal(size=(k, n_groups)), "log_tau_d": np.array([0.3])}
    layout = Layout.of(delta=(k, n_groups), log_tau_d=(1,))
    theta = layout.pack(values)

    def compute(blocks: dict[str, np.ndarray]) -> np.ndarray:
        return _softmax(blocks["delta"][:, groups].T)

    jacobian = finite_difference_jacobian(_flat_map(layout, compute), theta)
    tau_direction = layout.direction("log_tau_d", np.ones(1))
    pin = tau_direction[None, :]
    return {
        "n_parameters": int(theta.size),
        "jacobian_rank": numerical_rank(jacobian),
        "null_dim": int(null_space(jacobian).shape[1]),
        "log_tau_residual": relative_residual(jacobian, tau_direction),
        "constrained_rank": augmented_rank(jacobian, pin),
    }
