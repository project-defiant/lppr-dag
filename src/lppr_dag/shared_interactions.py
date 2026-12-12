"""Shared low-rank programme interactions: readout and Tahoe inputs.

The interaction adds

    Delta_p = Q L C_p Q^T

to the shared level-1 response of perturbation ``p``: ``L`` (``(k-1) x r``)
is shared across perturbations and ``C_p`` (``r x (k-1)``) is per
perturbation under a horseshoe prior. Both factors live in the sum-zero
Helmert basis ``Q``, so every ``Delta_p`` is double-centred.

The synergy question is "does the effect of programme j depend on
programme l's state?". In this parameterisation the answer is the entry
``Delta_p[j, l]`` of the interaction matrix: it is the extra change of
programme ``j`` caused by the perturbed state along programme ``l`` that the
shared response does not explain. The per-perturbation synergy score is the
Frobenius norm of the interaction matrix.

The readout helpers and the Helmert basis are ported from the LPPR
proof-of-concept repository (``src/lppr/inference.py`` and
``src/lppr/shared_interactions.py`` on its main). The sampler itself is the
LPPR ``Level1Model`` extension; :func:`build_tahoe_inputs` prepares the Tahoe
rows it consumes.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "build_tahoe_inputs",
    "interaction_matrices",
    "paired_elpd",
    "row_folds",
    "select_rank",
    "sum_zero_basis",
    "synergy_readout",
]


def sum_zero_basis(k: int) -> np.ndarray:
    """Orthonormal ``(k, k-1)`` Helmert basis of the sum-zero subspace.

    Parameters
    ----------
    k
        Dimension of the full space (number of programmes).

    Returns
    -------
    np.ndarray
        ``(k, k-1)`` orthonormal columns, each summing to zero.

    Raises
    ------
    ValueError
        If ``k`` is smaller than two.
    """
    if k < 2:
        raise ValueError(f"need at least two programmes, got {k}")
    q = np.zeros((k, k - 1))
    for j in range(k - 1):
        q[: j + 1, j] = 1.0
        q[j + 1, j] = -(j + 1)
        q[:, j] /= np.linalg.norm(q[:, j])
    return q


def interaction_matrices(shared_lambda, shared_scores, k: int) -> np.ndarray:
    """Interaction matrices ``Q L C_p Q^T`` from posterior draws.

    Parameters
    ----------
    shared_lambda
        ``(S, k-1, r)`` loading draws.
    shared_scores
        ``(S, n_pert, r*(k-1))`` score draws, one row per perturbation and
        factor.
    k
        Number of programmes.

    Returns
    -------
    np.ndarray
        ``(S, n_pert, k, k)`` interaction matrices.

    Raises
    ------
    ValueError
        If the draw shapes are inconsistent with ``k``.
    """
    lam = np.asarray(shared_lambda, dtype=float)
    scores = np.asarray(shared_scores, dtype=float)
    if lam.ndim != 3 or scores.ndim != 3:
        raise ValueError(
            f"expected (S, d, r) and (S, m, r*d) draws, got {lam.shape} and {scores.shape}"
        )
    s, d, r = lam.shape
    if d != k - 1:
        raise ValueError(f"lambda has {d} rows, expected k-1 = {k - 1}")
    if scores.shape[0] != s or scores.shape[2] != r * d:
        raise ValueError(
            f"scores must be (S, m, r*(k-1)) = ({s}, m, {r * d}), got {scores.shape}"
        )
    m = scores.shape[1]
    c = scores.reshape(s, m, r, d)
    q = sum_zero_basis(k)
    a = np.einsum("sir,smrj->smij", lam, c)  # (S, m, d, d)
    return np.einsum("pi,smij,oj->smpo", q, a, q)


def synergy_readout(draws: dict, k: int, level: float = 0.95, n_top: int = 10) -> dict:
    """Synergy summaries from posterior interaction draws.

    Per entry ``(p, j, l)`` the interaction is the extra change of programme
    ``j`` attributable to programme ``l``'s state in perturbation ``p``. The
    score is the Frobenius norm of perturbation ``p``'s interaction matrix:
    how much of its response is cross-talk rather than the shared structure.

    Parameters
    ----------
    draws
        Dict with ``shared_lambda`` and ``shared_scores``.
    k
        Number of programmes.
    level
        Credible level of the intervals.
    n_top
        Number of strongest entries in ``top_pairs``.

    Returns
    -------
    dict
        With ``interaction_mean``/``_lo``/``_hi`` ``(m, k, k)``,
        ``score_mean``/``_lo``/``_hi`` ``(m,)`` and ``top_pairs`` as tuples
        ``(perturbation, source programme l, outcome programme j, mean)``.
    """
    inter = interaction_matrices(draws["shared_lambda"], draws["shared_scores"], k)
    alpha = (1.0 - level) / 2.0
    norm = np.sqrt((inter**2).sum(axis=(2, 3)))  # (S, m)
    mean = inter.mean(axis=0)
    order = np.argsort(-np.abs(mean).ravel())[:n_top]
    pairs = []
    for flat in order:
        p, rest = divmod(int(flat), k * k)
        j, l = divmod(rest, k)
        pairs.append((p, l, j, float(mean[p, j, l])))
    return {
        "interaction_mean": mean,
        "interaction_lo": np.quantile(inter, alpha, axis=0),
        "interaction_hi": np.quantile(inter, 1.0 - alpha, axis=0),
        "score_mean": norm.mean(axis=0),
        "score_lo": np.quantile(norm, alpha, axis=0),
        "score_hi": np.quantile(norm, 1.0 - alpha, axis=0),
        "top_pairs": pairs,
    }


def paired_elpd(elpd_a, elpd_b) -> dict:
    """Paired elpd difference of two models with its fold-level standard error.

    Parameters
    ----------
    elpd_a, elpd_b
        Per-fold exact elpd of the two models.

    Returns
    -------
    dict
        With ``difference``, ``se`` and ``per_fold``.

    Raises
    ------
    ValueError
        If the two arrays do not have the same shape.
    """
    a = np.asarray(elpd_a, dtype=float)
    b = np.asarray(elpd_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"elpd arrays must match, got {a.shape} and {b.shape}")
    diff = a - b
    f = diff.shape[0]
    return {
        "difference": float(diff.sum()),
        "se": float(np.sqrt(f) * diff.std(ddof=1)) if f > 1 else float("nan"),
        "per_fold": diff.tolist(),
    }


def select_rank(fold_elpd: dict) -> int:
    """Rank with the largest total exact elpd; ties go to the smaller rank.

    Raises
    ------
    ValueError
        If no rank is given.
    """
    if not fold_elpd:
        raise ValueError("no ranks to select from")
    ranked = sorted(
        fold_elpd.items(),
        key=lambda item: (-float(np.sum(item[1])), int(item[0])),
    )
    return int(ranked[0][0])


def row_folds(inputs: dict, n_folds: int) -> np.ndarray:
    """Round-robin folds inside each perturbation.

    A held-out row's perturbation must stay in the training set (a whole new
    perturbation sits at the prior mean interaction and could never be
    credited to the shared-interaction model), so rows are ordered by
    perturbation and dealt to folds cyclically.

    Parameters
    ----------
    inputs
        Output of :func:`build_tahoe_inputs` (uses ``pert``).
    n_folds
        Number of folds.

    Returns
    -------
    np.ndarray
        ``(n,)`` integer fold assignment.

    Raises
    ------
    ValueError
        If fewer than two folds are requested.
    """
    groups = np.asarray(inputs["pert"])
    if n_folds < 2:
        raise ValueError(f"need at least two folds, got {n_folds}")
    order = np.lexsort((np.arange(groups.shape[0]), groups))
    folds = np.empty(groups.shape[0], dtype=int)
    folds[order] = np.arange(groups.shape[0]) % n_folds
    return folds


def build_tahoe_inputs(
    prepared: dict, n_conditions: int, seed: int = 0, reference_floor: float = 1e-3
) -> dict:
    """Rows of a deterministic condition subset for the shared-interaction model.

    Each treated (well, cell line) row becomes one observation: ``y`` is the
    observed programme composition, ``x`` the DMSO reference composition of
    the same cell line, ``t`` the activity, ``pert`` the (compound, dose)
    condition and ``target`` the compound of each condition (the model gives
    every perturbation one target mean). Conditions are taken evenly spaced
    from the label-sorted list, so the subset is deterministic and spread
    over compounds.

    ``x`` is floored at ``reference_floor`` and renormalised: the LPPR
    ``Level1Model`` initialises at the positivity wall of the smallest
    reference component and cannot start from a composition at the 1e-6
    Dirichlet floor (the same 1e-3 floor is used in its K562 protocol).

    Parameters
    ----------
    prepared
        Output of :func:`lppr_dag.tahoe.prepare_tahoe`.
    n_conditions
        Maximum number of conditions to keep.
    seed
        Kept for interface stability; the selection is deterministic.
    reference_floor
        Floor of the reference composition ``x`` before renormalisation.

    Returns
    -------
    dict
        With ``y``, ``x``, ``t``, ``pert``, ``target`` (one per perturbation),
        ``n_pert``, ``n_target``, ``k``, ``perturbation_labels``,
        ``condition_labels``, ``compound_labels`` and ``row_index`` (row of
        ``prepared`` each observation came from).

    Raises
    ------
    ValueError
        If there is no treated condition, or the reference floor is not
        positive.
    """
    del seed  # deterministic selection; no random component
    if reference_floor <= 0:
        raise ValueError("reference_floor must be positive")
    y = np.asarray(prepared["y"], dtype=float)
    x = np.asarray(prepared["x"], dtype=float)
    activity = np.asarray(prepared["activity"], dtype=float)
    compound = np.asarray(prepared["compound"])
    dose = np.asarray(prepared["dose"], dtype=float)
    is_control = np.asarray(prepared["is_control"], dtype=bool)
    condition = np.array([f"{c}@{d:g}" for c, d in zip(compound, dose)])

    treated = np.flatnonzero(~is_control)
    labels, counts = np.unique(condition[treated], return_counts=True)
    order = np.argsort(labels)
    labels, counts = labels[order], counts[order]
    n_take = min(int(n_conditions), labels.shape[0])
    if n_take == 0:
        raise ValueError("no treated conditions to build inputs from")
    if n_take == labels.shape[0]:
        chosen = labels
    else:
        idx = np.linspace(0, labels.shape[0] - 1, n_take).round().astype(int)
        chosen = labels[idx]

    rows = []
    comp = []
    for label in chosen:
        found = treated[condition[treated] == label]
        rows.append(found)
        comp.append(str(compound[found[0]]))
    row_index = np.concatenate(rows)
    pert = np.concatenate([np.full(r.shape[0], i, dtype=int) for i, r in enumerate(rows)])
    compound_labels, target = np.unique(np.asarray(comp), return_inverse=True)
    reference = np.maximum(x[row_index], reference_floor)
    reference = reference / reference.sum(axis=1, keepdims=True)
    return {
        "y": y[row_index],
        "x": reference,
        "t": activity[row_index],
        "pert": pert,
        "target": target.astype(int),
        "n_pert": int(len(chosen)),
        "n_target": int(compound_labels.shape[0]),
        "k": int(y.shape[1]),
        "perturbation_labels": [str(c) for c in chosen],
        "condition_labels": [str(c) for c in chosen],
        "compound_labels": [str(c) for c in compound_labels],
        "row_index": row_index,
        "rows_per_condition": [int(r.shape[0]) for r in rows],
    }
