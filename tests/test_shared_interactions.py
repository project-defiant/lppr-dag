"""Tests for the shared-interaction readout and the Tahoe input builder."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.shared_interactions import (
    build_tahoe_inputs,
    bulk_ess,
    interaction_matrices,
    paired_elpd,
    row_folds,
    select_rank,
    split_rhat,
    sum_zero_basis,
    synergy_readout,
)


def test_sum_zero_basis_is_orthonormal() -> None:
    k = 5
    q = sum_zero_basis(k)
    assert q.shape == (k, k - 1)
    np.testing.assert_allclose(q.T @ q, np.eye(k - 1), atol=1e-12)
    np.testing.assert_allclose(q @ q.T, np.eye(k) - np.full((k, k), 1.0 / k), atol=1e-12)


def _draws(seed: int = 0, s: int = 40, m: int = 3, k: int = 4, r: int = 2):
    rng = np.random.default_rng(seed)
    return {
        "shared_lambda": rng.normal(size=(s, k - 1, r)),
        "shared_scores": rng.normal(size=(s, m, r * (k - 1))),
    }


def test_interaction_matrices_are_double_centred() -> None:
    draws = _draws()
    inter = interaction_matrices(draws["shared_lambda"], draws["shared_scores"], k=4)
    assert inter.shape == (40, 3, 4, 4)
    np.testing.assert_allclose(inter.sum(axis=2), 0.0, atol=1e-12)
    np.testing.assert_allclose(inter.sum(axis=3), 0.0, atol=1e-12)


def test_interaction_matrices_match_the_direct_product() -> None:
    draws = _draws(seed=1, r=1)
    q = sum_zero_basis(4)
    lam = draws["shared_lambda"][:, :, 0]  # (S, k-1)
    c = draws["shared_scores"][:, :, : 3].reshape(40, 3, 1, 3)[:, :, 0, :]  # (S, m, k-1)
    direct = np.einsum("pi,si,smj,oj->smpo", q, lam, c, q)
    out = interaction_matrices(draws["shared_lambda"], draws["shared_scores"], k=4)
    np.testing.assert_allclose(out, direct, atol=1e-12)


def test_interaction_matrices_reject_wrong_shapes() -> None:
    with pytest.raises(ValueError):
        interaction_matrices(np.zeros((2, 3, 1)), np.zeros((2, 3, 3)), k=5)


def test_synergy_readout_orders_the_strongest_pair() -> None:
    s, m, k, r = 60, 3, 4, 1
    draws = _draws(seed=2, s=s, m=m, k=k, r=r)
    # Amplify perturbation 1's score on one factor so its interaction dominates.
    draws["shared_scores"][:, 1, :] *= 6.0
    out = synergy_readout(draws, k=k, n_top=5)
    assert out["interaction_mean"].shape == (m, k, k)
    assert out["score_mean"].shape == (m,)
    assert int(np.argmax(out["score_mean"])) == 1
    assert out["top_pairs"][0][0] == 1
    assert np.all(out["interaction_lo"] <= out["interaction_mean"] + 1e-12)
    assert np.all(out["interaction_mean"] <= out["interaction_hi"] + 1e-12)


def test_synergy_readout_of_zero_scores_is_zero() -> None:
    draws = {"shared_lambda": np.zeros((5, 3, 1)), "shared_scores": np.zeros((5, 2, 3))}
    out = synergy_readout(draws, k=4)
    np.testing.assert_allclose(out["interaction_mean"], 0.0)
    np.testing.assert_allclose(out["score_mean"], 0.0)


def test_paired_elpd_matches_the_manual_difference() -> None:
    a = np.array([1.0, 2.0, 4.0, 8.0])
    b = np.array([0.5, 1.0, 3.0, 7.0])
    out = paired_elpd(a, b)
    diff = a - b
    assert out["difference"] == pytest.approx(diff.sum())
    assert out["se"] == pytest.approx(np.sqrt(4) * diff.std(ddof=1))
    assert out["per_fold"] == pytest.approx(diff.tolist())


def test_paired_elpd_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        paired_elpd(np.zeros(3), np.zeros(4))


def test_select_rank_takes_the_largest_total_and_breaks_ties_low() -> None:
    assert select_rank({1: np.array([1.0, 1.0]), 2: np.array([3.0, 0.0])}) == 2
    # Equal totals: the smaller rank wins.
    assert select_rank({2: np.array([2.0, 2.0]), 1: np.array([1.0, 3.0])}) == 1
    with pytest.raises(ValueError):
        select_rank({})


def _prepared(seed: int = 0, n_lines: int = 6, n_conditions: int = 5, k: int = 4) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_conditions):
        compound = f"drug{c % 3}"
        for line in range(n_lines):
            rows.append(
                {
                    "y": rng.dirichlet(np.ones(k)),
                    "x": rng.dirichlet(np.ones(k)),
                    "activity": rng.uniform(1.0, 3.0),
                    "compound": compound,
                    "dose": 0.05 * (c + 1),
                    "cell_line": f"CL{line}",
                    "well": f"w{c}",
                    "is_control": False,
                }
            )
    out = {name: np.array([r[name] for r in rows]) for name in ("y", "x", "activity", "compound", "dose", "cell_line", "well", "is_control")}
    out["y"] = np.stack(out["y"])
    out["x"] = np.stack(out["x"])
    out["activity"] = out["activity"].astype(float)
    out["dose"] = out["dose"].astype(float)
    out["is_control"] = out["is_control"].astype(bool)
    return out


def test_build_tahoe_inputs_selects_conditions_and_labels_targets() -> None:
    prepared = _prepared()
    inputs = build_tahoe_inputs(prepared, n_conditions=3, seed=0)
    assert inputs["k"] == 4
    assert inputs["n_pert"] == 3
    # Three conditions over the three compounds.
    assert inputs["n_target"] == 3
    assert inputs["y"].shape == (3 * 6, 4)
    assert set(np.unique(inputs["pert"])) == {0, 1, 2}
    # target is indexed by perturbation label.
    assert inputs["target"].shape == (3,)
    assert len(inputs["perturbation_labels"]) == 3


def test_build_tahoe_inputs_is_deterministic() -> None:
    prepared = _prepared()
    a = build_tahoe_inputs(prepared, n_conditions=4, seed=3)
    b = build_tahoe_inputs(prepared, n_conditions=4, seed=3)
    np.testing.assert_array_equal(a["pert"], b["pert"])
    assert a["condition_labels"] == b["condition_labels"]


def test_build_tahoe_inputs_caps_at_available_conditions() -> None:
    prepared = _prepared(n_conditions=2)
    inputs = build_tahoe_inputs(prepared, n_conditions=10, seed=0)
    assert inputs["n_pert"] == 2


def test_build_tahoe_inputs_floors_the_reference() -> None:
    prepared = _prepared()
    prepared["x"] = np.full_like(prepared["x"], 1e-6)
    prepared["x"][:, 0] = 1.0
    inputs = build_tahoe_inputs(prepared, n_conditions=2, reference_floor=1e-3)
    np.testing.assert_allclose(inputs["x"].sum(axis=1), 1.0)
    assert inputs["x"].min() >= 1e-3 / (1.0 + 3 * 1e-3) - 1e-12
    with pytest.raises(ValueError):
        build_tahoe_inputs(prepared, n_conditions=2, reference_floor=0.0)


def test_split_rhat_is_one_for_iid_chains() -> None:
    rng = np.random.default_rng(0)
    chains = rng.normal(size=(4, 1000))
    assert split_rhat(chains) == pytest.approx(1.0, abs=0.02)


def test_split_rhat_flags_disagreeing_chains() -> None:
    rng = np.random.default_rng(0)
    chains = rng.normal(size=(4, 1000))
    chains[:, :] += np.array([[-8.0], [-3.0], [3.0], [8.0]])
    assert split_rhat(chains) > 1.1


def test_split_rhat_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        split_rhat(np.zeros(10))
    with pytest.raises(ValueError):
        split_rhat(np.zeros((1, 10)))
    with pytest.raises(ValueError):
        split_rhat(np.zeros((4, 2)))


def test_split_rhat_of_constant_chains_is_one() -> None:
    assert split_rhat(np.ones((4, 100))) == pytest.approx(1.0)


def test_bulk_ess_of_iid_chains_approaches_the_draw_count() -> None:
    rng = np.random.default_rng(1)
    chains = rng.normal(size=(4, 1000))
    assert bulk_ess(chains) > 0.6 * 4000


def test_bulk_ess_penalises_autocorrelation() -> None:
    rng = np.random.default_rng(2)
    n_chains, n_draws, phi = 4, 2000, 0.9
    chains = np.empty((n_chains, n_draws))
    for c in range(n_chains):
        x = rng.normal(size=n_draws)
        for t in range(1, n_draws):
            x[t] = phi * x[t - 1] + x[t]
        chains[c] = x
    iid = rng.normal(size=(n_chains, n_draws))
    assert bulk_ess(chains) < 0.5 * bulk_ess(iid)
    # AR(1): the effective sample size is roughly n (1 - phi) / (1 + phi).
    assert bulk_ess(chains) == pytest.approx(
        n_chains * n_draws * (1 - phi) / (1 + phi), rel=0.6
    )


def test_row_folds_keep_every_condition_in_training() -> None:
    prepared = _prepared(n_conditions=4, n_lines=8)
    inputs = build_tahoe_inputs(prepared, n_conditions=4, seed=0)
    folds = row_folds(inputs, n_folds=3)
    assert folds.shape == (inputs["y"].shape[0],)
    for f in range(3):
        train = folds != f
        assert set(np.unique(inputs["pert"][train])) == set(np.unique(inputs["pert"]))


def test_row_folds_reject_one_fold() -> None:
    prepared = _prepared()
    inputs = build_tahoe_inputs(prepared, n_conditions=2, seed=0)
    with pytest.raises(ValueError):
        row_folds(inputs, n_folds=1)
