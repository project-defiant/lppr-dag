"""Posterior-level prior sensitivity: grids, label matching and the table."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.sensitivity import (
    GRID,
    HYPERPRIOR_KEY,
    MEANING,
    POSTERIOR_KEY,
    REQUIRED,
    match_structural_labels,
    markdown_table,
    permute_structural,
    summarise_cell,
)

DEFAULTS = {"alpha0": 1.0, "tau_a": 1.0, "eps0_slab": 0.5, "tau_delta": 0.5}


def truth_params(k: int = 3, t: int = 2, n_group: int = 4, n_cov: int = 2) -> dict:
    rng = np.random.default_rng(0)
    return {
        "mu0": np.array([0.3, -0.2, 0.1])[:k],
        "gamma": rng.normal(size=(k, t)),
        "delta": rng.normal(size=(n_group, k)),
        "zeta": rng.normal(size=(n_cov, k)),
        "log_tau_d": np.log(0.4),
        "log_alpha0": np.log(20.0),
    }


def test_every_required_hyperprior_is_documented_and_the_default_is_in_its_grid():
    for name in REQUIRED:
        assert name in GRID, name
        assert name in MEANING, name
        assert name in HYPERPRIOR_KEY, name
        assert name in POSTERIOR_KEY, name
        values = GRID[name]
        assert len(values) >= 3
        assert list(values) == sorted(set(values))
        assert all(value > 0.0 for value in values)
        assert DEFAULTS[name] in values, name


def test_matching_recovers_the_permutation_that_generated_the_draw():
    truth = truth_params()
    permutation = (2, 0, 1)
    draw = permute_structural(truth, permutation)
    found = match_structural_labels(draw, truth)
    aligned = permute_structural(draw, found)
    np.testing.assert_allclose(aligned["delta"], truth["delta"])
    np.testing.assert_allclose(aligned["gamma"], truth["gamma"])
    np.testing.assert_allclose(aligned["zeta"], truth["zeta"])


def test_permute_structural_rejects_a_non_permutation():
    with pytest.raises(ValueError):
        permute_structural(truth_params(), (0, 0, 1))


def test_permute_structural_keeps_the_hyperparameters():
    truth = truth_params()
    out = permute_structural(truth, (1, 2, 0))
    assert out["log_tau_d"] == truth["log_tau_d"]
    assert out["log_alpha0"] == truth["log_alpha0"]


def _cell(ranks: np.ndarray, n_draws: int = 100, n_parameters: int = 3):
    return summarise_cell(
        hyperprior="alpha0",
        value=1.0,
        model="baseline",
        mode="fixed",
        ranks=ranks,
        names=[f"block{i}[0]" for i in range(n_parameters)],
        n_draws=n_draws,
        coverage={"0.95": np.array([0.9, 0.95, 1.0])},
        posterior={"u_max_median": np.array([0.1, 0.2, 0.6])},
    )


def test_summarise_cell_does_not_reject_uniform_ranks():
    rng = np.random.default_rng(0)
    ranks = rng.integers(0, 101, size=(200, 3))
    row = _cell(ranks)
    assert row.rejected == 0
    assert row.n_parameters == 3
    assert row.median_p_value > 0.01
    assert set(row.block_median_p) == {"block0", "block1", "block2"}
    assert all(value > 0.01 for value in row.block_median_p.values())
    assert row.coverage["0.95"] == pytest.approx(0.95)
    assert row.posterior["u_max_median"] == pytest.approx(0.2)


def test_summarise_cell_rejects_degenerate_ranks_by_block():
    row = _cell(np.zeros((200, 3)))
    assert row.rejected == 3
    assert row.block_rejected == {"block0": 1, "block1": 1, "block2": 1}
    assert row.median_p_value < 0.01
    assert all(value < 0.01 for value in row.block_median_p.values())


def test_summarise_cell_requires_one_name_per_coordinate():
    with pytest.raises(ValueError):
        summarise_cell(
            hyperprior="alpha0",
            value=1.0,
            model="baseline",
            mode="fixed",
            ranks=np.zeros((10, 2)),
            names=["only[0]"],
            n_draws=10,
            coverage={},
            posterior={},
        )


def test_markdown_table_has_one_row_per_cell():
    rng = np.random.default_rng(1)
    rows = [
        _cell(rng.integers(0, 101, size=(200, 3))),
        _cell(np.zeros((200, 3))),
    ]
    table = markdown_table(rows)
    lines = table.strip().splitlines()
    assert len(lines) == 2 + len(rows)
    assert "alpha0" in table
    assert POSTERIOR_KEY["alpha0"] in table
    assert "| 1 |" in table
