"""Tests of the k-selection summary recorded by the E2 experiment."""

from __future__ import annotations

import pytest

from lppr_dag.selection import k_selection_summary


def grid() -> list[dict]:
    return [
        {"k": 4, "mean_elpd_loo": -6664.8, "stability_cosine": 0.998},
        {"k": 6, "mean_elpd_loo": -6344.7, "stability_cosine": 0.950},
        {"k": 8, "mean_elpd_loo": -6656.9, "stability_cosine": 0.992},
        {"k": 10, "mean_elpd_loo": -6604.9, "stability_cosine": 0.988},
    ]


def test_stability_does_not_discriminate_when_every_k_is_stable():
    summary = k_selection_summary(grid())
    assert summary["best_loo_k"] == 6
    assert summary["loo_supported_range"] == [6, 6]
    assert summary["stability_range"] == [4, 10]
    assert summary["stability_discriminates"] is False


def test_stability_discriminates_when_a_k_falls_below_the_threshold():
    rows = grid()
    rows[2]["stability_cosine"] = 0.5
    summary = k_selection_summary(rows)
    assert summary["stable_k"] == [4, 6, 10]
    assert summary["stability_range"] == [4, 10]
    assert summary["stability_discriminates"] is True


def test_empty_grid_is_an_error():
    with pytest.raises(ValueError):
        k_selection_summary([])
