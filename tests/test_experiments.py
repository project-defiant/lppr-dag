"""Checks of the E3 experiment helpers that carry statistical claims.

The experiment scripts are plain modules under ``experiments/e3-novel``;
the checks here pin the ones whose result was wrong or one-sided before.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments/e3-novel/scripts"


def _import_script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(SCRIPTS))


def test_mask_feasibility_is_recorded_for_both_programme_counts() -> None:
    # The first record only had the L = 1 rows, which made the H3 refusal
    # (L = 2) look explained by the single-programme sign argument.
    h4 = _import_script("h4_robustness")
    records = h4.mask_feasibility()
    assert set(records) == {"L=1", "L=2"}
    for n_novel in ("L=1", "L=2"):
        assert set(records[n_novel]) == {"1.0", "0.8", "0.6", "0.4", "0.2"}
        assert all(
            entry["status"] in {"feasible", "infeasible"}
            for entry in records[n_novel].values()
        )


def test_gradient_check_is_finite_and_small() -> None:
    # The first version silently returned 0.0 from an infeasible state,
    # where every finite difference was NaN.
    h4 = _import_script("h4_robustness")
    record = h4.gradient_check()
    assert np.isfinite(record["logp"])
    assert np.isfinite(record["max_relative_error"])
    assert record["max_relative_error"] < 1e-5
    assert record["n_checks"] >= 10
