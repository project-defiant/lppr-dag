"""The posterior-sensitivity driver: designs, coordinate names and cells."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "run_prior_sensitivity.py"
    spec = importlib.util.spec_from_file_location("run_prior_sensitivity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_baseline_names_match_the_packed_layout():
    sweep = load_script()
    design = sweep.BASELINE_DESIGN
    n, g, k, t, b, a = (
        design["n"],
        design["g"],
        design["k"],
        design["t"],
        design["b"],
        design["a"],
    )
    packed = (
        n * (k - 1)
        + (k - 1) * (t - 1)
        + k * b
        + (k - 1)
        + (k - 1)
        + k * a
        + (k - 1) * g
        + 1
    )
    assert len(sweep.baseline_parameter_names(design)) == packed + k * g


def test_structural_names_match_the_documented_layout():
    sweep = load_script()
    design = sweep.STRUCTURAL_DESIGN
    markers = int(np.asarray(design["markers"], dtype=bool).sum())
    expected = (
        design["k"]
        + markers
        + design["n_donor"] * design["n_pert"] * design["k"]
        + 1
        + design["n_covariate"] * design["k"]
        + 1
    )
    assert len(sweep.structural_names(design)) == expected
    assert sweep.structural_names(design)[-1] == "log_alpha0"


def test_annotations_are_deterministic_and_non_degenerate():
    sweep = load_script()
    design = sweep.BASELINE_DESIGN
    first = sweep.baseline_annotations(design)
    again = sweep.baseline_annotations(design)
    np.testing.assert_array_equal(first, again)
    assert first.shape == (design["g"], design["a"])
    assert 0 < first.sum() < first.size


def test_cells_cover_every_hyperprior_value_and_mode():
    sweep = load_script()
    cells = sweep.cells_for(["alpha0", "tau_delta"], ("fixed", "matched"))
    values = {(cell["hyperprior"], cell["mode"], cell["value"]) for cell in cells}
    for hyperprior, key in (("alpha0", "alpha0"), ("tau_delta", "tau_d_scale")):
        for mode in ("fixed", "matched"):
            for value in sweep.GRID[hyperprior]:
                assert (hyperprior, mode, value) in values
    fixed = [cell for cell in cells if cell["mode"] == "fixed" and cell["hyperprior"] == "alpha0"]
    assert all(cell["truth_prior"] == {} for cell in fixed)
    matched = [cell for cell in cells if cell["mode"] == "matched" and cell["hyperprior"] == "alpha0"]
    assert all(cell["truth_prior"] == {"alpha0": cell["value"]} for cell in matched)


def test_required_hyperpriors_are_in_the_grid():
    sweep = load_script()
    for name in ("alpha0", "tau_a", "tau_delta", "eps0_slab"):
        assert name in sweep.GRID


def test_unknown_hyperprior_has_no_grid():
    sweep = load_script()
    with pytest.raises(KeyError):
        sweep.cells_for(["tau_delta_typo"], ("fixed",))
