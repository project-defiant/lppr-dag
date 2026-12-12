"""The baseline-programme interface: H0.npy plus metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lppr_dag.h0 import BaselineProgrammes, load_h0


def _write(tmp_path: Path, loadings: np.ndarray, metadata: dict) -> Path:
    np.save(tmp_path / "H0.npy", loadings)
    (tmp_path / "H0.metadata.json").write_text(json.dumps(metadata))
    return tmp_path


def test_round_trip(tmp_path: Path) -> None:
    loadings = np.array([[1.0, 0.0, 0.5], [0.0, 2.0, 0.5]])
    root = _write(
        tmp_path,
        loadings,
        {"genes": ["g1", "g2", "g3"], "programmes": ["p1", "p2"], "build": "GRCh38"},
    )

    h0 = load_h0(root)

    assert isinstance(h0, BaselineProgrammes)
    np.testing.assert_array_equal(h0.loadings, loadings)
    assert h0.genes == ("g1", "g2", "g3")
    assert h0.programmes == ("p1", "p2")
    assert h0.metadata["build"] == "GRCh38"


def test_shape_must_match_metadata(tmp_path: Path) -> None:
    root = _write(tmp_path, np.zeros((2, 3)), {"genes": ["g1", "g2"], "programmes": ["p1", "p2"]})
    with pytest.raises(ValueError, match="genes"):
        load_h0(root)


def test_missing_metadata_key(tmp_path: Path) -> None:
    root = _write(tmp_path, np.zeros((1, 2)), {"genes": ["g1", "g2"]})
    with pytest.raises(ValueError, match="programmes"):
        load_h0(root)


def test_duplicate_genes_are_rejected(tmp_path: Path) -> None:
    root = _write(
        tmp_path,
        np.zeros((1, 2)),
        {"genes": ["g1", "g1"], "programmes": ["p1"]},
    )
    with pytest.raises(ValueError, match="unique"):
        load_h0(root)


def test_non_finite_loadings_are_rejected(tmp_path: Path) -> None:
    loadings = np.array([[1.0, np.nan]])
    root = _write(tmp_path, loadings, {"genes": ["g1", "g2"], "programmes": ["p1"]})
    with pytest.raises(ValueError, match="finite"):
        load_h0(root)


def test_one_dimensional_loadings_are_rejected(tmp_path: Path) -> None:
    root = _write(tmp_path, np.zeros(3), {"genes": ["g1", "g2", "g3"], "programmes": ["p1"]})
    with pytest.raises(ValueError, match="two-dimensional"):
        load_h0(root)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_h0(tmp_path)
