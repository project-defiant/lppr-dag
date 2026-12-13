"""Tests for the environment-overridable data roots."""

from __future__ import annotations

from pathlib import Path

from lppr_dag.paths import REPO_ROOT, annotations_root, lppr_src, raw_root


def test_raw_root_defaults_to_the_worktree_data(monkeypatch) -> None:
    monkeypatch.delenv("LPPR_DATA_RAW", raising=False)
    assert raw_root() == REPO_ROOT / "data" / "raw"


def test_raw_root_follows_the_environment(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LPPR_DATA_RAW", str(tmp_path))
    assert raw_root() == tmp_path


def test_annotations_root_defaults_and_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LPPR_ANNOTATIONS", raising=False)
    assert annotations_root() == REPO_ROOT / "data" / "annotations" / "processed"
    monkeypatch.setenv("LPPR_ANNOTATIONS", str(tmp_path))
    assert annotations_root() == tmp_path


def test_lppr_src_has_no_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LPPR_SRC", raising=False)
    assert lppr_src() is None
    monkeypatch.setenv("LPPR_SRC", str(tmp_path))
    assert lppr_src() == tmp_path
