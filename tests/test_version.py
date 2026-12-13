"""The version reported at runtime must match the packaged metadata."""

from __future__ import annotations

import tomllib
from pathlib import Path

import lppr_dag


def _pyproject_version() -> str:
    """Version declared for the ``lppr-dag`` distribution."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]


def test_version_matches_pyproject() -> None:
    assert lppr_dag.__version__ == _pyproject_version()
