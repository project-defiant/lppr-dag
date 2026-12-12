"""Shared fixtures: build and import the Rust extension once per session."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def rust_core(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Build ``lppr-py`` and make it importable as ``lppr_py``.

    The extension is a cargo artifact, not a Python package dependency, so
    the tests build it on demand.  A cached build makes this a no-op.
    """
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["cargo", "build", "-p", "lppr-py"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    library = next(p for p in (root / "target" / "debug").glob("lib_core.*") if p.suffix in (".so", ".dylib", ".dll"))
    assert library.exists(), f"missing extension library at {library}"
    staging = tmp_path_factory.mktemp("lppr_py")
    shutil.copy(library, staging / "_core.so")
    sys.path.insert(0, str(staging))
    sys.modules["lppr_py"] = importlib.import_module("_core")
    sys.modules["lppr_dag._core"] = sys.modules["lppr_py"]
    yield
    sys.path.remove(str(staging))


def import_core():
    """Import the extension, building it first if necessary."""
    if "lppr_py" not in sys.modules:
        root = Path(__file__).resolve().parents[1]
        subprocess.run(["cargo", "build", "-p", "lppr-py"], cwd=root, check=True)
        library = next(p for p in (root / "target" / "debug").glob("lib_core.*") if p.suffix in (".so", ".dylib", ".dll"))
        spec = importlib.util.spec_from_file_location("_core", library)
        module = importlib.util.module_from_spec(spec)
        sys.modules["_core"] = module
        spec.loader.exec_module(module)
        sys.modules["lppr_py"] = module
        sys.modules["lppr_dag._core"] = module
    return sys.modules["lppr_py"]

import jax

jax.config.update("jax_enable_x64", True)
