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
    library = root / "target" / "debug" / "liblppr_py.so"
    assert library.exists(), f"missing extension library at {library}"
    staging = tmp_path_factory.mktemp("lppr_py")
    shutil.copy(library, staging / "lppr_py.so")
    sys.path.insert(0, str(staging))
    yield
    sys.path.remove(str(staging))


def import_core():
    """Import the extension, building it first if necessary."""
    if "lppr_py" not in sys.modules:
        root = Path(__file__).resolve().parents[1]
        subprocess.run(["cargo", "build", "-p", "lppr-py"], cwd=root, check=True)
        library = root / "target" / "debug" / "liblppr_py.so"
        spec = importlib.util.spec_from_file_location("lppr_py", library)
        module = importlib.util.module_from_spec(spec)
        sys.modules["lppr_py"] = module
        spec.loader.exec_module(module)
    return sys.modules["lppr_py"]
