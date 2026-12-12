"""Load the compiled Rust extension for the E2 experiments.

The extension is a cargo artifact, not a Python package dependency, so it is
built on demand and loaded from ``target/debug`` exactly like
``tests/conftest.py`` does for pytest.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_core():
    """Build ``lppr-py`` if needed and return the extension module."""
    if "lppr_py" in sys.modules:
        return sys.modules["lppr_py"]
    subprocess.run(
        ["cargo", "build", "-p", "lppr-py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    library = next(
        p
        for p in (ROOT / "target" / "debug").glob("lib_core.*")
        if p.suffix in (".so", ".dylib", ".dll")
    )
    spec = importlib.util.spec_from_file_location("_core", library)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_core"] = module
    spec.loader.exec_module(module)
    sys.modules["lppr_py"] = module
    sys.modules["lppr_dag._core"] = module
    return module
