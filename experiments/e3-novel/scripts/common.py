"""Shared helpers for the E3 novel-programme experiments.

The scripts are run from the repository root with ``uv run python``; this
module puts ``src`` on the path, builds and imports the Rust extension the
same way ``tests/conftest.py`` does, and provides the metrics and JSON
helpers used by every hypothesis script.

Data never enters git: the Kang raw files are read from ``LPPR_DATA_RAW``
and the annotation matrix from ``LPPR_ANNOTATIONS`` (``lppr_dag.paths``),
both overridable by the script arguments.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

EXPERIMENT = Path(__file__).resolve().parents[1]


def import_core():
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
    module = importlib.util.module_from_spec(spec)
    sys.modules["_core"] = module
    spec.loader.exec_module(module)
    sys.modules["lppr_py"] = module
    return module


def max_angle(estimated: np.ndarray, truth: np.ndarray) -> float:
    """Largest principal angle in degrees between two row spaces."""
    from lppr_dag.identifiability import principal_angles

    angles = principal_angles(estimated, truth)
    return float(angles.max()) if angles.size else float("nan")


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve of ``scores`` for the boolean ``labels``."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.size)
    ranks[order] = np.arange(1, scores.size + 1)
    # Average ranks of ties so the statistic is the Mann-Whitney one.
    sorted_scores = scores[order]
    start = 0
    for i in range(1, scores.size + 1):
        if i == scores.size or sorted_scores[i] != sorted_scores[start]:
            ranks[order[start:i]] = (start + 1 + i) / 2.0
            start = i
    return float(
        (ranks[labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives)
    )


def json_ready(value):
    """Convert numpy scalars, arrays and nested containers to JSON types."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def summarise(values: list[float]) -> dict:
    """Mean, standard deviation, min and max of a list of numbers."""
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "n": int(array.size),
    }


def write_results(results: dict, path: Path | None = None) -> Path:
    """Merge ``results`` into the experiment's results.json and return it."""
    path = path or EXPERIMENT / "results.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update(json_ready(results))
    path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")
    return path
