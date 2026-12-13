"""Filesystem roots of the LPPR-DAG data, overridable by environment variables.

The raw data and the annotation matrix are large and git-ignored.  They often
live in a shared directory (or in a sibling worktree) rather than inside every
checkout, so each root is read from the environment instead of being
hardcoded:

- ``LPPR_DATA_RAW``: raw-data root (default ``<repo>/data/raw``); the Kang
  PBMC files are under ``kang/`` and the sci-Plex h5ad under ``sciplex/``.
- ``LPPR_ANNOTATIONS``: directory holding the processed annotation matrix
  ``annotations.npz`` (default ``<repo>/data/annotations/processed``).
- ``LPPR_SRC``: source tree of the LPPR proof-of-concept package that owns
  the shared-interaction sampler; no default, because it is a separate
  repository.

The same pattern is used by ``scripts/fetch_tahoe.sh`` and
``scripts/fetch_controls.sh`` for ``LPPR_DATA_RAW``.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "REPO_ROOT",
    "annotations_root",
    "lppr_src",
    "raw_root",
]

REPO_ROOT = Path(__file__).resolve().parents[2]


def raw_root(environ: dict | None = None) -> Path:
    """Raw-data root, from ``LPPR_DATA_RAW`` or ``<repo>/data/raw``.

    Args:
        environ: Environment mapping; defaults to ``os.environ``.

    Returns:
        The raw-data root path (not checked for existence).
    """
    environ = os.environ if environ is None else environ
    return Path(environ.get("LPPR_DATA_RAW", REPO_ROOT / "data" / "raw"))


def annotations_root(environ: dict | None = None) -> Path:
    """Annotation-matrix directory, from ``LPPR_ANNOTATIONS``.

    Args:
        environ: Environment mapping; defaults to ``os.environ``.

    Returns:
        The directory expected to hold ``annotations.npz`` (not checked for
        existence); defaults to ``<repo>/data/annotations/processed``.
    """
    environ = os.environ if environ is None else environ
    return Path(
        environ.get(
            "LPPR_ANNOTATIONS", REPO_ROOT / "data" / "annotations" / "processed"
        )
    )


def lppr_src(environ: dict | None = None) -> Path | None:
    """LPPR source tree, from ``LPPR_SRC`` (``None`` when unset).

    Args:
        environ: Environment mapping; defaults to ``os.environ``.

    Returns:
        The source tree that provides the ``lppr`` package, or ``None``.
    """
    environ = os.environ if environ is None else environ
    value = environ.get("LPPR_SRC")
    return Path(value) if value else None
