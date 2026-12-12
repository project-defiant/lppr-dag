"""The baseline-programme interface produced by stage 1.

Stage 1 (the baseline-programmes worktree) hands stage 2 a matrix of
programme loadings plus metadata.  The on-disk contract is deliberately
minimal and documented in ``docs/novel-programmes.md``:

``H0.npy``
    ``K x G`` float array of baseline programme loadings, one row per
    programme, one column per gene in the frozen gene order.
``H0.metadata.json``
    JSON object with at least ``{"genes": [G symbols], "programmes":
    [K names]}``.  Any other keys (build, method, seed, ...) are carried
    through untouched.

The gene order is authoritative: stage 2 aligns every other input to
``h0.genes`` and refuses to guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

H0_FILE = "H0.npy"
METADATA_FILE = "H0.metadata.json"


@dataclass(frozen=True)
class BaselineProgrammes:
    """Baseline programme loadings and their provenance."""

    loadings: np.ndarray
    genes: tuple[str, ...]
    programmes: tuple[str, ...]
    metadata: Mapping[str, Any]

    @property
    def n_programmes(self) -> int:
        return self.loadings.shape[0]

    @property
    def n_genes(self) -> int:
        return self.loadings.shape[1]


def load_h0(directory: str | Path) -> BaselineProgrammes:
    """Load ``H0.npy`` and ``H0.metadata.json`` from ``directory``.

    Parameters
    ----------
    directory
        Folder holding the two files.

    Returns
    -------
    BaselineProgrammes

    Raises
    ------
    FileNotFoundError
        If either file is missing.
    ValueError
        If the loadings are not a finite two-dimensional array, or the
        metadata does not describe exactly its rows and columns.
    """
    root = Path(directory)
    loadings = np.load(root / H0_FILE)
    metadata = json.loads((root / METADATA_FILE).read_text())

    if loadings.ndim != 2:
        raise ValueError(f"{H0_FILE} must be two-dimensional, got shape {loadings.shape}")
    if not np.all(np.isfinite(loadings)):
        raise ValueError(f"{H0_FILE} must be finite")
    if loadings.size == 0:
        raise ValueError(f"{H0_FILE} must not be empty")

    genes = _string_tuple(metadata, "genes")
    programmes = _string_tuple(metadata, "programmes")
    if len(genes) != loadings.shape[1]:
        raise ValueError(
            f"metadata lists {len(genes)} genes but {H0_FILE} has {loadings.shape[1]} columns"
        )
    if len(programmes) != loadings.shape[0]:
        raise ValueError(
            f"metadata lists {len(programmes)} programmes but {H0_FILE} has "
            f"{loadings.shape[0]} rows"
        )
    if len(set(genes)) != len(genes):
        raise ValueError("metadata genes must be unique")
    if len(set(programmes)) != len(programmes):
        raise ValueError("metadata programmes must be unique")

    return BaselineProgrammes(
        loadings=loadings,
        genes=genes,
        programmes=programmes,
        metadata=metadata,
    )


def _string_tuple(metadata: Mapping[str, Any], key: str) -> tuple[str, ...]:
    if key not in metadata:
        raise ValueError(f"metadata is missing the {key!r} key")
    values = metadata[key]
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"metadata {key!r} must be a list of strings")
    return tuple(values)
