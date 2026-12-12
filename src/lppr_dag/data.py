"""Loading prepared control cells and selecting a dense model panel.

The extraction lives in ``scripts/prepare_controls.py``; this module only
reads the git-ignored ``data/processed/*_controls.npz`` files and turns a
subset into the dense :class:`~lppr_dag.reference.ControlData` the model
consumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse

from lppr_dag.reference import ControlData


@dataclass
class Controls:
    """Sparse control-cell counts on the frozen gene order plus covariates."""

    counts: scipy.sparse.csr_matrix  # cells x frozen genes
    size_factors: np.ndarray
    donor: np.ndarray
    cell_type: np.ndarray
    batch: np.ndarray
    cell_type_levels: np.ndarray
    donor_levels: np.ndarray

    @property
    def n_cells(self) -> int:
        return self.counts.shape[0]

    @property
    def n_genes(self) -> int:
        return self.counts.shape[1]


def load_controls(path: Path | str) -> Controls:
    """Read a ``*_controls.npz`` file written by ``prepare_controls.py``."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        shape = tuple(int(v) for v in z["counts_shape"])
        counts = scipy.sparse.csr_matrix(
            (z["counts_data"], z["counts_indices"], z["counts_indptr"]), shape=shape
        )
        return Controls(
            counts=counts,
            size_factors=z["size_factors"].astype(np.float64),
            donor=z["donor"].astype(np.int64),
            cell_type=z["cell_type"].astype(np.int64),
            batch=z["batch"].astype(np.float64),
            cell_type_levels=z["cell_type_levels"],
            donor_levels=z["donor_levels"],
        )


def select_panel(
    controls: Controls,
    n_genes: int,
    max_cells_per_group: int,
    k: int,
    seed: int = 0,
) -> ControlData:
    """Select the most variable genes and a stratified cell subset.

    Genes are ranked by the variance of ``log1p(CP10K)``; cells are sampled
    without replacement up to ``max_cells_per_group`` per
    ``(donor, cell type)`` group so every donor and cell type contributes to
    the posterior predictive checks.
    """
    rng = np.random.default_rng(seed)
    counts = controls.counts
    library = np.asarray(counts.sum(axis=1)).ravel()
    normalised = counts.multiply(1e4 / np.maximum(library, 1.0)[:, None])
    log_normalised = np.log1p(np.asarray(normalised.todense()))
    variance = log_normalised.var(axis=0)
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    eligible = detected >= 2
    if eligible.sum() < n_genes:
        raise ValueError(
            f"only {int(eligible.sum())} genes are detected in >= 2 cells, "
            f"cannot select {n_genes}"
        )
    score = np.where(eligible, variance, -np.inf)
    genes = np.argsort(-score, kind="stable")[:n_genes]

    groups: dict[tuple[int, int], list[int]] = {}
    for cell, (donor, cell_type) in enumerate(zip(controls.donor, controls.cell_type)):
        groups.setdefault((int(donor), int(cell_type)), []).append(cell)
    chosen: list[int] = []
    for group in sorted(groups):
        members = groups[group]
        take = min(max_cells_per_group, len(members))
        chosen.extend(rng.choice(members, size=take, replace=False).tolist())
    chosen = sorted(int(c) for c in chosen)

    panel = counts[chosen][:, genes].toarray().astype(np.float64)
    cell_type = controls.cell_type[chosen]
    levels = np.unique(cell_type)
    remap = {int(level): i for i, level in enumerate(levels)}
    cell_type = np.array([remap[int(v)] for v in cell_type], dtype=np.int64)
    return ControlData(
        counts=panel,
        size_factors=controls.size_factors[chosen],
        cell_type=cell_type,
        n_cell_type=len(levels),
        k=k,
        donor=controls.donor[chosen],
        batch=controls.batch[chosen],
        annotations=None,
    )
