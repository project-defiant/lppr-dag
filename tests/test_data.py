"""Loading prepared control cells and selecting a dense model panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from lppr_dag.data import Controls, load_controls, select_panel


def write_controls(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    counts = scipy.sparse.random(
        20, 10, density=0.4, random_state=seed, data_rvs=lambda n: rng.integers(1, 6, n)
    ).tocsr()
    counts = counts.astype(np.float64)
    np.savez_compressed(
        path,
        counts_data=counts.data,
        counts_indices=counts.indices,
        counts_indptr=counts.indptr,
        counts_shape=np.array(counts.shape),
        size_factors=rng.uniform(0.5, 2.0, 20),
        donor=np.repeat(np.arange(4), 5),
        cell_type=np.tile(np.arange(2), 10),
        batch=rng.normal(size=(20, 3)),
        cell_type_levels=np.array(["a", "b"]),
        donor_levels=np.array(["d0", "d1", "d2", "d3"]),
    )


def test_load_controls_roundtrip(tmp_path: Path):
    path = tmp_path / "controls.npz"
    write_controls(path)
    controls = load_controls(path)
    assert isinstance(controls, Controls)
    assert controls.counts.shape == (20, 10)
    assert controls.size_factors.shape == (20,)
    assert controls.batch.shape == (20, 3)
    assert list(controls.cell_type_levels) == ["a", "b"]


def test_select_panel_is_dense_and_stratified(tmp_path: Path):
    path = tmp_path / "controls.npz"
    write_controls(path)
    controls = load_controls(path)
    panel = select_panel(controls, n_genes=5, max_cells_per_group=2, k=2, seed=1)
    assert panel.counts.ndim == 2
    assert panel.counts.shape[1] == 5
    assert panel.counts.shape[0] <= 20
    assert panel.counts.shape[0] == panel.size_factors.size == panel.cell_type.size
    assert panel.n_cell_type == 2
    # At most two cells per (donor, cell type) group.
    pairs = list(zip(panel.donor, panel.cell_type))
    assert all(pairs.count(pair) <= 2 for pair in set(pairs))


def test_select_panel_is_reproducible(tmp_path: Path):
    path = tmp_path / "controls.npz"
    write_controls(path)
    controls = load_controls(path)
    a = select_panel(controls, n_genes=4, max_cells_per_group=2, k=2, seed=3)
    b = select_panel(controls, n_genes=4, max_cells_per_group=2, k=2, seed=3)
    assert np.array_equal(a.counts, b.counts)
    assert np.array_equal(a.cell_type, b.cell_type)


def test_real_controls_when_prepared():
    path = Path("data/processed/kang_controls.npz")
    if not path.exists():
        pytest.skip("prepared control cells are not present (data stays out of git)")
    controls = load_controls(path)
    assert controls.counts.shape[0] > 0
    assert controls.counts.shape[1] == 8248
    panel = select_panel(controls, n_genes=16, max_cells_per_group=2, k=2, seed=0)
    assert panel.counts.shape == (panel.size_factors.size, 16)
    assert np.all(panel.counts >= 0)
    assert np.allclose(panel.counts.sum(axis=1) > 0, True)
