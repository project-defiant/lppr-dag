"""Tests for the Tahoe-100M preparation primitives."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lppr_dag.tahoe import (
    aggregate_shards,
    encode_signed,
    frozen_token_lookup,
    interaction_noise,
    parse_drug_conc,
    power_assessment,
    prepare_tahoe,
    project_usage,
    replicate_variability,
    usage_composition,
    zscore_log_cpm,
)


def _list_array(rows, dtype):
    return pa.array(
        [np.asarray(r, dtype=dtype) for r in rows],
        type=pa.list_(pa.from_numpy_dtype(dtype)),
    )


def make_tiny_plate(
    tmp_path,
    name="train-00000-of-00001.parquet",
    control_line="CL2",
    plate="plate1",
    prefix="smp",
):
    """Two wells x five cells: parallel genes/expressions lists with a CLS marker.

    Token 1 is the CLS marker (first entry of every row, dropped). Tokens 10-13
    are real genes; token 99 is a gene outside the frozen order. The DMSO well
    holds ``control_line`` instead of CL2 when overridden. ``prefix`` changes
    the sample labels so two plates can carry the same wells.
    """
    genes = [
        [1, 10, 12],
        [1, 11],
        [1, 10, 13],
        [1, 12, 99],
        [1, 11, 12],
    ]
    expr = [
        [-2.0, 1.0, 3.0],
        [-2.0, 2.0],
        [-2.0, 4.0, 1.0],
        [-2.0, 5.0, 7.0],
        [-2.0, 1.0, 1.0],
    ]
    table = pa.table(
        {
            "genes": _list_array(genes, np.int64),
            "expressions": _list_array(expr, np.float32),
            "sample": [f"{prefix}_1", f"{prefix}_1", f"{prefix}_1", f"{prefix}_2", f"{prefix}_2"],
            "cell_line_id": ["CL1", "CL1", "CL2", "CL1", control_line],
            "drug": ["drugA"] * 3 + ["DMSO_TF"] * 2,
            "plate": [plate] * 5,
        }
    )
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=2)
    return path


def make_metadata(tmp_path, extra_samples=()):
    """Tiny Tahoe metadata tables written as parquet.

    ``extra_samples`` adds ``(sample, plate, compound, conc)`` rows to the
    sample metadata (without expression data).
    """
    sample = pd.DataFrame(
        {
            "sample": ["smp_1", "smp_2", *[s[0] for s in extra_samples]],
            "plate": ["plate1", "plate1", *[s[1] for s in extra_samples]],
            "drug": ["drugA", "DMSO_TF", *[s[2] for s in extra_samples]],
            "drugname_drugconc": [
                "[('drugA', 0.05, 'uM')]",
                "[('DMSO_TF', 0.0, 'uM')]",
                *[f"[('{s[2]}', {s[3]}, 'uM')]" for s in extra_samples],
            ],
        }
    )
    gene = pd.DataFrame(
        {
            "gene_symbol": ["G10", "G11", "G12", "G13", "G99"],
            "ensembl_id": ["ENSG10", "ENSG11", "ENSG12", "ENSG13", "ENSG99"],
            "token_id": [10, 11, 12, 13, 99],
        }
    )
    drug = pd.DataFrame({"drug": ["drugA", "DMSO_TF"], "targets": ["T1", None]})
    cell_line = pd.DataFrame(
        {
            "cell_name": ["line one", "line two"],
            "Cell_ID_Cellosaur": ["CL1", "CL2"],
        }
    )
    out = tmp_path / "metadata"
    out.mkdir()
    for name, df in (
        ("sample_metadata", sample),
        ("gene_metadata", gene),
        ("drug_metadata", drug),
        ("cell_line_metadata", cell_line),
    ):
        df.to_parquet(out / f"{name}.parquet")
    return out


def test_parse_drug_conc_strips_and_parses() -> None:
    assert parse_drug_conc("[('Erdafitinib ', 0.05, 'uM')]") == ("Erdafitinib", 0.05, "uM")
    assert parse_drug_conc("[('DMSO_TF', 0.0, 'uM')]") == ("DMSO_TF", 0.0, "uM")


def test_parse_drug_conc_rejects_malformed() -> None:
    with pytest.raises(ValueError):
        parse_drug_conc("not a list")


def test_frozen_token_lookup_maps_ensembl_ids() -> None:
    gene = pd.DataFrame(
        {
            "ensembl_id": ["ENSG10", "ENSG11", "ENSG99"],
            "token_id": [10, 11, 99],
        }
    )
    lookup = frozen_token_lookup(gene, ["ENSG11", "ENSG10"])
    assert lookup[10] == 1
    assert lookup[11] == 0
    assert lookup[99] == -1
    assert lookup[5] == -1


def test_zscore_log_cpm_is_a_gene_wise_zscore() -> None:
    counts = np.array([[1.0, 0.0, 4.0], [3.0, 2.0, 0.0]])
    totals = np.array([100.0, 200.0])
    out = zscore_log_cpm(counts, totals)
    expected = np.log1p(counts / totals[:, None] * 1e6)
    expected = (expected - expected.mean(axis=1, keepdims=True)) / expected.std(
        axis=1, ddof=1, keepdims=True
    )
    np.testing.assert_allclose(out, expected)


def test_encode_signed_stacks_positive_and_negative_blocks() -> None:
    x = np.array([[1.0, -2.0], [0.0, 3.0]])
    out = encode_signed(x)
    np.testing.assert_array_equal(out, [[1.0, 0.0, 0.0, 2.0], [0.0, 3.0, 0.0, 0.0]])


def test_usage_composition_floors_and_normalises() -> None:
    usage = np.array([[1.0, 1.0, 0.0], [2.0, 0.0, 0.0]])
    out = usage_composition(usage, floor=1e-6)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    assert (out > 0).all()
    assert out[0, 2] == pytest.approx(1e-6 / (1.0 + 1e-6))
    with pytest.raises(ValueError):
        usage_composition(np.zeros((1, 3)))


def test_aggregate_shards_sums_cells_by_well_and_cell_line(tmp_path) -> None:
    path = make_tiny_plate(tmp_path)
    lookup = np.full(100, -1, dtype=int)
    lookup[[10, 11, 12, 13]] = [0, 1, 2, 3]
    out = aggregate_shards([path], lookup, n_frozen=4, min_cells=1)
    # Four groups: (smp_1, CL1), (smp_1, CL2), (smp_2, CL1), (smp_2, CL2).
    assert out.counts.shape == (4, 4)
    keys = list(zip(out.sample, out.cell_line))
    assert sorted(keys) == [
        ("smp_1", "CL1"),
        ("smp_1", "CL2"),
        ("smp_2", "CL1"),
        ("smp_2", "CL2"),
    ]
    row = keys.index(("smp_1", "CL1"))
    np.testing.assert_array_equal(out.counts[row].toarray().ravel(), [1, 2, 3, 0])
    # Total counts exclude the CLS marker and include genes outside the basis.
    row = keys.index(("smp_2", "CL1"))
    assert out.total_counts[row] == 12.0
    np.testing.assert_array_equal(
        out.counts[keys.index(("smp_2", "CL1"))].toarray().ravel(), [0, 0, 5, 0]
    )
    np.testing.assert_array_equal(out.n_cells, [2, 1, 1, 1])
    assert out.record["cells"] == 5


def test_aggregate_shards_filters_small_groups(tmp_path) -> None:
    path = make_tiny_plate(tmp_path)
    lookup = np.zeros(100, dtype=int)
    out = aggregate_shards([path], lookup, n_frozen=4, min_cells=2)
    assert out.counts.shape[0] == 1  # only (smp_1, CL1) has two cells


def test_aggregate_shards_batches_do_not_change_the_result(tmp_path) -> None:
    path = make_tiny_plate(tmp_path)
    lookup = np.full(100, -1, dtype=int)
    lookup[[10, 11, 12, 13]] = [0, 1, 2, 3]
    one = aggregate_shards([path], lookup, n_frozen=4, min_cells=1, batch_row_groups=1)
    many = aggregate_shards([path], lookup, n_frozen=4, min_cells=1, batch_row_groups=100)
    np.testing.assert_array_equal(one.counts.toarray(), many.counts.toarray())
    np.testing.assert_array_equal(one.total_counts, many.total_counts)
    np.testing.assert_array_equal(one.n_cells, many.n_cells)


def test_aggregate_shards_rejects_inconsistent_metadata(tmp_path) -> None:
    path = make_tiny_plate(tmp_path)
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("plate"),
        "plate",
        pa.array(["plate1", "plate2", "plate1", "plate1", "plate1"]),
    )
    bad = tmp_path / "bad.parquet"
    pq.write_table(table, bad)
    with pytest.raises(ValueError):
        aggregate_shards([bad], np.zeros(100, dtype=int), n_frozen=4, min_cells=1)


def test_plate_sort_key_orders_plate10_after_plate9() -> None:
    from lppr_dag.tahoe import _plate_sort_key

    labels = ["plate10", "plate4", "plate9", "plate1"]
    assert sorted(labels, key=_plate_sort_key) == ["plate1", "plate4", "plate9", "plate10"]


def test_filter_plates_drops_rows_and_recomputes_the_reference() -> None:
    from lppr_dag.tahoe import filter_plates

    prepared = {
        "y": np.array([[0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.5, 0.5]]),
        "x": np.array([[0.3, 0.7], [0.3, 0.7], [0.5, 0.5], [0.5, 0.5]]),
        "plate": np.array(["plate4", "plate4", "plate9", "plate9"]),
        "cell_line": np.array(["CL1", "CL1", "CL1", "CL2"]),
        "is_control": np.array([True, False, True, True]),
        "well": np.array(["w1", "w2", "w3", "w4"]),
        "n_cells": np.array([100, 200, 300, 400]),
        "record": {
            "plate": ["plate4", "plate9"],
            "n_plates": 2,
            "n_rows": 4,
            "n_wells": 4,
            "n_cells_used": 1000,
            "wells_per_plate": {"plate4": 2, "plate9": 2},
            "controls": {"rows": 2, "wells": 2},
        },
    }
    out = filter_plates(prepared, ["plate9"])
    assert out["plate"].tolist() == ["plate4", "plate4"]
    assert out["record"]["n_plates"] == 1
    assert out["record"]["plate"] == ["plate4"]
    assert out["record"]["n_rows"] == 2
    assert out["record"]["controls"] == {"rows": 1, "wells": 1}
    # The reference of CL1 is the control composition of the kept plate.
    np.testing.assert_allclose(out["x"], [[0.2, 0.8], [0.2, 0.8]])
    with pytest.raises(ValueError):
        filter_plates(prepared, ["plate4", "plate9"])


def test_aggregate_shards_keeps_plates_apart(tmp_path) -> None:
    first = make_tiny_plate(
        tmp_path, name="train-00000-of-00002.parquet", plate="plate1", prefix="a"
    )
    second = make_tiny_plate(
        tmp_path, name="train-00001-of-00002.parquet", plate="plate2", prefix="b"
    )
    lookup = np.full(100, -1, dtype=int)
    lookup[[10, 11, 12, 13]] = [0, 1, 2, 3]
    out = aggregate_shards([first, second], lookup, n_frozen=4, min_cells=1)
    plates = dict(zip(zip(out.sample, out.cell_line), out.plate))
    assert plates[("a_1", "CL1")] == "plate1"
    assert plates[("b_1", "CL1")] == "plate2"
    assert set(out.plate) == {"plate1", "plate2"}
    # Eight groups: two wells x two lines x two plates.
    assert out.counts.shape[0] == 8
    assert out.record["plates"] == {"plate1": 4, "plate2": 4}
    assert out.record["plate_shard_ranges"] == {"plate1": [0, 0], "plate2": [1, 1]}


def test_project_usage_returns_compositions() -> None:
    rng = np.random.default_rng(0)
    h = rng.gamma(2.0, size=(3, 16))  # two-block basis over 8 features = 4 genes
    x = rng.gamma(2.0, size=(5, 8))
    usage, y = project_usage(x, h, floor=1e-6)
    assert usage.shape == (5, 3)
    assert y.shape == (5, 3)
    np.testing.assert_allclose(y.sum(axis=1), 1.0, atol=1e-12)
    assert (y > 0).all()


def test_prepare_tahoe_end_to_end(tmp_path) -> None:
    make_tiny_plate(tmp_path / "raw" / "shards")
    make_metadata(tmp_path / "raw")
    rng = np.random.default_rng(0)
    h = rng.gamma(2.0, size=(3, 8))
    frozen = ["ENSG10", "ENSG11", "ENSG12", "ENSG13"]
    out = prepare_tahoe(
        tmp_path / "raw",
        frozen_gene_ids=frozen,
        h_encoded=h,
        min_cells=1,
        min_control_cells=1,
    )
    assert out["y"].shape == (4, 3)
    np.testing.assert_allclose(out["y"].sum(axis=1), 1.0, atol=1e-12)
    assert out["x"].shape == (4, 3)
    # Control rows are the DMSO composition of their own cell line.
    is_control = out["is_control"]
    assert is_control.sum() == 2
    control = {line: out["y"][i] for i, line in enumerate(out["cell_line"]) if is_control[i]}
    for i, line in enumerate(out["cell_line"]):
        np.testing.assert_allclose(out["x"][i], control[line], atol=1e-12)
    assert out["record"]["n_cell_lines"] == 2
    assert out["record"]["n_genes_matched"] == 4
    assert out["record"]["n_genes_missing"] == 0
    json.dumps(out["record"])


def test_prepare_tahoe_zero_fills_missing_genes(tmp_path) -> None:
    make_tiny_plate(tmp_path / "raw" / "shards")
    make_metadata(tmp_path / "raw")
    rng = np.random.default_rng(0)
    h = rng.gamma(2.0, size=(3, 10))  # two-block basis over 5 genes
    out = prepare_tahoe(
        tmp_path / "raw",
        frozen_gene_ids=["ENSG10", "ENSG11", "ENSG12", "ENSG13", "ENSG14"],
        h_encoded=h,
        min_cells=1,
        min_control_cells=1,
    )
    assert out["record"]["n_genes_matched"] == 4
    assert out["record"]["n_genes_missing"] == 1
    assert out["record"]["missing_examples"] == ["ENSG14"]


def test_prepare_tahoe_keeps_control_below_the_main_threshold(tmp_path) -> None:
    make_tiny_plate(tmp_path / "raw" / "shards")
    make_metadata(tmp_path / "raw")
    rng = np.random.default_rng(0)
    h = rng.gamma(2.0, size=(3, 8))
    frozen = ["ENSG10", "ENSG11", "ENSG12", "ENSG13"]
    # drugA well: CL1 has 2 cells, CL2 has 1. DMSO well: both lines have 1.
    # Controls are kept at the lower control threshold, treated rows are not.
    out = prepare_tahoe(
        tmp_path / "raw",
        frozen_gene_ids=frozen,
        h_encoded=h,
        min_cells=2,
        min_control_cells=1,
    )
    assert set(zip(out["cell_line"], out["is_control"])) == {
        ("CL1", False),
        ("CL1", True),
        ("CL2", True),
    }
    assert out["record"]["controls"]["rows"] == 2


def test_prepare_tahoe_drops_rows_without_a_control_reference(tmp_path) -> None:
    # The DMSO well has no CL2 cell: CL2 treated rows have no reference.
    make_tiny_plate(tmp_path / "raw" / "shards", control_line="CL3")
    make_metadata(tmp_path / "raw")
    rng = np.random.default_rng(0)
    h = rng.gamma(2.0, size=(3, 8))
    out = prepare_tahoe(
        tmp_path / "raw",
        frozen_gene_ids=["ENSG10", "ENSG11", "ENSG12", "ENSG13"],
        h_encoded=h,
        min_cells=1,
        min_control_cells=1,
    )
    assert set(zip(out["cell_line"], out["is_control"])) == {
        ("CL1", False),
        ("CL1", True),
        ("CL3", True),
    }
    assert out["record"]["lines_without_control"] == ["CL2"]
    assert out["record"]["rows_dropped_no_control"] == 1


def test_prepare_tahoe_pools_controls_across_plates(tmp_path) -> None:
    # Two plates, each with its own DMSO well of the same line; the reference
    # is the mean over both control rows, not one plate's.
    make_tiny_plate(
        tmp_path / "raw" / "shards",
        name="train-00000-of-00002.parquet",
        plate="plate1",
        prefix="a",
    )
    make_tiny_plate(
        tmp_path / "raw" / "shards",
        name="train-00001-of-00002.parquet",
        plate="plate2",
        prefix="b",
    )
    make_metadata(
        tmp_path / "raw",
        extra_samples=(
            ("a_1", "plate1", "drugA", 0.05),
            ("a_2", "plate1", "DMSO_TF", 0.0),
            ("b_1", "plate2", "drugA", 0.05),
            ("b_2", "plate2", "DMSO_TF", 0.0),
        ),
    )
    rng = np.random.default_rng(0)
    h = rng.gamma(2.0, size=(3, 8))
    out = prepare_tahoe(
        tmp_path / "raw",
        frozen_gene_ids=["ENSG10", "ENSG11", "ENSG12", "ENSG13"],
        h_encoded=h,
        min_cells=1,
        min_control_cells=1,
    )
    assert out["record"]["n_wells"] == 4
    assert out["record"]["n_plates"] == 2
    assert out["record"]["controls"]["wells"] == 2
    # Both DMSO rows of CL1 (one per plate) are averaged.
    control_rows = np.flatnonzero(out["is_control"] & (out["cell_line"] == "CL1"))
    assert control_rows.shape[0] == 2
    np.testing.assert_allclose(out["x"][control_rows[0]], out["x"][control_rows[1]])
    np.testing.assert_allclose(out["x"][control_rows[0]], out["y"][control_rows].mean(axis=0))


def test_replicate_variability_pools_within_condition_variance() -> None:
    # Two lines x one condition with two wells each: line 0 differs by 0.2
    # between wells, line 1 is identical.
    y = np.array([[0.1, 0.0], [0.3, 0.0], [0.2, 0.0], [0.2, 0.0]])
    out = replicate_variability(y, [0, 0, 1, 1], [0, 0, 0, 0])
    assert out["n_groups"] == 2
    assert out["n_replicated_groups"] == 2
    assert out["df"] == 2
    assert out["programmes"][0]["sd"] == pytest.approx(0.1)
    assert out["programmes"][1]["sd"] == 0.0


def test_replicate_variability_ignores_singletons() -> None:
    out = replicate_variability(np.array([[0.5], [0.7]]), [0, 1], [0, 1])
    assert out["n_replicated_groups"] == 0
    assert out["df"] == 0
    assert out["programmes"][0]["sd"] is None


def test_power_assessment_counts_replication() -> None:
    sample = pd.DataFrame(
        {
            "sample": [f"s{i}" for i in range(6)],
            "plate": ["p1", "p1", "p2", "p2", "p3", "p3"],
            "drug": ["A", "B", "A", "C", "A", "B"],
            "drugname_drugconc": [
                "[('A', 0.05, 'uM')]",
                "[('B', 0.05, 'uM')]",
                "[('A', 0.05, 'uM')]",
                "[('C', 0.5, 'uM')]",
                "[('A', 0.05, 'uM')]",
                "[('B', 0.5, 'uM')]",
            ],
        }
    )
    out = power_assessment(sample, n_cell_lines=50, k=12)
    assert out["n_wells"] == 6
    assert out["n_plates"] == 3
    assert out["n_compounds"] == 3
    assert out["n_conditions"] == 4
    assert out["wells_per_condition"]["max"] == 3
    assert out["n_conditions_with_one_well"] == 3
    assert out["interaction"]["rank_bound"] == 49
    assert out["interaction"]["observations"] == 4 * 49
    json.dumps(out)


def test_interaction_noise_recovers_the_noise_sd() -> None:
    rng = np.random.default_rng(0)
    n_rows, n_cols, k, sd = 6, 20, 2, 0.01
    rows = np.repeat(np.arange(n_rows), n_cols)
    cols = np.tile(np.arange(n_cols), n_rows)
    y = np.zeros((rows.shape[0], k))
    for p in range(k):
        mu = 0.1
        r = rng.normal(0, 0.02, n_rows)
        c = rng.normal(0, 0.02, n_cols)
        y[:, p] = mu + r[rows] + c[cols] + rng.normal(0, sd, rows.shape[0])
    out = interaction_noise(y, rows, cols)
    assert out["rows"] == n_rows
    assert out["cols"] == n_cols
    for rec in out["programmes"]:
        assert rec["sd"] == pytest.approx(sd, rel=0.35)
        assert rec["edge"] == pytest.approx(rec["sd"] * (np.sqrt(n_rows) + np.sqrt(n_cols)))
        # Pure noise: nothing should tower over the Marchenko-Pastur edge.
        assert rec["n_above_edge"] <= 1


def test_interaction_noise_marks_constant_programmes_inactive() -> None:
    rows = np.repeat(np.arange(4), 5)
    cols = np.tile(np.arange(5), 4)
    y = np.zeros((20, 2))
    y[:, 0] = np.linspace(0.1, 0.9, 20) + np.tile(np.arange(5), 4) * 0.01
    y[:, 0] += np.random.default_rng(0).normal(0, 0.05, 20)  # non-additive part
    y[:, 1] = 0.5 + 1e-15 * np.arange(20)  # numerically constant: at the floor
    out = interaction_noise(y, rows, cols)
    assert out["programmes"][0]["active"] is True
    assert out["programmes"][1]["active"] is False
    assert out["programmes"][1]["n_above_edge"] == 0
    assert out["n_active"] == 1


def test_interaction_noise_detects_a_planted_rank1_signal() -> None:
    rng = np.random.default_rng(1)
    n_rows, n_cols, sd = 20, 60, 0.01
    rows = np.repeat(np.arange(n_rows), n_cols)
    cols = np.tile(np.arange(n_cols), n_rows)
    u = rng.normal(size=n_rows)
    u /= np.linalg.norm(u)
    v = rng.normal(size=n_cols)
    v /= np.linalg.norm(v)
    amplitude = 3.0 * sd * (np.sqrt(n_rows) + np.sqrt(n_cols))
    y = (
        0.1
        + rng.normal(0, sd, rows.shape[0])
        + amplitude * np.outer(u, v)[rows, cols]
    )[:, None]
    out = interaction_noise(y, rows, cols)
    rec = out["programmes"][0]
    assert rec["top_singular"] > rec["edge"]
    assert rec["n_above_edge"] >= 1
