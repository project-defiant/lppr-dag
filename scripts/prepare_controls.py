#!/usr/bin/env python
"""Prepare control-cell count matrices for the baseline programme model.

Sources (read-only, raw data stays out of git):

- Kang 2018 PBMC: the untreated 10x pool ``GSM2560248_2.1.mtx.gz`` from
  GEO GSE96583, with the demuxlet metadata table.
- Sci-Plex K562 (Srivatsan & Trapnell 2020): non-targeting control cells of the
  K562 cell line from the 2.5 GB h5ad, read column-wise through h5py so the
  whole matrix is never loaded.

Both matrices are mapped onto the frozen K562 GWPS gene order
(``config/gene_order_k562_gwps.tsv``, 8,248 Ensembl ids) and written as
git-ignored ``data/processed/<name>_controls.npz`` plus a JSON record of the
input hashes, filters and output hashes.  The inputs are fetched by
``scripts/fetch_controls.sh`` into ``$LPPR_DATA_RAW`` and every one of them
is checked against ``config/control-checksums.sha256`` before use.

Usage:
    scripts/fetch_controls.sh
    uv run python scripts/prepare_controls.py
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lppr_dag.fetch import ChecksumError, read_checksums, sha256_file
from lppr_dag.paths import raw_root

ENSEMBL = re.compile(r"(ENSG\d+)")

MIN_COUNTS = 500
MIN_GENES = 250

# Inputs read by this script, named as in config/control-checksums.sha256
# (paths relative to the raw-data root).
KANG_FILES = (
    "GSE96583_RAW.tar",
    "GSE96583_genes.txt.gz",
    "GSE96583_batch2.total.tsne.df.tsv.gz",
)
SCIPLEX_FILE = "SrivatsanTrapnell2020_sciplex3.h5ad"
CHECKSUMS = ROOT / "config/control-checksums.sha256"


def verify_manifest(files: dict[str, Path], checksums_path: Path) -> dict[str, str]:
    """Require every input file to match its pinned SHA-256.

    Args:
        files: Manifest name (path relative to the raw-data root) to the
            file actually read.
        checksums_path: ``sha256sum``-style manifest.

    Returns:
        The verified ``name -> hex digest`` mapping.

    Raises:
        ChecksumError: If a file is missing, has no pinned checksum, or does
            not match it.
    """
    checksums = read_checksums(checksums_path)
    verified: dict[str, str] = {}
    for name, path in sorted(files.items()):
        expected = checksums.get(name)
        if expected is None:
            raise ChecksumError(f"{name} has no pinned checksum in {checksums_path}")
        if not path.exists():
            raise ChecksumError(f"missing control-cell input {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ChecksumError(
                f"checksum mismatch for {name}: expected {expected}, got {actual}"
            )
        verified[name] = actual
    return verified


def load_gene_order(path: Path) -> list[str]:
    table = pd.read_csv(path, sep="\t")
    return table["gene_id"].tolist()


def map_genes(source: list[str], frozen: list[str]) -> tuple[np.ndarray, int]:
    """Position of every source gene in the frozen order (-1 when absent)."""
    position = {gene: i for i, gene in enumerate(frozen)}
    index = np.array([position.get(gene, -1) for gene in source], dtype=np.int64)
    return index, int((index < 0).sum())


def scatter_to_frozen(
    counts: scipy.sparse.csr_matrix,
    source_ids: list[str],
    frozen: list[str],
) -> tuple[scipy.sparse.csr_matrix, dict]:
    """Reorder the gene columns of a cells x genes matrix onto the frozen order."""
    index, missing = map_genes(source_ids, frozen)
    present = index >= 0
    coo = counts.tocoo()
    keep = present[coo.col]
    rows = coo.row[keep]
    cols = index[coo.col[keep]]
    values = coo.data[keep]
    out = scipy.sparse.csr_matrix(
        (values, (rows, cols)), shape=(counts.shape[0], len(frozen))
    )
    out.sum_duplicates()
    covered = np.zeros(len(frozen), dtype=bool)
    covered[index[present]] = True
    return out, {
        "source_genes": len(source_ids),
        "frozen_genes": len(frozen),
        "source_genes_missing_from_frozen": missing,
        "frozen_genes_without_source": int((~covered).sum()),
    }


def size_factors(counts: scipy.sparse.csr_matrix) -> np.ndarray:
    """Sequencing-depth offset of the negative-binomial mean.

    The loading columns of ``H0`` sum to one and the usage rows of ``U`` sum
    to one, so ``mu = U H0`` is a relative mean that cannot carry the count
    scale. The offset does: ``s[c]`` is the cell's total UMI count, so
    ``s[c] * mu[c, g]`` is on the observed count scale.
    """
    return np.asarray(counts.sum(axis=1)).ravel()


def cell_qc(counts: scipy.sparse.csr_matrix) -> np.ndarray:
    totals = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.diff(counts.indptr)
    return (totals >= MIN_COUNTS) & (detected >= MIN_GENES)


def _tar_bytes(tar: tarfile.TarFile, name: str) -> bytes:
    member = tar.getmember(name)
    handle = tar.extractfile(member)
    assert handle is not None
    return handle.read()


def load_kang(raw_dir: Path, frozen: list[str]) -> tuple[dict, dict]:
    """Untreated Kang PBMC cells (GSM2560248) as a cells x frozen-genes CSR."""
    with tarfile.open(raw_dir / "GSE96583_RAW.tar") as tar:
        matrix = scipy.io.mmread(
            io.BytesIO(gzip.decompress(_tar_bytes(tar, "GSM2560248_2.1.mtx.gz")))
        ).tocsr()
        barcodes = (
            gzip.decompress(_tar_bytes(tar, "GSM2560248_barcodes.tsv.gz"))
            .decode()
            .split()
        )
    genes_raw = gzip.decompress((raw_dir / "GSE96583_genes.txt.gz").read_bytes()).decode()
    source_ids = [ENSEMBL.search(line).group(1) for line in genes_raw.splitlines()[1:]]
    if len(source_ids) < matrix.shape[0]:
        source_ids += [""] * (matrix.shape[0] - len(source_ids))

    meta = pd.read_csv(
        raw_dir / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t", index_col=0
    )
    missing = [b for b in barcodes if b not in meta.index]
    if missing:
        raise ValueError(f"{len(missing)} barcodes missing from the metadata table")
    meta = meta.loc[barcodes]

    counts = matrix.T.tocsr()  # cells x genes
    # Singlets only: the `multiplets` demuxlet call flags doublets, which
    # would contaminate both the counts and the cell-type labels.
    keep = cell_qc(counts) & (meta["multiplets"] == "singlet").to_numpy()
    counts = counts[keep]
    meta = meta.loc[keep]

    frozen_counts, gene_record = scatter_to_frozen(counts, source_ids, frozen)
    donors = sorted(meta["ind"].unique())
    cell_types = sorted(meta["cell"].unique())
    record = {
        "cells": int(frozen_counts.shape[0]),
        "genes": gene_record,
        "cell_type_levels": cell_types,
        "donor_levels": [str(d) for d in donors],
        "batch": "single 10x library (GSM2560248); no batch contrast stored",
        "qc": {
            "min_counts": MIN_COUNTS,
            "min_genes": MIN_GENES,
            "singlets_only": True,
        },
    }
    payload = {
        "counts": frozen_counts,
        "size_factors": size_factors(frozen_counts),
        "donor": meta["ind"].map({d: i for i, d in enumerate(donors)}).to_numpy(),
        "cell_type": meta["cell"]
        .map({c: i for i, c in enumerate(cell_types)})
        .to_numpy(),
        "batch": np.zeros((frozen_counts.shape[0], 0)),
        "cell_type_levels": np.array(cell_types),
        "donor_levels": np.array([str(d) for d in donors]),
    }
    return payload, record


def _decode_categorical(group: h5py.Group) -> np.ndarray:
    categories = [
        c.decode() if isinstance(c, bytes) else str(c)
        for c in group["categories"][:]
    ]
    codes = group["codes"][:]
    return np.array(categories, dtype=object)[codes]


def load_k562(h5ad: Path, frozen: list[str]) -> tuple[dict, dict]:
    """Non-targeting K562 control cells of the sci-Plex h5ad."""
    with h5py.File(h5ad, "r") as f:
        cell_line = _decode_categorical(f["obs"]["cell_line"])
        perturbation = _decode_categorical(f["obs"]["perturbation"])
        plate = _decode_categorical(f["obs"]["plate"])
        var_group = f["var"]["ensembl_id"]
        var_categories = [
            c.decode() if isinstance(c, bytes) else str(c)
            for c in var_group["categories"][:]
        ]
        source_ids = np.array(var_categories, dtype=object)[var_group["codes"][:]]

        mask = (cell_line == "K562") & (perturbation == "control")
        cells = np.flatnonzero(mask)

        x = f["X"]
        indptr = x["indptr"][:]
        indices = x["indices"]
        values = x["data"]
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for out_row, cell in enumerate(cells):
            start, end = indptr[cell], indptr[cell + 1]
            gene_idx = indices[start:end]
            rows.append(np.full(end - start, out_row))
            cols.append(gene_idx)
            vals.append(values[start:end])
        counts = scipy.sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(cells.size, len(source_ids)),
        )

    keep = cell_qc(counts)
    counts = counts[keep]
    plates = plate[cells][keep]
    frozen_counts, gene_record = scatter_to_frozen(counts, list(source_ids), frozen)
    plate_levels = sorted(np.unique(plates).tolist())
    one_hot = np.zeros((frozen_counts.shape[0], len(plate_levels)))
    plate_index = {p: i for i, p in enumerate(plate_levels)}
    for row, p in enumerate(plates):
        one_hot[row, plate_index[p]] = 1.0
    # Centre and drop the last plate: full-rank contrasts relative to the mean.
    batch = one_hot - one_hot.mean(axis=0, keepdims=True)
    batch = batch[:, :-1] if len(plate_levels) > 1 else batch
    record = {
        "cells": int(frozen_counts.shape[0]),
        "cells_before_qc": int(cells.size),
        "genes": gene_record,
        "cell_type_levels": ["K562"],
        "donor_levels": ["K562"],
        "plate_levels": plate_levels,
        "batch": f"{batch.shape[1]} centred plate contrasts (last plate dropped)",
        "qc": {"min_counts": MIN_COUNTS, "min_genes": MIN_GENES},
    }
    payload = {
        "counts": frozen_counts,
        "size_factors": size_factors(frozen_counts),
        "donor": np.zeros(frozen_counts.shape[0], dtype=np.int64),
        "cell_type": np.zeros(frozen_counts.shape[0], dtype=np.int64),
        "batch": batch,
        "cell_type_levels": np.array(["K562"]),
        "donor_levels": np.array(["K562"]),
        "plate_levels": np.array(plate_levels),
    }
    return payload, record


def save_controls(
    out_dir: Path, name: str, payload: dict, record: dict
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_controls.npz"
    counts = payload["counts"].tocsr()
    np.savez_compressed(
        path,
        counts_data=counts.data,
        counts_indices=counts.indices,
        counts_indptr=counts.indptr,
        counts_shape=np.array(counts.shape),
        size_factors=payload["size_factors"],
        donor=payload["donor"],
        cell_type=payload["cell_type"],
        batch=payload["batch"],
        cell_type_levels=payload["cell_type_levels"],
        donor_levels=payload["donor_levels"],
    )
    record = dict(record)
    record["output"] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kang-raw", type=Path, default=raw_root() / "kang")
    parser.add_argument(
        "--k562-h5ad",
        type=Path,
        default=raw_root() / "sciplex" / SCIPLEX_FILE,
        help="sci-Plex h5ad (default: $LPPR_DATA_RAW/sciplex)",
    )
    parser.add_argument(
        "--gene-order",
        type=Path,
        default=ROOT / "config/gene_order_k562_gwps.tsv",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=CHECKSUMS,
        help="pinned input checksums (default: config/control-checksums.sha256)",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument(
        "--record", type=Path, default=ROOT / "data/processed/controls.json"
    )
    args = parser.parse_args()

    frozen = load_gene_order(args.gene_order)
    files = {f"kang/{name}": args.kang_raw / name for name in KANG_FILES}
    files[f"sciplex/{SCIPLEX_FILE}"] = args.k562_h5ad
    inputs: dict[str, str] = {"gene_order": sha256_file(args.gene_order)}
    inputs.update(verify_manifest(files, args.checksums))

    record: dict = {"inputs": inputs, "datasets": {}}
    kang_payload, kang_record = load_kang(args.kang_raw, frozen)
    record["datasets"]["kang"] = save_controls(
        args.out_dir, "kang", kang_payload, kang_record
    )
    k562_payload, k562_record = load_k562(args.k562_h5ad, frozen)
    record["datasets"]["k562"] = save_controls(
        args.out_dir, "k562", k562_payload, k562_record
    )
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
