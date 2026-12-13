#!/usr/bin/env python
"""Prepare the Kang PBMC IFNB dataset for the comparator benchmark.

Source: GEO GSE96583 (Kang et al., Nat. Biotechnol. 2018), 10x PBMC from
eight donors, each split into an untreated and an IFN-beta treated pool
(GSM2560248 = control, GSM2560249 = stimulated). Raw counts, demuxlet
singlets, the same count QC as the baseline-programmes worktree
(>= 500 counts and >= 250 detected genes).

The raw files are read from the raw-data root (``LPPR_DATA_RAW``, default
``data/raw``; the Kang files are fetched by ``scripts/fetch_controls.sh``)
and the processed matrix is written to the git-ignored ``data/processed``.
Nothing is copied into git.

Usage:
    uv run python experiments/cb-comparators/prepare_kang.py \
        --raw-dir /path/to/kang
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lppr_dag.paths import raw_root

OUT = ROOT / "data" / "processed"
ENSEMBL = re.compile(r"(ENSG\d+)")

MIN_COUNTS = 500
MIN_GENES = 250


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tar_bytes(tar: tarfile.TarFile, name: str) -> bytes:
    member = tar.getmember(name)
    handle = tar.extractfile(member)
    assert handle is not None
    return handle.read()


def load_pool(
    tar: tarfile.TarFile,
    meta: pd.DataFrame,
    matrix_name: str,
    barcode_name: str,
) -> tuple[scipy.sparse.csr_matrix, pd.DataFrame]:
    """One 10x pool as cells x genes CSR with the demuxlet metadata rows."""
    matrix = scipy.io.mmread(io.BytesIO(gzip.decompress(_tar_bytes(tar, matrix_name))))
    matrix = scipy.sparse.csr_matrix(matrix).T.tocsr()  # cells x genes
    barcodes = gzip.decompress(_tar_bytes(tar, barcode_name)).decode().split()
    if matrix.shape[0] != len(barcodes):
        raise ValueError(f"{matrix_name}: {matrix.shape[0]} rows for {len(barcodes)} barcodes")
    missing = [b for b in barcodes if b not in meta.index]
    if missing:
        raise ValueError(f"{matrix_name}: {len(missing)} barcodes missing from metadata")
    return matrix, meta.loc[barcodes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=raw_root() / "kang")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()

    raw = args.raw_dir
    meta = pd.read_csv(raw / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t", index_col=0)
    genes_raw = gzip.decompress((raw / "GSE96583_genes.txt.gz").read_bytes()).decode()
    source_ids = []
    for line in genes_raw.splitlines()[1:]:
        match = ENSEMBL.search(line)
        source_ids.append(match.group(1) if match else "")

    with tarfile.open(raw / "GSE96583_RAW.tar") as tar:
        blocks, frames = [], []
        for matrix_name, barcode_name in [
            ("GSM2560248_2.1.mtx.gz", "GSM2560248_barcodes.tsv.gz"),
            ("GSM2560249_2.2.mtx.gz", "GSM2560249_barcodes.tsv.gz"),
        ]:
            block, frame = load_pool(tar, meta, matrix_name, barcode_name)
            blocks.append(block)
            frames.append(frame)
    counts = scipy.sparse.vstack(blocks).tocsr()
    meta = pd.concat(frames)
    if len(source_ids) < counts.shape[1]:
        source_ids += [""] * (counts.shape[1] - len(source_ids))
    source_ids = source_ids[: counts.shape[1]]

    totals = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.diff(counts.indptr)
    keep = (
        (totals >= MIN_COUNTS)
        & (detected >= MIN_GENES)
        & (meta["multiplets"] == "singlet").to_numpy()
    )
    counts = counts[keep]
    meta = meta.loc[keep]

    donors = sorted(meta["ind"].unique())
    cell_types = sorted(meta["cell"].unique())
    conditions = ["ctrl", "stim"]
    payload = {
        "counts_data": counts.data.astype(np.float32),
        "counts_indices": counts.indices.astype(np.int32),
        "counts_indptr": counts.indptr.astype(np.int64),
        "counts_shape": np.array(counts.shape, dtype=np.int64),
        "gene_ids": np.array(source_ids, dtype=object),
        "donor": meta["ind"].map({d: i for i, d in enumerate(donors)}).to_numpy(),
        "cell_type": meta["cell"].map({c: i for i, c in enumerate(cell_types)}).to_numpy(),
        "condition": meta["stim"].map({c: i for i, c in enumerate(conditions)}).to_numpy(),
        "donor_levels": np.array([str(d) for d in donors]),
        "cell_type_levels": np.array(cell_types),
        "condition_levels": np.array(conditions),
    }
    record = {
        "source": "GSE96583 batch2 (GSM2560248 control, GSM2560249 stimulated)",
        "raw_dir": str(raw),
        "raw_sha256": {
            "GSE96583_RAW.tar": sha256_file(raw / "GSE96583_RAW.tar"),
            "GSE96583_batch2.total.tsne.df.tsv.gz": sha256_file(
                raw / "GSE96583_batch2.total.tsne.df.tsv.gz"
            ),
        },
        "cells": int(counts.shape[0]),
        "cells_before_qc": int(keep.size),
        "genes": int(counts.shape[1]),
        "qc": {
            "min_counts": MIN_COUNTS,
            "min_genes": MIN_GENES,
            "singlets_only": True,
        },
        "cell_type_levels": cell_types,
        "donor_levels": [str(d) for d in donors],
        "condition_levels": conditions,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "kang_ifnb.npz"
    np.savez_compressed(path, **payload)
    record["output"] = str(path)
    record["output_sha256"] = sha256_file(path)
    (args.out_dir / "kang_ifnb.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
