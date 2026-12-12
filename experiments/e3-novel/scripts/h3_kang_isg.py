"""H3: do the discovered novel programmes match interferon-stimulated genes?

Kang 2018 PBMC, IFN-beta treated versus untreated cells.  The two 10x pools
are read from the raw GEO tar (read-only, outside this repository), QC'd
(singlets, 500 counts, 250 genes), mapped onto the frozen gene order and
subsampled.  ``H0`` is an NMF of the untreated cells; the treated residual is
then scored three ways:

- ``h0_only``: mean residual per gene after the NNLS projection on H0.
- ``unconstrained``: the novel kernel with no H0 (all genes allowed), the
  spike-and-slab indicators updated by hard EM.
- ``constrained``: the novel kernel with H0 and the masked projector.  This
  arm is expected to be infeasible with a dense H0 and is recorded either way.

ISG membership comes from the annotation matrix's Reactome/GO terms
(``R-HSA-913531`` Interferon Signaling as the primary set, ``GO:0034340``
response to type I interferon as the secondary one).

Run from the repository root::

    uv run python experiments/e3-novel/scripts/h3_kang_isg.py
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse

from common import ROOT, auroc, import_core, summarise, write_results

import lppr_dag.model as M
from lppr_dag.residual import project_onto_h0
from lppr_dag.sequential import nmf

ENSEMBL = re.compile(r"(ENSG\d+)")
MIN_COUNTS = 500
MIN_GENES = 250
DEFAULT_KANG = Path(
    "/home/misio-pysio/projects/LPPR-DAG/feat/baseline-programmes/data/raw/kang"
)
DEFAULT_ANNOTATIONS = Path(
    "/home/misio-pysio/projects/LPPR-DAG/feat/annotation-priors/data/annotations/processed/annotations.npz"
)
ISG_TERMS = {"primary": "R-HSA-913531", "secondary": "GO:0034340"}


def _gene_order() -> tuple[list[str], list[str]]:
    table = pd.read_csv(ROOT / "config/gene_order_k562_gwps.tsv", sep="\t")
    return table["gene_id"].tolist(), table["gene_name"].tolist()


def _tar_bytes(tar: tarfile.TarFile, name: str) -> bytes:
    handle = tar.extractfile(name)
    assert handle is not None
    return handle.read()


def load_kang(raw_dir: Path):
    """Both 10x pools as one cells x frozen-genes CSR with metadata."""
    frozen, gene_names = _gene_order()
    position = {gene: i for i, gene in enumerate(frozen)}
    genes_raw = gzip.decompress((raw_dir / "GSE96583_genes.txt.gz").read_bytes()).decode()
    source_ids = [ENSEMBL.search(line).group(1) for line in genes_raw.splitlines()[1:]]
    meta = pd.read_csv(
        raw_dir / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t", index_col=0
    )
    matrices = []
    labels = []
    barcodes_all = []
    with tarfile.open(raw_dir / "GSE96583_RAW.tar") as tar:
        for name, stim in (
            ("GSM2560248_2.1", False),
            ("GSM2560249_2.2", True),
        ):
            matrix = scipy.io.mmread(
                io.BytesIO(
                    gzip.decompress(_tar_bytes(tar, f"{name}.mtx.gz"))
                )
            ).tocsr()
            barcodes = (
                gzip.decompress(_tar_bytes(tar, f"{name.rsplit('_', 1)[0]}_barcodes.tsv.gz"))
                .decode()
                .split()
            )
            ids = source_ids + [""] * (matrix.shape[0] - len(source_ids))
            matrix = matrix.T.tocsr()
            keep_meta = meta.reindex(barcodes)
            keep = (
                (np.asarray(matrix.sum(axis=1)).ravel() >= MIN_COUNTS)
                & (np.diff(matrix.indptr) >= MIN_GENES)
                & (keep_meta["multiplets"] == "singlet").to_numpy()
                & keep_meta["cell"].notna().to_numpy()
            )
            matrix = matrix[keep]
            index = np.array([position.get(g, -1) for g in ids], dtype=np.int64)
            present = index >= 0
            coo = matrix.tocoo()
            rows = coo.row
            cols = index[coo.col]
            good = present[coo.col]
            mapped = scipy.sparse.csr_matrix(
                (coo.data[good], (rows[good], cols[good])),
                shape=(matrix.shape[0], len(frozen)),
            )
            matrices.append(mapped)
            labels.append(np.full(mapped.shape[0], stim, dtype=bool))
            barcodes_all.extend([b for b, k in zip(barcodes, keep, strict=True) if k])
    counts = scipy.sparse.vstack(matrices).tocsr()
    stim = np.concatenate(labels)
    selected_meta = meta.loc[barcodes_all]
    return counts, stim, selected_meta, gene_names


def select_cells(stim: np.ndarray, n_cells: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for group in (False, True):
        index = np.flatnonzero(stim == group)
        take = min(n_cells, index.size)
        chosen.extend(rng.choice(index, size=take, replace=False).tolist())
    return np.array(sorted(chosen))


def hvg_genes(counts: scipy.sparse.csr_matrix, n_genes: int) -> np.ndarray:
    library = np.asarray(counts.sum(axis=1)).ravel()
    normalised = counts.multiply(1e4 / np.maximum(library, 1.0)[:, None])
    dense = np.asarray(normalised.todense())
    variance = np.log1p(dense).var(axis=0)
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    eligible = detected >= 2
    score = np.where(eligible, variance, -np.inf)
    return np.argsort(-score, kind="stable")[:n_genes]


def isg_mask(gene_frozen_index: np.ndarray, annotations: Path) -> dict:
    z = np.load(annotations, allow_pickle=False)
    terms = json.loads(z["terms"][()])
    by_id = {term["term_id"]: i for i, term in enumerate(terms)}
    indptr, indices = z["indptr"], z["indices"]
    annotation_genes = z["gene_ids"]

    out = {}
    for label, term_id in ISG_TERMS.items():
        column = by_id[term_id]
        member = np.zeros(annotation_genes.size, dtype=bool)
        for gene in range(annotation_genes.size):
            terms_of_gene = indices[indptr[gene] : indptr[gene + 1]]
            member[gene] = bool(np.any(terms_of_gene == column))
        # annotation gene order == frozen order; map to the selected genes.
        out[label] = member[gene_frozen_index]
        out[f"{label}_name"] = terms[column]["name"]
        out[f"{label}_n"] = int(member.sum())
    return out


def precision_at(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    order = np.argsort(-scores, kind="stable")[:k]
    return float(labels[order].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kang-raw", type=Path, default=DEFAULT_KANG)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--n-cells-per-group", type=int, default=200)
    parser.add_argument("--n-genes", type=int, default=1500)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-novel", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    import_core()

    counts, stim, meta, gene_names = load_kang(args.kang_raw)
    chosen = select_cells(stim, args.n_cells_per_group, args.seed)
    counts = counts[chosen]
    stim = stim[chosen]
    meta = meta.iloc[chosen]
    genes = hvg_genes(counts, args.n_genes)
    dense = np.asarray(counts[:, genes].todense(), dtype=float)
    gene_names = np.asarray(gene_names)[genes]
    cell_type_levels = sorted(meta["cell"].unique())
    cell_type = np.array([cell_type_levels.index(c) for c in meta["cell"]])
    size_factor = np.asarray(dense.sum(axis=1)).ravel()
    treated = stim

    # H0 from the untreated cells.
    control = ~treated
    normalised = dense[control] / size_factor[control, None]
    w, h = nmf(normalised, args.k, n_iter=500, seed=args.seed)
    h0 = h / np.maximum(h.sum(axis=0, keepdims=True), 1e-300)
    usage = w
    projection = project_onto_h0(dense, size_factor, h0)

    isg = isg_mask(genes, args.annotations)
    labels = isg["primary"]

    residual = projection.residual
    h0_only = residual[treated].mean(axis=0)

    priors = M.NovelPriors(phi_log_mean=np.log(5.0), phi_log_sd=1.0)
    unconstrained = M.model_from_arrays(
        residual=residual,
        size_factor=size_factor,
        treated=treated,
        h0=np.zeros((0, dense.shape[1])),
        n_novel=args.n_novel,
        n_types=len(cell_type_levels),
        priors=priors,
    )
    init = M.initial_state_from_residual(
        residual,
        treated,
        np.zeros((0, dense.shape[1])),
        args.n_novel,
        len(cell_type_levels),
        np.random.default_rng(args.seed),
        scale=0.3,
    )
    unconstrained_fit = M.fit_map(
        unconstrained,
        init,
        cell_type,
        np.zeros((dense.shape[0], 0)),
        np.ones((args.n_novel, dense.shape[1]), dtype=bool),
        M.FitConfig(max_iter=400),
        update_inclusion=True,
        spike_scale=0.3,
        n_em=3,
    )
    d_h_unconstrained = unconstrained.d_h(
        unconstrained_fit.state.a, unconstrained_fit.included
    )
    scores = {
        "h0_only": h0_only,
        "unconstrained": np.abs(d_h_unconstrained).max(axis=0),
    }

    # The constrained arm with a dense H0: record the outcome, including a
    # refusal, instead of silently dropping it.
    constrained_arm: dict = {}
    try:
        accepted = np.ones((args.n_novel, dense.shape[1]), dtype=bool)
        constrained = M.model_from_arrays(
            residual=residual,
            size_factor=size_factor,
            treated=treated,
            h0=h0,
            n_novel=args.n_novel,
            n_types=len(cell_type_levels),
            priors=priors,
        )
        constrained_init = M.initial_state_from_residual(
            residual,
            treated,
            h0,
            args.n_novel,
            len(cell_type_levels),
            np.random.default_rng(args.seed),
            scale=0.3,
        )
        constrained_fit = M.fit_map(
            constrained,
            constrained_init,
            cell_type,
            projection.usage,
            accepted,
            M.FitConfig(max_iter=400),
            update_inclusion=True,
            spike_scale=0.3,
            n_em=3,
        )
        d_h_constrained = constrained.d_h(
            constrained_fit.state.a, constrained_fit.included
        )
        scores["constrained"] = np.abs(d_h_constrained).max(axis=0)
        constrained_arm = {
            "status": "fitted",
            "logp": float(constrained_fit.logp),
            "phi": float(constrained_fit.state.phi),
            "n_included": int(constrained_fit.included.sum()),
        }
    except ValueError as error:
        constrained_arm = {"status": "infeasible", "error": str(error)}

    # Third arm: plain NMF of the treated residual, the sequential baseline.
    _, h_seq = nmf(residual[treated], args.n_novel, n_iter=500, seed=args.seed)
    scores["sequential"] = np.abs(h_seq).max(axis=0)

    arm_summary = {}
    for name, score in scores.items():
        order = np.argsort(-score, kind="stable")
        arm_summary[name] = {
            "isg_auroc_primary": auroc(score, labels),
            "isg_auroc_secondary": auroc(score, isg["secondary"]),
            "precision_at_20_primary": precision_at(score, labels, 20),
            "precision_at_50_primary": precision_at(score, labels, 50),
            "top_20_genes": gene_names[order[:20]].tolist(),
            "top_20_isg": labels[order[:20]].tolist(),
            "mean_score_isg": float(score[labels].mean()),
            "mean_score_other": float(score[~labels].mean()),
        }

    # Positive control for the ISG set: does it actually respond to IFN-beta?
    stim_mean = (dense[treated] / size_factor[treated, None]).mean(axis=0)
    ctrl_mean = (dense[control] / size_factor[control, None]).mean(axis=0)
    log2fc = np.log2((stim_mean + 1e-3) / (ctrl_mean + 1e-3))
    classic = {"ISG15", "MX1", "IFIT1", "STAT1", "IRF7", "IFITM3"}
    response = {
        "auroc_abs_log2fc_for_isg": auroc(np.abs(log2fc), labels),
        "mean_abs_log2fc_isg": float(np.abs(log2fc[labels]).mean()),
        "mean_abs_log2fc_other": float(np.abs(log2fc[~labels]).mean()),
        "classic_genes": {
            str(gene): {
                "log2fc": float(log2fc[gene_names == gene][0]),
                "isg": bool(labels[gene_names == gene][0]),
            }
            for gene in sorted(classic)
            if np.any(gene_names == gene)
        },
    }


    results = {
        "configuration": {
            "n_cells": int(dense.shape[0]),
            "n_treated": int(treated.sum()),
            "n_genes": int(dense.shape[1]),
            "k": args.k,
            "n_novel": args.n_novel,
            "cell_types": cell_type_levels,
            "seed": args.seed,
            "isg_terms": {k: v for k, v in isg.items() if k.endswith("_name") or k.endswith("_n")},
        },
        "projection": {
            "clipped_fraction": projection.clipped_fraction,
            "kkt_violation": projection.kkt_violation,
        },
        "unconstrained_fit": {
            "logp": float(unconstrained_fit.logp),
            "phi": float(unconstrained_fit.state.phi),
            "n_included": int(unconstrained_fit.included.sum()),
        },
        "constrained_arm": constrained_arm,
        "isg_response": response,
        "arms": arm_summary,
    }
    path = write_results({"H3": results})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
