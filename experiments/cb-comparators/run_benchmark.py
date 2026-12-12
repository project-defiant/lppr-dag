#!/usr/bin/env python
"""Comparator benchmark on the Kang IFNB dataset.

One shared dataset and one shared split for every method:

- dataset: Kang PBMC IFNB (``prepare_kang.py``), log-normalised to 10k
  counts and restricted to the 2,000 most variable genes of the fit cells;
- split: cells held out at 30% within every (donor, cell type, condition)
  stratum, seed 0, so each method is fit on the same cells and scored on the
  same held-out cells.

Every method is scored on what it can honestly produce:

- *predictive* methods (CellOT, CellCap) predict treated expression for
  held-out control cells and are scored on the composition and on the
  shift under both the control and the perturbed-centroid reference;
- *effect* methods (CINEMA-OT, D-SPIN) estimate the treatment effect from
  the fit cells of a group and are scored on the shift of that estimate
  against the held-out shift (a bridged observable: they cannot predict a
  composition for a new cell).

The metric helpers are in ``lppr_dag.comparator`` and are unit-tested by
``tests/test_comparator.py``. Results are written to ``results.json``.

Usage:
    uv run python experiments/cb-comparators/run_benchmark.py \
        --methods m0 cinemaot dspin cellot
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.sparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lppr_dag.comparator import (  # noqa: E402
    condition_samples,
    evaluate_prediction,
    stratified_split,
)

DATA = ROOT / "data" / "processed" / "kang_ifnb.npz"
RESULTS = HERE / "results.json"

N_HVG = 2000
HOLDOUT = 0.3
SEED = 0
MIN_EVAL = 5
MAX_TRAIN_CELLS = 2000


# --------------------------------------------------------------------------
# data


def load_kang(path: Path = DATA) -> dict:
    payload = np.load(path, allow_pickle=True)
    counts = scipy.sparse.csr_matrix(
        (payload["counts_data"], payload["counts_indices"], payload["counts_indptr"]),
        shape=tuple(payload["counts_shape"]),
    )
    return {
        "counts": counts,
        "donor": payload["donor"],
        "cell_type": payload["cell_type"],
        "condition": payload["condition"],
        "donor_levels": payload["donor_levels"],
        "cell_type_levels": payload["cell_type_levels"],
        "condition_levels": payload["condition_levels"],
        "gene_ids": payload["gene_ids"],
    }


def sparse_log_normalise(counts: scipy.sparse.csr_matrix, target: float = 1e4):
    totals = np.asarray(counts.sum(axis=1)).ravel()
    totals[totals == 0] = 1.0
    scaled = counts.multiply((target / totals)[:, None]).tocsr()
    scaled.data = np.log1p(scaled.data)
    return scaled


def select_hvg(x: scipy.sparse.csr_matrix, n_hvg: int) -> np.ndarray:
    """Top-variance genes of a log-normalised sparse matrix."""
    mean = np.asarray(x.mean(axis=0)).ravel()
    mean_square = np.asarray(x.multiply(x).mean(axis=0)).ravel()
    variance = mean_square - mean**2
    order = np.argsort(variance)[::-1]
    return np.sort(order[:n_hvg])


def dense_cells(x: scipy.sparse.csr_matrix, index: np.ndarray) -> np.ndarray:
    return np.asarray(x[index].todense(), dtype=np.float64)


# --------------------------------------------------------------------------
# groups


def stratum_labels(data: dict) -> np.ndarray:
    return np.array(
        [
            f"{d}|{t}|{c}"
            for d, t, c in zip(data["donor"], data["cell_type"], data["condition"])
        ]
    )


def eval_groups(data: dict, evaluate: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """Held-out groups with a disjoint centroid half of the treated cells."""
    groups = []
    keys = np.stack([data["donor"], data["cell_type"]], axis=1)
    for donor, cell_type in np.unique(keys, axis=0):
        member = evaluate & (keys[:, 0] == donor) & (keys[:, 1] == cell_type)
        ctrl = np.flatnonzero(member & (data["condition"] == 0))
        stim = np.flatnonzero(member & (data["condition"] == 1))
        if ctrl.size < MIN_EVAL or stim.size < 2 * MIN_EVAL:
            continue
        shuffled = rng.permutation(stim)
        half = shuffled.size // 2
        groups.append(
            {
                "donor": int(donor),
                "cell_type": int(cell_type),
                "ctrl": ctrl,
                "stim_ref": shuffled[:half],
                "stim_obs": shuffled[half:],
            }
        )
    return groups


# --------------------------------------------------------------------------
# methods


def method_m0(train: dict, groups: list[dict], x: np.ndarray, **_) -> dict:
    """Predict the reference unchanged (the no-response baseline)."""
    predictions = {}
    for group in groups:
        predictions[(group["donor"], group["cell_type"])] = {
            "pred": x[group["ctrl"]].mean(axis=0),
            "kind": "predictive",
        }
    return {"predictions": predictions, "uncertainty": None}


def method_cinemaot(train: dict, groups: list[dict], x: np.ndarray, data: dict, **_) -> dict:
    """CINEMA-OT (weighted) effect per cell type, fit on the fit cells only."""
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    from cinemaot import cinemaot as c

    predictions = {}
    for cell_type in np.unique([group["cell_type"] for group in groups]):
        fit = train["fit"] & (data["cell_type"] == cell_type)
        ref = fit & (data["condition"] == 0)
        expr = fit & (data["condition"] == 1)
        if ref.sum() < MIN_EVAL or expr.sum() < MIN_EVAL:
            continue
        subset = np.flatnonzero(ref | expr)
        adata = ad.AnnData(
            X=x[subset],
            obs=pd.DataFrame(
                {
                    "treatment": np.where(data["condition"][subset] == 0, "ctrl", "stim"),
                    "donor": data["donor"][subset].astype(str),
                },
                index=[str(i) for i in subset],
            ),
        )
        sc.pp.pca(adata, n_comps=20, svd_solver="arpack")
        try:
            _, _, te2, _ = c.cinemaot_weighted(
                adata, "treatment", "ctrl", "stim", resolution=0.5
            )
        except Exception as error:  # noqa: BLE001 - recorded, not hidden
            predictions[("cinemaot", int(cell_type))] = {"error": repr(error)}
            continue
        # te2 = control - transported treated, so the estimated effect is -te2.
        effect = -np.asarray(te2.X).mean(axis=0)
        for group in groups:
            if group["cell_type"] != cell_type:
                continue
            predictions[(group["donor"], group["cell_type"])] = {
                "pred": x[group["ctrl"]].mean(axis=0) + effect,
                "kind": "effect",
            }
    return {"predictions": predictions, "uncertainty": None}


def method_dspin(train: dict, groups: list[dict], x: np.ndarray, data: dict, **_) -> dict:
    """D-SPIN program-level network, responses per cell type."""
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    from dspin.dspin import DSPIN

    predictions = {}
    fit = train["fit"]
    subset = np.flatnonzero(fit)
    sample_ids, is_control = condition_samples(
        data["donor"][subset], data["cell_type"][subset], data["condition"][subset]
    )
    adata = ad.AnnData(
        X=x[subset],
        obs=pd.DataFrame(
            {
                "sample_id": sample_ids,
                "batch": [str(d) for d in data["donor"][subset]],
                "if_control": [is_control[str(s)] for s in sample_ids],
            },
            index=[str(i) for i in subset],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(x.shape[1])]),
    )
    sc.pp.neighbors(adata, n_neighbors=15, use_rep=None)
    sc.tl.leiden(adata, resolution=1.0, key_added="leiden", flavor="igraph", n_iterations=2)
    save_path = ROOT / "data" / "processed" / "dspin_fit"
    save_path.mkdir(parents=True, exist_ok=True)
    model = DSPIN(adata, str(save_path) + "/", num_spin=20)
    model.gene_program_discovery(num_repeat=3, seed=SEED, cluster_key="leiden")
    model.network_inference(sample_id_key="sample_id", method="pseudo_likelihood")
    model.response_relative_to_control(
        sample_id_key="sample_id", if_control_key="if_control", batch_key="batch"
    )
    sample_names = [str(s) for s in model.sample_list]
    responses = np.asarray(model.relative_responses)
    components = np.asarray(model._onmf_summary.components_)
    for group in groups:
        key = f"{group['donor']}:{group['cell_type']}:1"
        if key not in sample_names:
            continue
        # D-SPIN's native response is program-space; map it to gene space
        # with its own oNMF component matrix (a bridged observable).
        response = responses[:, sample_names.index(key)] @ components
        predictions[(group["donor"], group["cell_type"])] = {
            "pred": x[group["ctrl"]].mean(axis=0) + response,
            "kind": "effect",
        }
    return {"predictions": predictions, "uncertainty": None}


def method_cellot(train: dict, groups: list[dict], x: np.ndarray, data: dict, **_) -> dict:
    """CellOT: a neural OT map control -> treated, fit on the fit cells."""
    import torch
    from ml_collections import ConfigDict
    from cellot.models.cellot import (
        compute_loss_f,
        compute_loss_g,
        load_cellot_model,
    )

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    fit = np.flatnonzero(train["fit"])
    ctrl = fit[data["condition"][fit] == 0]
    stim = fit[data["condition"][fit] == 1]
    ctrl = rng.choice(ctrl, size=min(ctrl.size, MAX_TRAIN_CELLS), replace=False)
    stim = rng.choice(stim, size=min(stim.size, MAX_TRAIN_CELLS), replace=False)
    source = torch.tensor(x[ctrl], dtype=torch.float32)
    target = torch.tensor(x[stim], dtype=torch.float32)

    config = ConfigDict(
        {
            "model": {
                "name": "cellot",
                "input_dim": x.shape[1],
                "hidden_units": [64, 64, 64],
                "softplus_W_kernels": False,
                "g": {"fnorm_penalty": 1},
                "kernel_init_fxn": {"name": "uniform", "b": 0.1},
            },
            "optim": {
                "optimizer": "Adam",
                "lr": 1e-3,
                "beta1": 0.5,
                "beta2": 0.9,
                "weight_decay": 0,
                "g": {"lr": 1e-3},
                "f": {"lr": 1e-3},
            },
        }
    )
    (f, g), opts = load_cellot_model(config)
    n_iters, n_inner = 1500, 5
    batch = min(256, source.shape[0], target.shape[0])
    for _ in range(n_iters):
        index = torch.randint(0, source.shape[0], (batch,))
        src = source[index].requires_grad_(True)
        tgt = target[torch.randint(0, target.shape[0], (batch,))]
        for _ in range(n_inner):
            opts.g.zero_grad()
            loss_g = compute_loss_g(f, g, src).mean()
            loss_g.backward()
            opts.g.step()
        src = source[torch.randint(0, source.shape[0], (batch,))].requires_grad_(True)
        opts.f.zero_grad()
        loss_f = compute_loss_f(f, g, src, tgt).mean()
        loss_f.backward()
        opts.f.step()
        f.clamp_w()

    predictions = {}
    for group in groups:
        cells = torch.tensor(x[group["ctrl"]], dtype=torch.float32).requires_grad_(True)
        # Log-normalised expression is non-negative but the ICNN gradient of
        # the potential is not constrained, so negatives are clipped.
        treated = g.transport(cells).detach().numpy().clip(min=0.0)
        predictions[(group["donor"], group["cell_type"])] = {
            "pred": treated.mean(axis=0),
            "kind": "predictive",
        }
    return {"predictions": predictions, "uncertainty": None}


def method_cellcap(train: dict, groups: list[dict], x: np.ndarray, data: dict, **_) -> dict:
    """CellCap: variational perturbation-response model, fit on the fit cells."""
    import anndata as ad
    import torch
    from cellcap.scvi_module import CellCap

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    fit = np.flatnonzero(train["fit"])
    if fit.size > 4000:
        fit = rng.choice(fit, size=4000, replace=False)
    counts = data["counts"][:, data["hvg"]][fit].astype(np.float32)
    n_donor = int(data["donor"].max()) + 1
    adata = ad.AnnData(X=counts.copy())
    adata.layers["counts"] = counts.copy()
    adata.obsm["target"] = np.eye(2, dtype=np.float32)[data["condition"][fit]]
    adata.obsm["covar"] = np.eye(n_donor, dtype=np.float32)[data["donor"][fit]]
    CellCap.setup_anndata(adata, layer="counts", target_key="target", covar_key="covar")
    model = CellCap(
        adata,
        n_hidden=128,
        n_latent=20,
        n_layers=2,
        n_drug=2,
        n_prog=5,
        n_covar=n_donor,
    )
    model.setup_training()
    model.train(
        max_epochs=100,
        train_size=0.9,
        batch_size=256,
        use_gpu=False,
        early_stopping=False,
        plan_kwargs={"lr_scheduler_metric": "elbo_train"},
    )

    predictions = {}
    for group in groups:
        ctrl = group["ctrl"]
        if ctrl.size > 200:
            ctrl = rng.choice(ctrl, size=200, replace=False)
        cell_counts = data["counts"][:, data["hvg"]][ctrl].astype(np.float32)
        library = np.asarray(cell_counts.sum(axis=1)).ravel()
        library[library == 0] = 1.0
        tensors = {
            "x": torch.tensor(cell_counts.toarray() if scipy.sparse.issparse(cell_counts) else cell_counts),
            "p": torch.tensor(np.eye(2, dtype=np.float32)[np.ones(ctrl.size, dtype=int)]),
            "covar": torch.tensor(np.eye(n_donor, dtype=np.float32)[data["donor"][ctrl]]),
        }
        with torch.no_grad():
            inference = model.module.inference(**tensors)
            generative = model.module.generative(
                z_basal=inference["z_basal"],
                delta_z=inference["delta_z"],
                delta_z_covar=inference["delta_z_covar"],
                library=inference["library"],
            )
            mean_counts = generative["px"].mean.numpy()
        # Bridge from CellCap's count scale to the shared log-normalised
        # observable: same library size, 10k target, log1p.
        predicted = np.log1p(mean_counts / library[:, None] * 1e4)
        predictions[(group["donor"], group["cell_type"])] = {
            "pred": predicted.mean(axis=0),
            "kind": "predictive",
        }
    return {"predictions": predictions, "uncertainty": None}


METHODS = {
    "m0": method_m0,
    "cinemaot": method_cinemaot,
    "dspin": method_dspin,
    "cellot": method_cellot,
    "cellcap": method_cellcap,
}


# --------------------------------------------------------------------------
# scoring


def score_method(predictions: dict, groups: list[dict], x: np.ndarray) -> dict:
    records, missing = [], 0
    for group in groups:
        key = (group["donor"], group["cell_type"])
        entry = predictions.get(key)
        if entry is None or "error" in entry:
            missing += 1
            continue
        predicted = entry["pred"]
        observed = x[group["stim_obs"]].mean(axis=0)
        ref_control = x[group["ctrl"]].mean(axis=0)
        ref_centroid = x[group["stim_ref"]].mean(axis=0)
        record = {
            "donor": key[0],
            "cell_type": key[1],
            "kind": entry["kind"],
            "control_reference": evaluate_prediction(predicted, observed, ref_control),
            "centroid_reference": evaluate_prediction(predicted, observed, ref_centroid),
        }
        records.append(record)
    return {"groups": records, "n_groups": len(records), "n_missing": missing}


def summarise(records: list[dict], view: str, metric: str) -> dict:
    values = [r[view][metric] for r in records if not np.isnan(r[view][metric])]
    if not values:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values)),
        "median": float(np.median(values)),
        "n": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["m0"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--holdout", type=float, default=HOLDOUT)
    parser.add_argument("--hvg", type=int, default=N_HVG)
    args = parser.parse_args()

    data = load_kang(args.data)
    log_counts = sparse_log_normalise(data["counts"])
    split = stratified_split(stratum_labels(data), fraction=args.holdout, seed=args.seed)
    hvg = select_hvg(log_counts[np.flatnonzero(split.fit)], args.hvg)
    x = dense_cells(log_counts[:, hvg], np.arange(log_counts.shape[0]))
    rng = np.random.default_rng(args.seed)
    groups = eval_groups(data, split.evaluate, rng)
    data["hvg"] = hvg
    train = {"fit": split.fit}

    run = {
        "dataset": {
            "name": "Kang PBMC IFNB (GSE96583)",
            "cells": int(data["counts"].shape[0]),
            "genes_total": int(data["counts"].shape[1]),
            "genes_used": int(hvg.size),
            "hvg_selection": "top variance of log-normalised fit cells",
            "split": {
                "fraction_held_out": args.holdout,
                "seed": args.seed,
                "stratified_by": "donor | cell type | condition",
                "fit_cells": int(split.fit.sum()),
                "held_out_cells": int(split.evaluate.sum()),
            },
            "groups": len(groups),
            "min_eval_cells": MIN_EVAL,
        },
        "methods": {},
    }
    for name in args.methods:
        started = time.time()
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        try:
            output = METHODS[name](train, groups, x, data=data)
            record = {
                "status": "ran",
                "predictions": len(output["predictions"]),
                "uncertainty": output["uncertainty"],
                "seconds": round(time.time() - started, 2),
                "peak_rss_mb": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                ),
                "maxrss_delta_mb": round(
                    (
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        - before
                    )
                    / 1024,
                    1,
                ),
            }
            record["scores"] = score_method(output["predictions"], groups, x)
            for view in ["control_reference", "centroid_reference"]:
                for metric in ["rmse", "corr", "shift_rmse", "shift_corr", "shift_spearman", "sign_agreement"]:
                    key = f"{view}_{metric}"
                    record[key] = summarise(record["scores"]["groups"], view, metric)
        except Exception as error:  # noqa: BLE001 - a failed method is a result
            record = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
                "seconds": round(time.time() - started, 2),
            }
        run["methods"][name] = record

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        previous = json.loads(args.out.read_text())
        previous["methods"].update(run["methods"])
        run = previous
    args.out.write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps({k: v.get("status") for k, v in run["methods"].items()}, indent=2))


if __name__ == "__main__":
    main()
