#!/usr/bin/env python
"""E2 experiments: model structure and identifiability.

Four hypotheses are run on synthetic planted panels through the compiled Rust
extension:

- H1: a hard spike-and-slab mask directly on H0 versus the dense loading;
- H2: the number of programmes k = 4, 6, 8, 10 selected by LOO and stability;
- H3: the annotation-prior scale and a gene-shuffled annotation control;
- H4: cell type as a latent mixture versus the observed labels.

Every configuration is recorded, including the ones that lose. The output is
``results.json`` next to this script; ``report.md`` interprets it.

Usage:
    uv run python experiments/e2-structure/run_e2.py --only h2 --draws 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import planted as P  # noqa: E402
from core import load_core  # noqa: E402
from lppr_dag.loo import pointwise_log_lik, psis_loo  # noqa: E402
from lppr_dag.selection import k_selection_summary  # noqa: E402

RESULTS = HERE / "results.json"


def fit(
    core,
    panel: P.Planted,
    k: int,
    *,
    draws: int,
    warmup: int,
    seed: int,
    maxdepth: int = 6,
    target_accept: float = 0.9,
    **model_kwargs,
):
    """Fit the baseline model at programme count ``k`` and time it."""
    model = core.BaselineModel(
        counts=np.ascontiguousarray(panel.counts),
        size_factors=np.ascontiguousarray(panel.size_factors),
        donor=np.ascontiguousarray(panel.donor, dtype=np.int64),
        cell_type=np.ascontiguousarray(panel.cell_type, dtype=np.int64),
        n_cell_type=panel.n_cell_type,
        k=k,
        **model_kwargs,
    )
    start = time.time()
    run = model.sample(
        draws=draws,
        warmup=warmup,
        seed=seed,
        maxdepth=maxdepth,
        target_accept=target_accept,
    )
    return model, run, time.time() - start


def h0_mean(run: dict, k: int, g: int) -> np.ndarray:
    return np.asarray(run["h0"]).reshape(-1, k, g).mean(axis=0)


def loo_summary(run: dict, panel: P.Planted, k: int) -> dict:
    """PSIS-LOO of the draws with its Pareto-k diagnostics."""
    u = P.draws_matrix(run, "u", (panel.n, k))
    h0 = P.draws_matrix(run, "h0", (k, panel.g))
    phi = np.asarray(run["phi"])
    log_lik = pointwise_log_lik(panel.counts, u, h0, phi, panel.size_factors)
    return psis_loo(log_lik)


def pairwise_stability(matrices: list[np.ndarray]) -> float:
    """Mean pairwise matched row cosine between posterior-mean H0 matrices."""
    scores = []
    for i in range(len(matrices)):
        for j in range(i + 1, len(matrices)):
            score, _ = P.h0_cosine(matrices[i], matrices[j])
            scores.append(score)
    return float(np.mean(scores)) if scores else float("nan")


# --------------------------------------------------------------------------
# H1: hard spike-and-slab mask directly on H0
# --------------------------------------------------------------------------


def _masked_rounds(core, panel: P.Planted, k: int, args, seed: int) -> list[dict]:
    """Alternate NUTS with hard-EM mask updates and record every round."""
    g = panel.g
    model = core.BaselineModel(
        counts=np.ascontiguousarray(panel.counts),
        size_factors=np.ascontiguousarray(panel.size_factors),
        donor=np.ascontiguousarray(panel.donor, dtype=np.int64),
        cell_type=np.ascontiguousarray(panel.cell_type, dtype=np.int64),
        n_cell_type=panel.n_cell_type,
        k=k,
        h0_mask=[True] * (k * g),
    )
    rounds = []
    for round_index in range(args.mask_rounds):
        start = time.time()
        run = model.sample(
            draws=args.draws,
            warmup=args.warmup,
            # Same chain across rounds: the mask changes, not the seed.
            seed=seed,
            maxdepth=args.maxdepth,
            target_accept=args.target_accept,
        )
        secs = time.time() - start
        h0 = h0_mean(run, k, g)
        cosine, _ = P.h0_cosine(h0, panel.h0)
        changed = model.update_h0_mask(np.ascontiguousarray(h0))
        mask = np.asarray(model.h0_mask(), dtype=bool).reshape(k, g)
        # Programme counts can differ (over-specified k): match the mask rows
        # to the planted rows first, and count unmatched mask rows as false
        # positives against the truth.
        order, _ = P.match_rows(h0, panel.h0)
        true_support = panel.h0 > 1.0 / panel.k
        true_positive = false_positive = false_negative = 0
        for prog in range(k):
            if order[prog] < 0:
                false_positive += int(mask[prog].sum())
                continue
            truth = true_support[order[prog]]
            true_positive += int((mask[prog] & truth).sum())
            false_positive += int((mask[prog] & ~truth).sum())
            false_negative += int((~mask[prog] & truth).sum())
        rounds.append(
            {
                "round": round_index,
                "h0_cosine": cosine,
                "support": P.support_f1(h0, panel.h0),
                "loo": loo_summary(run, panel, k),
                "divergences": int(run["divergences"]),
                "seconds": secs,
                "mask_included": int(mask.sum()),
                "mask_fraction": float(mask.mean()),
                "mask_true_positive": true_positive,
                "mask_false_positive": false_positive,
                "mask_false_negative": false_negative,
                "mask_programmes_nonempty": int((mask.sum(axis=1) > 0).sum()),
                "changed": int(changed),
            }
        )
    return rounds


def run_h1(core, args) -> dict:
    panel = P.planted_panel(seed=7, k=6, n_cells=48, n_genes=30, n_types=3)
    k, g = panel.k, panel.g
    out: dict = {
        "panel": {"n": panel.n, "g": g, "k": k, "t": panel.t},
        "protocol": {
            "mask_rounds": args.mask_rounds,
            "seed": "fixed per chain across mask rounds",
            "caveat": "the mask is selected on the same data as the reported LOO",
        },
    }

    dense_rows = []
    for seed in args.seeds:
        _, run, secs = fit(
            core, panel, k, draws=args.draws, warmup=args.warmup, seed=seed
        )
        h0 = h0_mean(run, k, g)
        cosine, _ = P.h0_cosine(h0, panel.h0)
        dense_rows.append(
            {
                "seed": seed,
                "h0_cosine": cosine,
                "support": P.support_f1(h0, panel.h0),
                "loo": loo_summary(run, panel, k),
                "divergences": int(run["divergences"]),
                "seconds": secs,
            }
        )
    out["dense"] = dense_rows

    out["masked"] = [
        {"seed": seed, "rounds": _masked_rounds(core, panel, k, args, seed)}
        for seed in args.seeds
    ]

    # Over-specified k: the mask can only matter if some programmes are
    # genuinely unsupported, which the well-specified fit does not have.
    out["overspecified"] = [
        {
            "k": k_over,
            "seed": args.seeds[0],
            "rounds": _masked_rounds(core, panel, k_over, args, args.seeds[0]),
        }
        for k_over in [10]
    ]
    return out


# --------------------------------------------------------------------------
# H2: number of programmes
# --------------------------------------------------------------------------


def run_h2(core, args) -> dict:
    panel = P.planted_panel(seed=11, k=6, n_cells=48, n_genes=30, n_types=3)
    out: dict = {
        "panel": {"n": panel.n, "g": panel.g, "planted_k": panel.k, "t": panel.t},
        "grid": [],
    }
    for k in args.k_grid:
        rows = []
        h0_means = []
        for seed in args.seeds:
            _, run, secs = fit(
                core, panel, k, draws=args.draws, warmup=args.warmup, seed=seed
            )
            h0 = h0_mean(run, k, panel.g)
            h0_means.append(h0)
            cosine, _ = P.h0_cosine(h0, panel.h0)
            rows.append(
                {
                    "seed": seed,
                    "h0_cosine": cosine,
                    "loo": loo_summary(run, panel, k),
                    "divergences": int(run["divergences"]),
                    "seconds": secs,
                }
            )
        elpd = float(np.mean([row["loo"]["elpd_loo"] for row in rows]))
        pareto = max(row["loo"]["max_pareto_k"] for row in rows)
        out["grid"].append(
            {
                "k": k,
                "runs": rows,
                "mean_elpd_loo": elpd,
                "max_pareto_k": pareto,
                "stability_cosine": pairwise_stability(h0_means),
            }
        )
    out["verdict"] = k_selection_summary(out["grid"])
    return out


# --------------------------------------------------------------------------
# H3: annotation-prior scale and shuffled control
# --------------------------------------------------------------------------


def psi_recovery(run: dict, k: int, a: int, order: np.ndarray, truth: np.ndarray) -> dict:
    psi = np.asarray(run["psi0"]).reshape(-1, k, a).mean(axis=0)
    matched = psi[order]
    true = truth[order]
    cosines = []
    jaccards = []
    for prog in range(k):
        denominator = np.linalg.norm(matched[prog]) * np.linalg.norm(true[prog])
        cosines.append(
            0.0 if denominator == 0 else float(matched[prog] @ true[prog] / denominator)
        )
        n_true = int(np.sum(true[prog] != 0))
        if n_true:
            top = np.argsort(-np.abs(matched[prog]))[:n_true]
            hit = len(set(top) & set(np.flatnonzero(true[prog])))
            jaccards.append(hit / (n_true + n_true - hit))
    return {
        "psi_cosine_mean": float(np.mean(cosines)),
        "term_jaccard_mean": float(np.mean(jaccards)) if jaccards else float("nan"),
    }


def run_h3(core, args) -> dict:
    panel, annotation, psi_true = P.annotation_panel(
        seed=13, k=6, n_cells=48, n_genes=30, n_types=3, n_terms=10
    )
    k, g = panel.k, panel.g
    shuffled = annotation[np.random.default_rng(0).permutation(g)]
    out: dict = {
        "panel": {"n": panel.n, "g": g, "k": k, "t": panel.t, "a": annotation.shape[1]},
        "configs": [],
    }
    configs = [
        ("sd_0.5", annotation, 0.5),
        ("sd_1.0", annotation, 1.0),
        ("sd_2.0", annotation, 2.0),
        ("shuffled_sd_1.0", shuffled, 1.0),
        ("no_annotation", None, 1.0),
    ]
    for name, a_matrix, sd in configs:
        rows = []
        for seed in args.seeds:
            kwargs = {}
            if a_matrix is not None:
                kwargs = {
                    "annotations": np.ascontiguousarray(a_matrix),
                    "annotation_sd": sd,
                }
            _, run, secs = fit(
                core,
                panel,
                k,
                draws=args.draws,
                warmup=args.warmup,
                seed=seed,
                **kwargs,
            )
            h0 = h0_mean(run, k, g)
            cosine, order = P.h0_cosine(h0, panel.h0)
            row = {
                "seed": seed,
                "h0_cosine": cosine,
                "loo": loo_summary(run, panel, k),
                "divergences": int(run["divergences"]),
                "seconds": secs,
            }
            if a_matrix is not None:
                row.update(psi_recovery(run, k, annotation.shape[1], order, psi_true))
            rows.append(row)
        out["configs"].append(
            {
                "name": name,
                "annotation_sd": sd,
                "runs": rows,
                "mean_h0_cosine": float(np.mean([row["h0_cosine"] for row in rows])),
                "mean_elpd_loo": float(
                    np.mean([row["loo"]["elpd_loo"] for row in rows])
                ),
            }
        )
    return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["h1", "h2", "h3", "h4"],
        default=["h1", "h2", "h3", "h4"],
    )
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--maxdepth", type=int, default=6)
    parser.add_argument("--target-accept", type=float, default=0.9)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--mask-rounds", type=int, default=2)
    parser.add_argument("--k-grid", type=int, nargs="+", default=[4, 6, 8, 10])
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    core = load_core()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    results.setdefault("settings", {})
    results["settings"]["+".join(args.only)] = {
        "draws": args.draws,
        "warmup": args.warmup,
        "maxdepth": args.maxdepth,
        "target_accept": args.target_accept,
        "seeds": args.seeds,
    }
    for name in args.only:
        print(f"== {name} ==", flush=True)
        started = time.time()
        if name == "h1":
            results["h1"] = run_h1(core, args)
        elif name == "h2":
            results["h2"] = run_h2(core, args)
        elif name == "h3":
            results["h3"] = run_h3(core, args)
        else:
            from latent_cell_type import run_h4

            results["h4"] = run_h4(core, args, P)
        print(f"== {name} done in {time.time() - started:.1f}s ==", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
