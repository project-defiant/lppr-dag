#!/usr/bin/env python
"""Calibration round for the level-1 baseline programme model.

Runs the four calibration experiments the Bayesian-workflow gate requires and
writes their record to ``docs/calibration.json``:

1. **Powered SBC** - truths from the model's own prior, NUTS posteriors on the
   simulated counts, per-parameter ranks and chi-square uniformity p-values.
2. **Interval coverage** - empirical coverage of central 50/80/95% intervals
   on a held-out design (different size, programmes and cell types).
3. **Per-parameter diagnostics** - four independent chains on the prepared
   Kang control panel with rank-normalised split R-hat, bulk and tail ESS and
   divergences for every parameter block.
4. **PPC per data block** - composition ILR mean and dispersion, zero fraction
   and activity, with two-sided posterior predictive p-values.

The SBC and coverage fits are embarrassingly parallel and run in a process
pool. ``docs/bayesian-workflow.md`` records the outcome.

Usage:
    uv run python scripts/run_calibration.py --only sbc --sbc-sims 400
    uv run python scripts/run_calibration.py --only all
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lppr_dag import HAS_CORE
from lppr_dag.data import load_controls, select_panel
from lppr_dag.diagnostics import ess_bulk, ess_tail, rhat_rank
from lppr_dag.reference import ControlData
from lppr_dag.sbc import (
    chi_square_uniformity,
    ilr,
    match_programme_labels,
    pack_constrained,
    permute_programmes,
    rank_statistic,
)

ROOT = Path(__file__).resolve().parents[1]
DRAW_KEYS = ("h0", "u", "gamma", "zeta", "mu0", "phi0", "psi0", "eps0", "phi")
COVERAGE_LEVELS = (0.5, 0.8, 0.95)


def _limit_threads() -> None:
    """One BLAS thread per worker: the parallelism is across simulations."""
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")


def build_model(
    counts: np.ndarray,
    size_factors: np.ndarray,
    donor: np.ndarray,
    cell_type: np.ndarray,
    n_cell_type: int,
    k: int,
    batch: np.ndarray | None = None,
):
    from lppr_dag import BaselineModel

    return BaselineModel(
        np.ascontiguousarray(counts, dtype=np.float64),
        np.ascontiguousarray(size_factors, dtype=np.float64),
        np.ascontiguousarray(donor, dtype=np.int64),
        np.ascontiguousarray(cell_type, dtype=np.int64),
        int(n_cell_type),
        int(k),
        batch=np.ascontiguousarray(batch, dtype=np.float64) if batch is not None and np.asarray(batch).size else None,
    )


def design_arrays(design: dict, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Template counts, size factors, cell types and batch for one design."""
    rng = np.random.default_rng(seed)
    n, g, t, b = design["n"], design["g"], design["t"], design["b"]
    counts = np.zeros((n, g))
    size_factors = np.ones(n)
    cell_type = np.arange(n) % t
    batch = rng.normal(0.0, 0.5, (n, b)) if b else None
    return counts, size_factors, cell_type, batch


def draw_dict(run: dict, index: int, n: int, g: int, k: int, t: int, b: int, a: int) -> dict:
    """One posterior draw of a sampler run as a constrained parameter dict."""
    return {
        "h0": run["h0"][index].reshape(k, g),
        "u": run["u"][index].reshape(n, k),
        "gamma": run["gamma"][index].reshape(k, t),
        "zeta": run["zeta"][index].reshape(k, b),
        "mu0": run["mu0"][index],
        "phi0": run["phi0"][index],
        "psi0": run["psi0"][index].reshape(k, a),
        "eps0": run["eps0"][index].reshape(k, g),
        "phi": float(run["phi"][index]),
    }


def parameter_names(design: dict, n_batch: int = 0, n_terms: int = 0) -> list[str]:
    """Names of the unconstrained coordinates, in ``pack_constrained`` order."""
    n, g, k, t = design["n"], design["g"], design["k"], design["t"]
    names: list[str] = []
    names += [f"u_free[{c},{j}]" for c in range(n) for j in range(k - 1)]
    names += [f"gamma[{j},{ct}]" for j in range(k - 1) for ct in range(t - 1)]
    names += [f"zeta[{j},{q}]" for j in range(k) for q in range(n_batch)]
    names += [f"mu0[{j}]" for j in range(k - 1)]
    names += [f"phi0[{j}]" for j in range(k - 1)]
    names += [f"psi0[{j},{q}]" for j in range(k) for q in range(n_terms)]
    names += [f"eps0[{j},{gene}]" for j in range(k - 1) for gene in range(g)]
    names += ["log_phi"]
    return names


def block_of(name: str) -> str:
    return name.split("[")[0]


def _sbc_worker(task: dict) -> dict:
    """One SBC simulation: prior truth, simulate, fit, rank and coverage."""
    _limit_threads()
    design = task["design"]
    seed = task["seed"]
    n, g, k, t = design["n"], design["g"], design["k"], design["t"]
    counts, size_factors, cell_type, batch = design_arrays(design, seed)
    donor = np.zeros(n, dtype=np.int64)
    try:
        template = build_model(counts, size_factors, donor, cell_type, t, k, batch)
        truth = template.sample_prior(seed)
        theta_truth = pack_constrained(truth)
        sim_counts = template.simulate_counts(theta_truth, seed + 1)
        model = build_model(sim_counts, size_factors, donor, cell_type, t, k, batch)
        draws = []
        divergences = []
        for chain in range(task["chains"]):
            run = model.sample(
                draws=task["draws"],
                warmup=task["warmup"],
                seed=seed * 100 + chain,
                maxdepth=task["maxdepth"],
                target_accept=task["target_accept"],
            )
            divergences.append(int(run["divergences"]))
            for index in range(int(run["phi"].size)):
                draw = draw_dict(run, index, n, g, k, t, design["b"], 0)
                permutation = match_programme_labels(draw, truth)
                draw = permute_programmes(draw, permutation)
                draws.append(
                    np.concatenate(
                        [pack_constrained(draw), np.asarray(draw["h0"]).ravel()]
                    )
                )
        draws = np.asarray(draws)
        target = np.concatenate([theta_truth, np.asarray(truth["h0"]).ravel()])
        ranks = [
            rank_statistic(draws[:, j], target[j]) for j in range(draws.shape[1])
        ]
        coverage = {}
        for level in COVERAGE_LEVELS:
            tail = (1.0 - level) / 2.0
            lower = np.quantile(draws, tail, axis=0)
            upper = np.quantile(draws, 1.0 - tail, axis=0)
            coverage[str(level)] = ((lower <= target) & (target <= upper)).tolist()
        return {
            "seed": seed,
            "ranks": ranks,
            "coverage": coverage,
            "divergences": divergences,
        }
    except Exception as error:  # a failed fit is a calibration outcome, not a crash
        return {"seed": seed, "error": f"{type(error).__name__}: {error}"}


def run_parallel(tasks: list[dict], worker, jobs: int) -> list[dict]:
    if jobs <= 1:
        return [worker(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(worker, tasks, chunksize=1))


def summarise_sbc(
    results: list[dict], names: list[str], n_draws_total: int, settings: dict
) -> dict:
    """Per-parameter rank histograms, uniformity p-values and block summary."""
    completed = [result for result in results if "ranks" in result]
    failed = [result for result in results if "error" in result]
    ranks = np.full((len(completed), len(names)), np.nan)
    for row, result in enumerate(completed):
        ranks[row] = result["ranks"]
    parameters = []
    for j, name in enumerate(names):
        column = ranks[:, j]
        histogram, p_value = chi_square_uniformity(column, n_draws_total, n_bins=10)
        parameters.append(
            {
                "name": name,
                "block": block_of(name),
                "p_value": p_value,
                "histogram": histogram.tolist(),
                "median_rank_fraction": float(
                    np.nanmedian(column) / (n_draws_total + 1.0)
                )
                if np.any(np.isfinite(column))
                else float("nan"),
            }
        )
    blocks = []
    for block in sorted({block_of(name) for name in names}):
        entries = [entry for entry in parameters if entry["block"] == block]
        p_values = np.array([entry["p_value"] for entry in entries], dtype=float)
        finite = p_values[np.isfinite(p_values)]
        blocks.append(
            {
                "block": block,
                "n_parameters": len(entries),
                "miscalibrated_at_0.01": int(np.sum(finite < 0.01)),
                "expected_at_0.01": round(0.01 * finite.size, 2),
                "median_p_value": float(np.median(finite)) if finite.size else float("nan"),
            }
        )
    divergences = [sum(result["divergences"]) for result in completed]
    return {
        "settings": settings,
        "simulations_requested": len(results),
        "simulations_completed": len(completed),
        "failures": [result["error"] for result in failed][:10],
        "posterior_draws_per_simulation": n_draws_total,
        "divergences": {
            "total": int(np.sum(divergences)) if divergences else 0,
            "simulations_with_divergences": int(np.sum(np.asarray(divergences) > 0))
            if divergences
            else 0,
            "max_per_simulation": int(np.max(divergences)) if divergences else 0,
        },
        "blocks": blocks,
        "miscalibrated": sorted(
            entry["name"]
            for entry in parameters
            if np.isfinite(entry["p_value"]) and entry["p_value"] < 0.01
        ),
        "parameters": parameters,
    }


def summarise_coverage(
    results: list[dict], names: list[str], settings: dict
) -> dict:
    """Empirical coverage of central intervals per parameter and level."""
    completed = [result for result in results if "coverage" in result]
    summary: dict = {"settings": settings, "simulations": len(completed), "levels": {}}
    for level in COVERAGE_LEVELS:
        key = str(level)
        matrix = np.array(
            [result["coverage"][key] for result in completed], dtype=bool
        )  # sims x parameters
        rates = matrix.mean(axis=0)
        by_block = {}
        for block in sorted({block_of(name) for name in names}):
            mask = np.array([block_of(name) == block for name in names])
            by_block[block] = {
                "n_parameters": int(mask.sum()),
                "mean_coverage": float(np.mean(rates[mask])),
                "min_coverage": float(np.min(rates[mask])),
                "max_coverage": float(np.max(rates[mask])),
                "parameters_outside_5_points": int(
                    np.sum(np.abs(rates[mask] - level) > 0.05)
                ),
            }
        summary["levels"][key] = {
            "nominal": level,
            "mean_coverage": float(np.mean(rates)),
            "blocks": by_block,
            "parameters": [
                {"name": name, "coverage": float(rate)}
                for name, rate in zip(names, rates)
            ],
        }
    return summary


def _chain_worker(task: dict) -> dict:
    """One independent chain on the real panel."""
    _limit_threads()
    panel = task["panel"]
    model = build_model(
        panel["counts"],
        panel["size_factors"],
        panel["donor"],
        panel["cell_type"],
        panel["n_cell_type"],
        panel["k"],
        panel["batch"],
    )
    started = time.time()
    run = model.sample(
        draws=task["draws"],
        warmup=task["warmup"],
        seed=task["seed"],
        maxdepth=task["maxdepth"],
        target_accept=task["target_accept"],
    )
    return {
        "run": run,
        "seconds": time.time() - started,
        "divergences": int(run["divergences"]),
        "step_size": float(run["step_size"]),
    }


def _canonical_permutation(h0: np.ndarray) -> np.ndarray:
    """Order programmes by mean H0 loading; a label-invariant convention."""
    return np.argsort(h0.mean(axis=(0, 2)))


def _invariant_blocks(run: dict, panel: ControlData, nd: int) -> dict[str, np.ndarray]:
    """Per-draw label-invariant summaries of every parameter block.

    Programme labels are exchangeable. Each block is canonicalised inside
    every draw by an ordering that is invariant to relabelling (H0 rows by
    their mean, usage rows sorted, effect rows by their norm), so split R-hat
    compares the same order statistic across chains and cannot be inflated by
    label switching alone.
    """
    k, g, t, b, a, n = panel.k, panel.g, panel.t, panel.b, panel.a, panel.n
    h0 = run["h0"].reshape(nd, k, g)
    order = np.argsort(h0.mean(axis=2), axis=1)
    h0 = np.take_along_axis(h0, order[:, :, None], axis=1)
    u = -np.sort(-run["u"].reshape(nd, n, k), axis=2)
    free_u = np.log(u[:, :, : k - 1]) - np.log(u[:, :, k - 1 :])
    gamma = run["gamma"].reshape(nd, k, t)
    gamma = (
        gamma
        - gamma.mean(axis=2, keepdims=True)
        - gamma.mean(axis=1, keepdims=True)
        + gamma.mean()
    )
    order = np.argsort(np.linalg.norm(gamma, axis=2), axis=1)
    gamma = np.take_along_axis(gamma, order[:, :, None], axis=1)
    mu0 = np.sort(run["mu0"].reshape(nd, k), axis=1)
    phi0 = np.sort(run["phi0"].reshape(nd, k), axis=1)
    eps0 = run["eps0"].reshape(nd, k, g)
    order = np.argsort(np.linalg.norm(eps0, axis=2), axis=1)
    eps0 = np.take_along_axis(eps0, order[:, :, None], axis=1)
    blocks = {
        "H0": h0.reshape(nd, k * g),
        "U": u.reshape(nd, n * k),
        "u_free": free_u.reshape(nd, n * (k - 1)),
        "gamma": gamma.reshape(nd, k * t),
        "mu0": mu0,
        "phi0": phi0,
        "eps0": eps0.reshape(nd, k * g),
        "log_phi": np.log(np.asarray(run["phi"]))[:, None],
    }
    if b:
        zeta = run["zeta"].reshape(nd, k, b)
        order = np.argsort(np.linalg.norm(zeta, axis=2), axis=1)
        blocks["zeta"] = np.take_along_axis(zeta, order[:, :, None], axis=1).reshape(
            nd, k * b
        )
    if a:
        psi0 = run["psi0"].reshape(nd, k, a)
        order = np.argsort(np.linalg.norm(psi0, axis=2), axis=1)
        blocks["psi0"] = np.take_along_axis(
            psi0, order[:, :, None], axis=1
        ).reshape(nd, k * a)
    return blocks


def block_diagnostics(chains: list[dict], panel: ControlData) -> tuple[list[dict], dict]:
    """Rank-normalised R-hat, bulk/tail ESS per block after label alignment."""
    blocks: dict[str, list[np.ndarray]] = {}
    for chain in chains:
        run = chain["run"]
        nd = int(run["phi"].size)
        for name, values in _invariant_blocks(run, panel, nd).items():
            blocks.setdefault(name, []).append(values)
    table = []
    for name, arrays in blocks.items():
        if not arrays or arrays[0].shape[1] == 0:
            continue
        chains_array = np.stack(arrays)  # chains x draws x params
        rhat_values = rhat_rank(chains_array)
        bulk = ess_bulk(chains_array)
        tail = ess_tail(chains_array)
        table.append(
            {
                "block": name,
                "n_parameters": int(rhat_values.size),
                "rhat_median": float(np.nanmedian(rhat_values)),
                "rhat_max": float(np.nanmax(rhat_values)),
                "rhat_above_1.01": int(np.sum(rhat_values > 1.01)),
                "bulk_ess_median": float(np.median(bulk)),
                "bulk_ess_min": float(np.min(bulk)),
                "bulk_ess_below_400": int(np.sum(bulk < 400)),
                "tail_ess_median": float(np.median(tail)),
                "tail_ess_min": float(np.min(tail)),
                "tail_ess_below_400": int(np.sum(tail < 400)),
            }
        )
    divergences = {
        "per_chain": [chain["divergences"] for chain in chains],
        "total": int(sum(chain["divergences"] for chain in chains)),
        "step_size": [chain["step_size"] for chain in chains],
        "seconds": [round(chain["seconds"], 1) for chain in chains],
    }
    return table, divergences


def ppc_blocks(counts: np.ndarray, mean_draws: np.ndarray, phi_draws: np.ndarray, seed: int = 0) -> dict:
    """Posterior predictive checks of the composition, zeros and activity.

    The observed and replicated data are put through the same statistics:
    the ILR coordinates of the per-cell count composition (mean and
    dispersion across cells), the per-gene zero fraction and the per-cell
    number of detected genes. Two-sided Bayesian p-values are reported per
    statistic and summarised per block.
    """
    rng = np.random.default_rng(seed)
    counts = np.asarray(counts, dtype=np.float64)
    n_draws = mean_draws.shape[0]
    pseudocount = 0.5
    observed_composition = ilr(counts + pseudocount)
    observed_zero = np.mean(counts == 0.0, axis=0)
    observed_activity = np.mean(np.sum(counts > 0.0, axis=1))

    def replicate(mean: np.ndarray, phi: float) -> np.ndarray:
        return rng.negative_binomial(phi, phi / (phi + np.maximum(mean, 1e-12)))

    composition_mean = np.empty((n_draws, observed_composition.shape[1]))
    composition_dispersion = np.empty_like(composition_mean)
    zero_fraction = np.empty((n_draws, counts.shape[1]))
    activity = np.empty(n_draws)
    for draw in range(n_draws):
        rep = replicate(mean_draws[draw], float(phi_draws[draw]))
        coordinates = ilr(rep + pseudocount)
        composition_mean[draw] = coordinates.mean(axis=0)
        composition_dispersion[draw] = coordinates.var(axis=0)
        zero_fraction[draw] = np.mean(rep == 0.0, axis=0)
        activity[draw] = np.mean(np.sum(rep > 0.0, axis=1))

    def two_sided(observed: float, replicates: np.ndarray) -> float:
        lower = np.mean(replicates <= observed)
        upper = np.mean(replicates >= observed)
        return float(min(1.0, 2.0 * min(lower, upper)))

    blocks = {
        "composition_ilr_mean": {
            "observed": observed_composition.mean(axis=0).tolist(),
            "p_values": [
                two_sided(observed_composition.mean(axis=0)[j], composition_mean[:, j])
                for j in range(composition_mean.shape[1])
            ],
        },
        "composition_ilr_dispersion": {
            "observed": observed_composition.var(axis=0).tolist(),
            "p_values": [
                two_sided(observed_composition.var(axis=0)[j], composition_dispersion[:, j])
                for j in range(composition_dispersion.shape[1])
            ],
        },
        "zero_fraction": {
            "observed": observed_zero.tolist(),
            "p_values": [
                two_sided(observed_zero[j], zero_fraction[:, j])
                for j in range(zero_fraction.shape[1])
            ],
        },
        "activity": {
            "observed": [float(observed_activity)],
            "p_values": [two_sided(observed_activity, activity)],
        },
    }
    for block in blocks.values():
        p_values = np.asarray(block["p_values"], dtype=float)
        block["n_statistics"] = int(p_values.size)
        block["n_rejected_at_0.05"] = int(np.sum(p_values < 0.05))
        block["median_p_value"] = float(np.median(p_values))
        block["min_p_value"] = float(np.min(p_values))
        block["fails"] = bool(np.min(p_values) < 0.05)
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="all", help="comma separated: sbc,coverage,diagnostics,ppc")
    parser.add_argument("--sbc-sims", type=int, default=400)
    parser.add_argument("--coverage-sims", type=int, default=100)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--draws", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maxdepth", type=int, default=8)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/calibration.json")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only != "all" else {"sbc", "coverage", "diagnostics", "ppc"}

    if not HAS_CORE:
        raise SystemExit("the Rust extension is required: run maturin develop first")
    _limit_threads()
    started = time.time()
    result: dict = {
        "settings": {
            "sbc_sims": args.sbc_sims,
            "coverage_sims": args.coverage_sims,
            "chains": args.chains,
            "draws": args.draws,
            "warmup": args.warmup,
            "maxdepth": args.maxdepth,
            "target_accept": args.target_accept,
            "seed": args.seed,
            "jobs": args.jobs,
        }
    }

    if "sbc" in only:
        design = {"n": 12, "g": 8, "k": 2, "t": 2, "b": 0}
        settings = {
            "design": design,
            "chains": 4,
            "draws": 300,
            "warmup": 500,
            "maxdepth": args.maxdepth,
            "target_accept": 0.9,
            "truth": "prior",
        }
        tasks = [
            {
                "design": design,
                "seed": args.seed * 1000 + sim,
                "chains": settings["chains"],
                "draws": settings["draws"],
                "warmup": settings["warmup"],
                "maxdepth": settings["maxdepth"],
                "target_accept": settings["target_accept"],
            }
            for sim in range(args.sbc_sims)
        ]
        print(f"SBC: {len(tasks)} simulations on {args.jobs} workers", flush=True)
        results = run_parallel(tasks, _sbc_worker, args.jobs)
        names = parameter_names(design) + [
            f"H0[{j},{gene}]" for j in range(design["k"]) for gene in range(design["g"])
        ]
        result["sbc"] = summarise_sbc(
            results, names, settings["chains"] * settings["draws"], settings
        )
        print("SBC:", result["sbc"]["blocks"], flush=True)

    if "coverage" in only:
        design = {"n": 15, "g": 10, "k": 3, "t": 3, "b": 2}
        settings = {
            "design": design,
            "chains": 3,
            "draws": 300,
            "warmup": 500,
            "maxdepth": args.maxdepth,
            "target_accept": 0.9,
            "truth": "prior",
        }
        tasks = [
            {
                "design": design,
                "seed": 500_000 + args.seed * 1000 + sim,
                "chains": settings["chains"],
                "draws": settings["draws"],
                "warmup": settings["warmup"],
                "maxdepth": settings["maxdepth"],
                "target_accept": settings["target_accept"],
            }
            for sim in range(args.coverage_sims)
        ]
        print(f"coverage: {len(tasks)} simulations on {args.jobs} workers", flush=True)
        results = run_parallel(tasks, _sbc_worker, args.jobs)
        names = parameter_names(design, n_batch=design["b"]) + [
            f"H0[{j},{gene}]" for j in range(design["k"]) for gene in range(design["g"])
        ]
        result["coverage"] = summarise_coverage(results, names, settings)
        print(
            "coverage:",
            {level: round(entry["mean_coverage"], 3) for level, entry in result["coverage"]["levels"].items()},
            flush=True,
        )

    diagnostics_table = None
    panel = None
    chains = None
    if "diagnostics" in only or "ppc" in only:
        controls = load_controls(ROOT / "data/processed/kang_controls.npz")
        panel = select_panel(controls, n_genes=32, max_cells_per_group=2, k=3, seed=args.seed)
        panel_payload = {
            "counts": panel.counts,
            "size_factors": panel.size_factors,
            "donor": panel.donor,
            "cell_type": panel.cell_type,
            "n_cell_type": panel.n_cell_type,
            "k": panel.k,
            "batch": panel.batch,
        }
        tasks = [
            {
                "panel": panel_payload,
                "draws": args.draws,
                "warmup": args.warmup,
                "seed": args.seed + chain,
                "maxdepth": args.maxdepth,
                "target_accept": args.target_accept,
            }
            for chain in range(args.chains)
        ]
        print(f"diagnostics: {args.chains} chains x {args.draws} draws", flush=True)
        chains = run_parallel(tasks, _chain_worker, min(args.chains, args.jobs))
        diagnostics_table, divergences = block_diagnostics(chains, panel)
        result["diagnostics"] = {
            "panel": {
                "n_cells": panel.n,
                "n_genes": panel.g,
                "n_programmes": panel.k,
                "n_cell_types": panel.t,
                "n_donors": int(np.unique(panel.donor).size),
                "n_batch": panel.b,
            },
            "settings": {
                "chains": args.chains,
                "draws": args.draws,
                "warmup": args.warmup,
                "maxdepth": args.maxdepth,
                "target_accept": args.target_accept,
            },
            "divergences": divergences,
            "blocks": diagnostics_table,
        }
        print("diagnostics:", diagnostics_table, flush=True)

    if "ppc" in only and chains is not None and panel is not None:
        runs = [chain["run"] for chain in chains]
        nd = min(int(run["phi"].size) for run in runs)
        h0 = np.concatenate([run["h0"].reshape(nd, panel.k, panel.g) for run in runs])
        u = np.concatenate([run["u"].reshape(nd, panel.n, panel.k) for run in runs])
        phi = np.concatenate([run["phi"][:nd] for run in runs])
        mean_draws = panel.size_factors[None, :, None] * np.einsum("dnk,dkg->dng", u, h0)
        result["ppc"] = ppc_blocks(panel.counts, mean_draws, phi, seed=args.seed)
        print(
            "ppc:",
            {
                block: {
                    "fails": entry["fails"],
                    "n_rejected": entry["n_rejected_at_0.05"],
                    "min_p": round(entry["min_p_value"], 4),
                }
                for block, entry in result["ppc"].items()
            },
            flush=True,
        )

    result["elapsed_seconds"] = round(time.time() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out} in {result['elapsed_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
