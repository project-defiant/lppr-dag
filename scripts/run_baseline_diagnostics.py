#!/usr/bin/env python
"""Run the baseline-programme Bayesian workflow gate and record the results.

The seven steps come from :mod:`lppr_dag.workflow`. This script executes the
ones that are feasible in a single session on the prepared Kang control cells
(prior predictive, fake-data recovery, PPC per cell type and donor, sampler
diagnostics, a small SBC harness and a prior-sensitivity comparison) and
writes ``docs/bayesian-workflow.json``.

Usage:
    uv run python scripts/run_baseline_diagnostics.py [--sbc-sims 4]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lppr_dag import HAS_CORE
from lppr_dag.data import load_controls, select_panel
from lppr_dag.diagnostics import (
    best_match_cosine,
    ess,
    posterior_predictive_check,
    rhat,
)
from lppr_dag.reference import (
    ControlData,
    Prior,
    dim,
    expand_eps0,
    expand_gamma,
    expand_sum_zero,
    pack,
    predictive_mean,
    sample_prior_params,
    simulate_counts,
)

ROOT = Path(__file__).resolve().parents[1]


def load_panel(n_genes: int, max_cells: int, k: int, seed: int) -> ControlData:
    controls = load_controls(ROOT / "data/processed/kang_controls.npz")
    return select_panel(
        controls, n_genes=n_genes, max_cells_per_group=max_cells, k=k, seed=seed
    )


def build_model(panel: ControlData, **prior_kwargs):
    from lppr_dag import BaselineModel

    return BaselineModel(
        np.ascontiguousarray(panel.counts),
        np.ascontiguousarray(panel.size_factors),
        np.ascontiguousarray(panel.donor),
        np.ascontiguousarray(panel.cell_type),
        panel.n_cell_type,
        panel.k,
        batch=np.ascontiguousarray(panel.batch) if panel.b else None,
        **prior_kwargs,
    )


def run_chains(
    model,
    n_chains: int,
    draws: int,
    warmup: int,
    seed: int,
    maxdepth: int = 8,
    target_accept: float = 0.95,
) -> list[dict[str, np.ndarray]]:
    """Run independent NUTS chains and return their draw dictionaries."""
    runs = []
    for chain in range(n_chains):
        run = model.sample(
            draws=draws,
            warmup=warmup,
            seed=seed + chain,
            maxdepth=maxdepth,
            target_accept=target_accept,
        )
        print(
            f"  chain {chain + 1}/{n_chains}: {run['divergences']} divergences, "
            f"step size {run['step_size']:.4f}",
            flush=True,
        )
        runs.append(run)
    return runs


def pooled(runs: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
    return np.concatenate([run[key] for run in runs], axis=0)


def _double_centre(matrix: np.ndarray) -> np.ndarray:
    """Remove the row and column means: the identifiable gamma interaction."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return (
        matrix
        - matrix.mean(axis=0, keepdims=True)
        - matrix.mean(axis=1, keepdims=True)
        + matrix.mean()
    )


def _canonical_summary(run: dict[str, np.ndarray], panel: ControlData, nd: int) -> np.ndarray:
    """Permutation-invariant summary of one chain.

    Mixture labels are exchangeable, so R-hat on raw H0 entries would compare
    different label assignments. Programmes of every draw are sorted by their
    mean loading before the summary is built.
    """
    h0 = run["h0"][:nd].reshape(nd, panel.k, panel.g)
    gamma = run["gamma"][:nd].reshape(nd, panel.k, panel.t)
    rows = []
    for draw in range(nd):
        order = np.argsort(h0[draw].mean(axis=1))
        rows.append(
            np.concatenate(
                [
                    h0[draw][order].ravel(),
                    _double_centre(gamma[draw][order]).ravel(),
                    [run["phi"][draw]],
                ]
            )
        )
    return np.array(rows)


def canonical_chains(runs: list[dict[str, np.ndarray]], panel: ControlData) -> np.ndarray:
    nd = min(run["h0"].shape[0] for run in runs)
    return np.stack([_canonical_summary(run, panel, nd) for run in runs])


def _summary(chains: np.ndarray, name: str, width: int) -> dict:
    rhat_values = rhat(chains)
    ess_values = ess(chains.reshape(-1, chains.shape[2]))
    return {
        "block": name,
        "n_params": width,
        "rhat_median": float(np.nanmedian(rhat_values)),
        "rhat_max": float(np.nanmax(rhat_values)),
        "rhat_above_1_01": int(np.sum(rhat_values > 1.01)),
        "ess_median": float(np.median(ess_values)),
        "ess_min": float(np.min(ess_values)),
        "ess_below_400": int(np.sum(ess_values < 400)),
    }


def block_diagnostics(runs: list[dict[str, np.ndarray]], panel: ControlData) -> list[dict]:
    """R-hat / ESS per parameter block, with label-invariant summaries.

    Programme labels are exchangeable, so H0 rows, U rows and gamma rows are
    sorted within every draw before the summary.
    """
    nd = min(run["h0"].shape[0] for run in runs)
    k, g, t, n = panel.k, panel.g, panel.t, panel.n

    h0 = np.stack([run["h0"].reshape(nd, k, g) for run in runs])
    order = np.argsort(h0.mean(axis=3), axis=2)
    h0 = np.stack(
        [[h0[c, d][order[c, d]] for d in range(nd)] for c in range(len(runs))]
    ).reshape(len(runs), nd, k * g)

    u = np.stack([run["u"].reshape(nd, n, k) for run in runs])
    u = np.sort(u, axis=3)[:, :, :, ::-1].reshape(len(runs), nd, n * k)

    gamma = np.stack([run["gamma"].reshape(nd, k, t) for run in runs])
    gamma = (
        gamma - gamma.mean(axis=3, keepdims=True) - gamma.mean(axis=2, keepdims=True)
        + gamma.mean()
    )
    order = np.argsort(np.linalg.norm(gamma, axis=3), axis=2)
    gamma = np.stack(
        [[gamma[c, d][order[c, d]] for d in range(nd)] for c in range(len(runs))]
    ).reshape(len(runs), nd, k * t)

    phi = np.stack([run["phi"] for run in runs])[:, :, None]
    return [
        _summary(h0, "H0", k * g),
        _summary(u, "U", n * k),
        _summary(gamma, "gamma", k * t),
        _summary(phi, "phi", 1),
    ]


def h0_mean(runs: list[dict[str, np.ndarray]], panel: ControlData) -> np.ndarray:
    draws = pooled(runs, "h0")
    return draws.reshape(draws.shape[0], panel.k, panel.g).mean(axis=0)


def gamma_mean(runs: list[dict[str, np.ndarray]], panel: ControlData) -> np.ndarray:
    draws = pooled(runs, "gamma")
    return draws.reshape(draws.shape[0], panel.k, panel.t).mean(axis=0)


def ppc(panel: ControlData, runs: list[dict[str, np.ndarray]]) -> dict:
    nd = pooled(runs, "h0").shape[0]
    h0 = pooled(runs, "h0").reshape(nd, panel.k, panel.g)
    u = pooled(runs, "u").reshape(nd, panel.n, panel.k)
    mean = np.einsum("dnk,dkg->dng", u, h0) * panel.size_factors[None, :, None]
    phi = pooled(runs, "phi")
    by_cell_type = posterior_predictive_check(
        panel.counts,
        mean,
        phi,
        panel.cell_type,
        group_names=[f"type{level}" for level in range(panel.n_cell_type)],
        seed=0,
    )
    by_donor = posterior_predictive_check(
        panel.counts,
        mean,
        phi,
        panel.donor,
        group_names=[f"donor{level}" for level in np.unique(panel.donor)],
        seed=1,
    )

    def summarise(results):
        return [
            {
                "group": r.group,
                "statistic": r.statistic,
                "observed": r.observed,
                "mean_rep": r.mean_rep,
                "p_value": r.p_value,
            }
            for r in results
        ]

    return {"cell_type": summarise(by_cell_type), "donor": summarise(by_donor)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-genes", type=int, default=32)
    parser.add_argument("--max-cells", type=int, default=2)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=800)
    parser.add_argument("--sbc-sims", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0, help="first chain seed")
    parser.add_argument("--maxdepth", type=int, default=8)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "docs/bayesian-workflow.json"
    )
    args = parser.parse_args()

    if not HAS_CORE:
        raise SystemExit(
            "the Rust extension is required for the workflow run: "
            "run `maturin develop` first"
        )
    panel = load_panel(args.n_genes, args.max_cells, args.k, args.seed)
    prior = Prior()
    model = build_model(panel)
    result: dict = {
        "settings": {
            "chains": args.chains,
            "draws": args.draws,
            "warmup": args.warmup,
            "maxdepth": args.maxdepth,
            "target_accept": args.target_accept,
            "seed": args.seed,
        },
        "panel": {
            "n_cells": panel.n,
            "n_genes": panel.g,
            "n_programmes": panel.k,
            "n_cell_types": panel.t,
            "n_donors": int(np.unique(panel.donor).size),
            "n_batch": panel.b,
            "dim": model.dim(),
        },
    }
    print("panel:", result["panel"], flush=True)

    # 1. Prior predictive: counts implied by the prior.
    prior_means = []
    for i in range(20):
        params = sample_prior_params(panel, prior, seed=args.seed + i)
        prior_means.append(predictive_mean(params, panel).mean())
    result["prior_predictive"] = {
        "mean_count": {
            "min": float(np.min(prior_means)),
            "median": float(np.median(prior_means)),
            "max": float(np.max(prior_means)),
        }
    }

    # 2. Fake data recovery of planted H0 and gamma.
    rng = np.random.default_rng(args.seed)
    planted = {
        "gamma": rng.normal(0.0, 1.0, (panel.k - 1, panel.t - 1)),
        "zeta": np.zeros((panel.k, panel.b)),
        "mu0": np.zeros(panel.k - 1),
        "phi0": np.zeros(panel.k - 1),
        "psi0": np.zeros((panel.k, panel.a)),
        "eps0": rng.normal(0.0, 0.4, (panel.k - 1, panel.g)),
        "log_phi": np.array(np.log(8.0)),
    }
    # U must come from the model's own prior given the planted effects,
    # otherwise the planted U and gamma disagree and a "recovery" failure
    # would only reflect that inconsistency.
    v = (
        expand_sum_zero(planted["mu0"], panel.k)[None, :]
        + expand_gamma(planted["gamma"], panel.k, panel.t)[:, panel.cell_type].T
    )
    m0 = np.exp(v - v.max(axis=1, keepdims=True))
    m0 /= m0.sum(axis=1, keepdims=True)
    u = np.array(
        [rng.dirichlet(np.clip(prior.alpha0 * row, 1e-8, None)) for row in m0]
    )
    u = np.clip(u, 1e-12, None)
    planted["u_free"] = np.log(u[:, : panel.k - 1]) - np.log(u[:, panel.k - 1 :])
    for prog in range(panel.k - 1):
        planted["eps0"][prog, prog * (panel.g // panel.k) : (prog + 1) * (panel.g // panel.k)] += 2.0
    counts = simulate_counts(planted, panel, seed=args.seed)
    fake_panel = ControlData(
        counts=counts,
        size_factors=panel.size_factors,
        cell_type=panel.cell_type,
        n_cell_type=panel.n_cell_type,
        k=panel.k,
        donor=panel.donor,
        batch=panel.batch,
        annotations=None,
    )
    fake_model = build_model(fake_panel)
    print("fake-data chains:", flush=True)
    fake_runs = run_chains(
        fake_model,
        min(2, args.chains),
        args.draws,
        args.warmup,
        args.seed,
        args.maxdepth,
        args.target_accept,
    )
    fake_h0 = h0_mean(fake_runs, panel)
    planted_eta = expand_sum_zero(planted["phi0"], panel.k)[:, None] + expand_eps0(
        planted["eps0"], panel.k
    )
    planted_h0 = np.exp(planted_eta - planted_eta.max(axis=0))
    planted_h0 /= planted_h0.sum(axis=0)
    h0_score, h0_perm = best_match_cosine(fake_h0, planted_h0)
    gamma_score, gamma_perm = best_match_cosine(
        _double_centre(gamma_mean(fake_runs, panel)),
        expand_gamma(planted["gamma"], panel.k, panel.t),
    )
    result["fake_data"] = {
        "h0_cosine": h0_score,
        "h0_permutation": list(h0_perm),
        "gamma_contrast_cosine": gamma_score,
        "gamma_permutation": list(gamma_perm),
    }
    print("fake data:", result["fake_data"], flush=True)

    # 4. PPC per cell type and donor on the real panel.
    print("main chains:", flush=True)
    main_runs = run_chains(
        model,
        args.chains,
        args.draws,
        args.warmup,
        args.seed,
        args.maxdepth,
        args.target_accept,
    )
    result["ppc"] = ppc(panel, main_runs)

    # 5. Diagnostics: divergences and split R-hat / ESS over the chains.
    chains = canonical_chains(main_runs, panel)
    rhat_values = rhat(chains)
    ess_values = ess(chains.reshape(-1, chains.shape[2]))
    result["diagnostics"] = {
        "divergences": [int(run["divergences"]) for run in main_runs],
        "step_size": [float(run["step_size"]) for run in main_runs],
        "blocks": block_diagnostics(main_runs, panel),
        "combined": {
            "rhat_max": float(np.nanmax(rhat_values)),
            "rhat_median": float(np.nanmedian(rhat_values)),
            "rhat_above_1_01": int(np.sum(rhat_values > 1.01)),
            "ess_min": float(np.min(ess_values)),
            "ess_median": float(np.median(ess_values)),
            "ess_below_400": int(np.sum(ess_values < 400)),
            "n_params_checked": int(chains.shape[2]),
        },
    }
    print("diagnostics:", result["diagnostics"], flush=True)

    # 3. SBC harness: rank of a scalar summary among posterior draws.
    if args.sbc_sims > 0:
        ranks = []
        for sim in range(args.sbc_sims):
            truth = sample_prior_params(panel, prior, seed=200 + sim)
            sim_counts = simulate_counts(truth, panel, seed=200 + sim)
            sim_panel = ControlData(
                counts=sim_counts,
                size_factors=panel.size_factors,
                cell_type=panel.cell_type,
                n_cell_type=panel.n_cell_type,
                k=panel.k,
                donor=panel.donor,
                batch=panel.batch,
                annotations=None,
            )
            sim_model = build_model(sim_panel)
            sim_runs = run_chains(sim_model, 1, 100, 100, sim, 6, 0.99)
            truth_phi = float(np.exp(truth["log_phi"]))
            ranks.append(int(np.sum(pooled(sim_runs, "phi") < truth_phi)))
        result["sbc"] = {
            "simulations": args.sbc_sims,
            "posterior_draws": 100,
            "phi_ranks": ranks,
            "caveat": "ranks from a handful of simulations cannot establish calibration",
        }
    else:
        result["sbc"] = {"simulations": 0, "note": "run with --sbc-sims to record ranks"}

    # 7. Prior sensitivity: slab scale 0.5 vs 1.5.
    sensitive = build_model(panel, eps0_slab=1.5)
    print("prior-sensitivity chains:", flush=True)
    sensitive_runs = run_chains(
        sensitive,
        min(2, args.chains),
        args.draws,
        args.warmup,
        args.seed,
        args.maxdepth,
        args.target_accept,
    )
    score, _ = best_match_cosine(h0_mean(main_runs, panel), h0_mean(sensitive_runs, panel))
    result["prior_sensitivity"] = {
        "slab_scales": [0.5, 1.5],
        "h0_cosine": score,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
