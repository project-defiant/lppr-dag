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


def theta_from_params(params: dict[str, np.ndarray], panel: ControlData) -> np.ndarray:
    theta = pack(params, panel)
    assert theta.size == dim(panel)
    return theta


def planted_params(panel: ControlData, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, g, k, t, b, a = (
        panel.n,
        panel.g,
        panel.k,
        panel.t,
        panel.b,
        panel.a,
    )
    u_free = rng.normal(0.8 * (rng.random((n, k - 1)) > 0.5), 0.3, (n, k - 1))
    eps0 = rng.normal(0.0, 0.4, (k, g))
    for prog in range(k):
        eps0[prog, prog * (g // k) : (prog + 1) * (g // k)] += 2.0
    gamma = rng.normal(0.0, 0.4, (k, t))
    return {
        "u_free": u_free,
        "gamma": gamma,
        "zeta": np.zeros((k, b)),
        "mu0": np.zeros(k),
        "phi0": np.zeros(k),
        "psi0": np.zeros((k, a)),
        "eps0": eps0,
        "log_phi": np.array(np.log(8.0)),
    }


def _double_centre(matrix: np.ndarray) -> np.ndarray:
    """Remove the row and column means: the identifiable gamma interaction."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return (
        matrix
        - matrix.mean(axis=0, keepdims=True)
        - matrix.mean(axis=1, keepdims=True)
        + matrix.mean()
    )


def _canonical_summary(
    draws: dict[str, np.ndarray], panel: ControlData, nd: int
) -> np.ndarray:
    """Permutation-invariant summary of one chain.

    Mixture labels are exchangeable, so R-hat on raw H0 entries would compare
    different label assignments. Programmes of every draw are sorted by their
    mean loading before the summary is built.
    """
    h0 = draws["h0"][:nd].reshape(nd, panel.k, panel.g)
    gamma = draws["gamma"][:nd].reshape(nd, panel.k, panel.t)
    rows = []
    for draw in range(nd):
        order = np.argsort(h0[draw].mean(axis=1))
        rows.append(
            np.concatenate(
                [
                    h0[draw][order].ravel(),
                    _double_centre(gamma[draw][order]).ravel(),
                    [draws["phi"][draw]],
                ]
            )
        )
    return np.array(rows)


def draws_to_arrays(draws: dict[str, np.ndarray], panel: ControlData):
    nd = draws["h0"].shape[0]
    h0 = draws["h0"].reshape(nd, panel.k, panel.g)
    u = draws["u"].reshape(nd, panel.n, panel.k)
    mean = np.einsum("dnk,dkg->dng", u, h0) * panel.size_factors[None, :, None]
    return mean, draws["phi"]


def ppc(panel: ControlData, mean: np.ndarray, phi: np.ndarray) -> dict:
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
    parser.add_argument("--n-genes", type=int, default=48)
    parser.add_argument("--max-cells", type=int, default=3)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--sbc-sims", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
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
        "panel": {
            "n_cells": panel.n,
            "n_genes": panel.g,
            "n_programmes": panel.k,
            "n_cell_types": panel.t,
            "n_donors": int(np.unique(panel.donor).size),
            "n_batch": panel.b,
            "dim": model.dim(),
        }
    }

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
    planted = planted_params(panel, seed=args.seed)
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
    fake = fake_model.sample(
        draws=args.draws, warmup=args.warmup, seed=args.seed, maxdepth=6
    )
    fake_nd = fake["h0"].shape[0]
    fake_h0 = fake["h0"].reshape(fake_nd, panel.k, panel.g).mean(axis=0)
    planted_h0_eta = planted["phi0"][:, None] + planted["eps0"]
    planted_h0_eta = np.exp(planted_h0_eta - planted_h0_eta.max(axis=0))
    planted_h0 = planted_h0_eta / planted_h0_eta.sum(axis=0)
    h0_score, h0_perm = best_match_cosine(fake_h0, planted_h0)
    fake_gamma = fake["gamma"].reshape(fake_nd, panel.k, panel.t).mean(axis=0)
    contrast_post = _double_centre(fake_gamma)
    contrast_planted = _double_centre(planted["gamma"])
    gamma_score, gamma_perm = best_match_cosine(contrast_post, contrast_planted)
    result["fake_data"] = {
        "h0_cosine": h0_score,
        "h0_permutation": list(h0_perm),
        "gamma_contrast_cosine": gamma_score,
        "gamma_permutation": list(gamma_perm),
    }

    # 4. PPC per cell type and donor on the real panel.
    fit = model.sample(
        draws=args.draws, warmup=args.warmup, seed=args.seed, maxdepth=6
    )
    mean, phi = draws_to_arrays(fit, panel)
    result["ppc"] = ppc(panel, mean, phi)

    # 5. Diagnostics: divergences and split R-hat / ESS over two chains.
    other = model.sample(
        draws=args.draws, warmup=args.warmup, seed=args.seed + 1, maxdepth=6
    )
    nd = min(fit["h0"].shape[0], other["h0"].shape[0])
    stacked = np.stack(
        [
            _canonical_summary(fit, panel, nd),
            _canonical_summary(other, panel, nd),
        ]
    )
    rhat_values = rhat(stacked)
    ess_values = ess(stacked[0])
    result["diagnostics"] = {
        "divergences": int(fit["divergences"] + other["divergences"]),
        "step_size": float(fit["step_size"]),
        "rhat_max": float(np.nanmax(rhat_values)),
        "rhat_median": float(np.nanmedian(rhat_values)),
        "ess_min": float(np.min(ess_values)),
        "ess_median": float(np.median(ess_values)),
        "n_params_checked": int(stacked.shape[2]),
    }

    # 3. SBC harness: rank of a scalar summary among posterior draws.
    if args.sbc_sims > 0:
        ranks = []
        for sim in range(args.sbc_sims):
            truth = planted_params(panel, seed=100 + sim)
            sim_counts = simulate_counts(truth, panel, seed=100 + sim)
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
            sim_fit = sim_model.sample(draws=100, warmup=100, seed=sim, maxdepth=5)
            truth_phi = float(np.exp(truth["log_phi"]))
            ranks.append(int(np.sum(sim_fit["phi"] < truth_phi)))
        result["sbc"] = {
            "simulations": args.sbc_sims,
            "posterior_draws": 100,
            "phi_ranks": ranks,
        }
    else:
        result["sbc"] = {"simulations": 0, "note": "run with --sbc-sims to record ranks"}

    # 7. Prior sensitivity: slab scale 0.5 vs 1.5.
    sensitive = build_model(panel, eps0_slab=1.5)
    fit_sensitive = sensitive.sample(
        draws=args.draws, warmup=args.warmup, seed=args.seed, maxdepth=6
    )
    h0_base = fit["h0"].reshape(nd, panel.k, panel.g).mean(axis=0)
    h0_sens = fit_sensitive["h0"].reshape(
        fit_sensitive["h0"].shape[0], panel.k, panel.g
    ).mean(axis=0)
    score, _ = best_match_cosine(h0_base, h0_sens)
    result["prior_sensitivity"] = {
        "slab_scales": [0.5, 1.5],
        "h0_cosine": score,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
