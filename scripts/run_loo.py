#!/usr/bin/env python
"""Held-out predictive check for the baseline programme model.

Exact leave-one-cell-out is affordable on the small synthetic data set: the
model is refitted once per held-out cell, and the held-out predictive density
integrates the latent usage ``U_c`` over its conditional prior
``Dirichlet(alpha0 * m0_c)`` by Monte Carlo. On the real Kang panel the exact
version would need one refit per cell, so PSIS-LOO on the pointwise log
likelihood of the draws is reported instead, with the Pareto-k diagnostics.
The synthetic comparison is the validation of that proxy.

Usage:
    uv run python scripts/run_loo.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lppr_dag import HAS_CORE
from lppr_dag.data import load_controls, select_panel
from lppr_dag.loo import exact_loo, pointwise_log_lik, psis_loo
from lppr_dag.reference import ControlData, Prior, neg_binomial_logpmf, softmax

ROOT = Path(__file__).resolve().parents[1]
ALPHA0 = Prior().alpha0
U_DRAWS_PER_POSTERIOR_DRAW = 5


def fit(panel: ControlData, draws: int, warmup: int, seed: int, maxdepth: int = 8):
    from lppr_dag import BaselineModel

    model = BaselineModel(
        np.ascontiguousarray(panel.counts),
        np.ascontiguousarray(panel.size_factors),
        np.ascontiguousarray(panel.donor),
        np.ascontiguousarray(panel.cell_type),
        panel.n_cell_type,
        panel.k,
        batch=np.ascontiguousarray(panel.batch) if panel.b else None,
    )
    run = model.sample(draws=draws, warmup=warmup, seed=seed, maxdepth=maxdepth)
    nd = run["h0"].shape[0]
    return {
        "u": run["u"].reshape(nd, panel.n, panel.k),
        "h0": run["h0"].reshape(nd, panel.k, panel.g),
        "phi": run["phi"],
        "gamma": run["gamma"].reshape(nd, panel.k, panel.t),
        "zeta": run["zeta"].reshape(nd, panel.k, panel.b),
        "mu0": run["mu0"].reshape(nd, panel.k),
        "divergences": run["divergences"],
    }


def subset(panel: ControlData, keep: np.ndarray) -> ControlData:
    return ControlData(
        counts=panel.counts[keep],
        size_factors=panel.size_factors[keep],
        cell_type=panel.cell_type[keep],
        n_cell_type=panel.n_cell_type,
        k=panel.k,
        donor=panel.donor[keep],
        batch=panel.batch[keep],
        annotations=None,
    )


def heldout_predictive(
    run: dict, panel: ControlData, cell: int, seed: int
) -> np.ndarray:
    """Held-out log likelihood of every (posterior draw, U draw) pair.

    ``U_c`` is independent of the other cells given the model parameters, so
    drawing it from its conditional prior is the exact integration of the
    latent usage.
    """
    rng = np.random.default_rng(seed)
    nd = run["h0"].shape[0]
    k = panel.k
    batch = panel.batch[cell] if panel.b else np.zeros(0)
    values = []
    for draw in range(nd):
        v = (
            run["mu0"][draw]
            + run["gamma"][draw][:, panel.cell_type[cell]]
            + batch @ run["zeta"][draw].T
        )
        m0 = softmax(v[None, :], axis=1)[0]
        for _ in range(U_DRAWS_PER_POSTERIOR_DRAW):
            u_c = rng.dirichlet(ALPHA0 * m0)
            mean = panel.size_factors[cell] * (u_c @ run["h0"][draw])
            values.append(
                float(neg_binomial_logpmf(panel.counts[cell], mean, run["phi"][draw]).sum())
            )
    return np.array(values)


def synthetic_panel() -> ControlData:
    """The 12-cell, 8-gene planted panel of the Rust sampler test."""
    n, g, k = 12, 8, 2
    rng = np.random.default_rng(42)
    u_free = np.full((n, k - 1), 1.5)
    u_free[n // 2 :] = -1.5
    u = np.concatenate([u_free, np.zeros((n, 1))], axis=1)
    u = np.exp(u) / np.exp(u).sum(axis=1, keepdims=True)
    eps0 = np.zeros((k, g))
    eps0[0, : g // 2] = 2.0
    eps0[1, g // 2 :] = 2.0
    h0 = np.exp(eps0 - eps0.max(axis=0))
    h0 /= h0.sum(axis=0)
    mean = np.array([1.0 + 0.1 * (c % 3) for c in range(n)])[:, None] * (u @ h0)
    phi = 8.0
    counts = rng.negative_binomial(phi, phi / (phi + mean)).astype(np.float64)
    return ControlData(
        counts=counts,
        size_factors=np.array([1.0 + 0.1 * (c % 3) for c in range(n)]),
        cell_type=np.array([0 if c < 6 else 1 for c in range(n)]),
        n_cell_type=2,
        k=k,
        donor=np.arange(n) % 2,
        batch=np.zeros((n, 0)),
        annotations=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/loo.json")
    args = parser.parse_args()
    if not HAS_CORE:
        raise SystemExit("the Rust extension is required: run `maturin develop` first")

    result: dict = {}

    # Exact LOO on the synthetic panel, one refit per held-out cell.
    panel = synthetic_panel()
    full = fit(panel, args.draws, args.warmup, args.seed)
    full_log_lik = pointwise_log_lik(
        panel.counts, full["u"], full["h0"], full["phi"], panel.size_factors
    )
    heldout = []
    for cell in range(panel.n):
        keep = np.ones(panel.n, dtype=bool)
        keep[cell] = False
        run = fit(subset(panel, keep), args.draws, args.warmup, args.seed + cell)
        heldout.append(heldout_predictive(run, panel, cell, seed=1000 + cell))
        print(f"  exact LOO refit {cell + 1}/{panel.n}", flush=True)
    result["synthetic"] = {
        "n_cells": panel.n,
        "n_genes": panel.g,
        "exact_loo_elpd": exact_loo(np.array(heldout)),
        "psis_loo": psis_loo(full_log_lik),
        "refits": panel.n,
        "u_draws_per_posterior_draw": U_DRAWS_PER_POSTERIOR_DRAW,
    }

    # PSIS-LOO on the real Kang panel.
    controls = load_controls(ROOT / "data/processed/kang_controls.npz")
    panel = select_panel(
        controls, n_genes=32, max_cells_per_group=2, k=3, seed=args.seed
    )
    run = fit(panel, args.draws, args.warmup, args.seed)
    log_lik = pointwise_log_lik(
        panel.counts, run["u"], run["h0"], run["phi"], panel.size_factors
    )
    result["kang"] = {
        "n_cells": panel.n,
        "n_genes": panel.g,
        "n_programmes": panel.k,
        "divergences": run["divergences"],
        "psis_loo": psis_loo(log_lik),
        "exact_loo": "deferred: one refit per held-out cell on the real panel",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
