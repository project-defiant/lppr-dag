"""Shared harness for the E1 geometry experiments.

Loads the Kang control panel, runs NUTS chains in parallel worker processes
(the Rust model is not picklable, so every worker rebuilds it from plain
arrays), and computes label-invariant convergence diagnostics, posterior
predictive checks and recovery scores.

The diagnostic canonicalisation is the one of
``scripts/run_baseline_diagnostics.py``: programmes are exchangeable, so H0
rows, U rows and gamma rows are sorted within every draw before R-hat / ESS.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data/processed/kang_controls.npz"

# The panel of the recorded baseline workflow run.
PANEL = {"n_genes": 32, "max_cells_per_group": 2, "k": 3, "seed": 0}


def load_panel():
    """The dense Kang panel the recorded baseline run uses."""
    from lppr_dag.data import load_controls, select_panel

    controls = load_controls(DATA)
    return select_panel(
        controls,
        n_genes=PANEL["n_genes"],
        max_cells_per_group=PANEL["max_cells_per_group"],
        k=PANEL["k"],
        seed=PANEL["seed"],
    )


def build_model(panel, **kwargs):
    """Build the Rust baseline model for the panel and geometry options."""
    from lppr_dag import BaselineModel

    return BaselineModel(
        np.ascontiguousarray(panel.counts),
        np.ascontiguousarray(panel.size_factors),
        np.ascontiguousarray(panel.donor),
        np.ascontiguousarray(panel.cell_type),
        panel.n_cell_type,
        panel.k,
        batch=np.ascontiguousarray(panel.batch) if panel.b else None,
        **kwargs,
    )


def _run_one(job: dict) -> dict:
    """Worker: rebuild the model from plain arrays and run one chain."""
    panel = job["panel"]
    model = build_model(panel, **job["kwargs"])
    run = model.sample(
        draws=job["draws"],
        warmup=job["warmup"],
        seed=job["seed"],
        maxdepth=job["maxdepth"],
        target_accept=job["target_accept"],
    )
    return {key: np.asarray(value) for key, value in run.items()}


def run_chains(
    panel,
    kwargs: dict,
    n_chains: int,
    draws: int,
    warmup: int,
    seed: int,
    maxdepth: int = 8,
    target_accept: float = 0.95,
    max_workers: int = 8,
) -> list[dict]:
    """Run ``n_chains`` independent NUTS chains in parallel."""
    jobs = [
        {
            "panel": panel,
            "kwargs": kwargs,
            "draws": draws,
            "warmup": warmup,
            "seed": seed + chain,
            "maxdepth": maxdepth,
            "target_accept": target_accept,
        }
        for chain in range(n_chains)
    ]
    with ProcessPoolExecutor(max_workers=min(n_chains, max_workers)) as pool:
        return list(pool.map(_run_one, jobs))


def pooled(runs: list[dict], key: str) -> np.ndarray:
    """Concatenate one draw array over chains."""
    return np.concatenate([np.asarray(run[key]) for run in runs], axis=0)


def double_centre(matrix: np.ndarray) -> np.ndarray:
    """Remove row and column means: the identifiable gamma interaction."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return (
        matrix
        - matrix.mean(axis=0, keepdims=True)
        - matrix.mean(axis=1, keepdims=True)
        + matrix.mean()
    )


def _summary(chains: np.ndarray, name: str) -> dict:
    from lppr_dag.diagnostics import ess, rhat

    rhat_values = rhat(chains)
    ess_values = ess(chains.reshape(-1, chains.shape[2]))
    return {
        "block": name,
        "n_params": int(chains.shape[2]),
        "rhat_median": float(np.nanmedian(rhat_values)),
        "rhat_max": float(np.nanmax(rhat_values)),
        "rhat_above_1_01": int(np.sum(rhat_values > 1.01)),
        "ess_median": float(np.median(ess_values)),
        "ess_min": float(np.min(ess_values)),
        "ess_below_400": int(np.sum(ess_values < 400)),
    }


def block_diagnostics(runs: list[dict], panel, fixed_u: bool = False) -> list[dict]:
    """R-hat / ESS per parameter block with label-invariant summaries."""
    nd = min(len(run["h0"]) for run in runs)
    k, g, t, n = panel.k, panel.g, panel.t, panel.n

    h0 = np.stack([np.asarray(run["h0"])[:nd].reshape(nd, k, g) for run in runs])
    order = np.argsort(h0.mean(axis=3), axis=2)
    h0 = np.stack(
        [[h0[c, d][order[c, d]] for d in range(nd)] for c in range(len(runs))]
    ).reshape(len(runs), nd, k * g)

    blocks = [_summary(h0, "H0")]

    if not fixed_u:
        u = np.stack([np.asarray(run["u"])[:nd].reshape(nd, n, k) for run in runs])
        u = np.sort(u, axis=3)[:, :, :, ::-1].reshape(len(runs), nd, n * k)
        blocks.append(_summary(u, "U"))

    gamma = np.stack([np.asarray(run["gamma"])[:nd].reshape(nd, k, t) for run in runs])
    gamma = (
        gamma
        - gamma.mean(axis=3, keepdims=True)
        - gamma.mean(axis=2, keepdims=True)
        + gamma.mean()
    )
    order = np.argsort(np.linalg.norm(gamma, axis=3), axis=2)
    gamma = np.stack(
        [[gamma[c, d][order[c, d]] for d in range(nd)] for c in range(len(runs))]
    ).reshape(len(runs), nd, k * t)
    blocks.append(_summary(gamma, "gamma"))

    phi = np.stack([np.asarray(run["phi"])[:nd] for run in runs])[:, :, None]
    blocks.append(_summary(phi, "phi"))

    phi_programme = np.stack([np.asarray(run["phi_programme"])[:nd] for run in runs])
    if not np.allclose(phi_programme, phi_programme[:, :, :1]):
        blocks.append(_summary(phi_programme, "phi_programme"))
    return blocks


def h0_mean(runs: list[dict], panel) -> np.ndarray:
    draws = pooled(runs, "h0")
    return draws.reshape(draws.shape[0], panel.k, panel.g).mean(axis=0)


def u_mean(runs: list[dict], panel) -> np.ndarray:
    draws = pooled(runs, "u")
    return draws.reshape(draws.shape[0], panel.n, panel.k).mean(axis=0)


def gamma_mean(runs: list[dict], panel) -> np.ndarray:
    draws = pooled(runs, "gamma")
    return draws.reshape(draws.shape[0], panel.k, panel.t).mean(axis=0)


def ppc(panel, runs: list[dict], seed: int = 0) -> dict:
    """PPC per cell type and donor; returns the full table and a summary."""
    from lppr_dag.diagnostics import posterior_predictive_check

    nd = pooled(runs, "h0").shape[0]
    h0 = pooled(runs, "h0").reshape(nd, panel.k, panel.g)
    u = pooled(runs, "u").reshape(nd, panel.n, panel.k)
    mean = np.einsum("dnk,dkg->dng", u, h0) * panel.size_factors[None, :, None]
    phi = pooled(runs, "phi")
    phi_programme = pooled(runs, "phi_programme")
    if np.allclose(phi_programme, phi_programme[:, :1]):
        phi_draws = phi
    else:
        # Usage-weighted concentration per cell, one value per observation.
        phi_cell = np.einsum("dnk,dk->dn", u, phi_programme)
        phi_draws = np.broadcast_to(phi_cell[:, :, None], mean.shape)

    by_cell_type = posterior_predictive_check(
        panel.counts,
        mean,
        phi_draws,
        panel.cell_type,
        group_names=[f"type{level}" for level in range(panel.n_cell_type)],
        seed=seed,
    )
    by_donor = posterior_predictive_check(
        panel.counts,
        mean,
        phi_draws,
        panel.donor,
        group_names=[f"donor{level}" for level in np.unique(panel.donor)],
        seed=seed + 1,
    )

    def summarise(results):
        return [
            {
                "group": r.group,
                "statistic": r.statistic,
                "observed": float(r.observed),
                "mean_rep": float(r.mean_rep),
                "p_value": float(r.p_value),
            }
            for r in results
        ]

    table = summarise(by_cell_type) + summarise(by_donor)
    p_values = np.array([row["p_value"] for row in table])
    by_stat = {}
    for stat in ("mean", "variance", "zero_fraction"):
        values = [row["p_value"] for row in table if row["statistic"] == stat]
        by_stat[stat] = {
            "n_rejected": int(np.sum(np.array(values) < 0.05)),
            "min_p": float(np.min(values)),
            "median_p": float(np.median(values)),
        }
    return {
        "n_checks": len(table),
        "n_rejected": int(np.sum(p_values < 0.05)),
        "median_p": float(np.median(p_values)),
        "by_statistic": by_stat,
        "table": table,
    }


def nnls_usage(panel, h0: np.ndarray) -> np.ndarray:
    """Per-cell NNLS projection of the counts onto H0, normalised to a simplex.

    Exact zeros are floored at ``1e-8`` before normalising: the Dirichlet
    density of the usage prior is ``-inf`` on the boundary of the simplex, so
    a fixed U with an exact zero would make every initial position invalid.
    """
    from scipy.optimize import nnls

    u = np.zeros((panel.n, panel.k))
    for cell in range(panel.n):
        target = panel.counts[cell] / panel.size_factors[cell]
        weights, _ = nnls(h0.T, target)
        total = weights.sum()
        u[cell] = weights / total if total > 0 else np.full(panel.k, 1.0 / panel.k)
    u = np.maximum(u, 1e-8)
    return u / u.sum(axis=1, keepdims=True)


def summarise_run(runs: list[dict], panel, fixed_u: bool = False) -> dict:
    """Convergence block of one configuration."""
    divergences = [int(run["divergences"]) for run in runs]
    blocks = block_diagnostics(runs, panel, fixed_u=fixed_u)
    return {
        "divergences": divergences,
        "divergences_total": int(np.sum(divergences)),
        "step_size": [float(run["step_size"]) for run in runs],
        "blocks": blocks,
        "rhat_max_over_blocks": float(max(b["rhat_max"] for b in blocks)),
        "ess_min_over_blocks": float(min(b["ess_min"] for b in blocks)),
    }
