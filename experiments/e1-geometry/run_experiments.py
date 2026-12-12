"""Run the E1 geometry experiments and write ``results.json``.

Every configuration is a geometry or prior variant of the baseline programme
model on the same Kang panel (32 genes, 2 cells per donor x cell type, k = 3).
For each configuration the script records

- NUTS convergence on the real panel: divergences, split R-hat and ESS per
  block (H0, U, gamma, phi, and phi_programme when present);
- posterior predictive checks per cell type and per donor;
- recovery of a planted H0 and gamma contrast on simulated counts.

Usage:
    uv run python experiments/e1-geometry/run_experiments.py [--draws 400]
        [--warmup 800] [--chains 4] [--only baseline h1-softplus]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import harness

HERE = Path(__file__).resolve().parent

HYPOTHESES = {
    "H1": {
        "statement": (
            "The softplus-normalised Dirichlet mean (a smooth stand-in for the "
            "literal linear normalisation) improves gamma ESS and reduces "
            "divergences relative to the softmax link."
        ),
        "configs": ["baseline", "h1-softplus"],
        "replication": "baseline-rep / h1-softplus-rep rerun the pair with seeds 10-13",
    },
    "H2": {
        "statement": (
            "One concentration per programme, mixed by usage "
            "(phi_eff[c] = sum_k U[c,k] phi_k), fixes the rejected PPC "
            "variance checks and keeps convergence, relative to one scalar phi."
        ),
        "configs": ["baseline", "h2-phi-per-programme"],
    },
    "H3": {
        "statement": (
            "Tighter regularising priors (alpha0 = 20, or gamma_sd = 0.25) "
            "identify gamma and improve its ESS at acceptable cost in fit, "
            "relative to alpha0 = 1 and gamma_sd = 1."
        ),
        "configs": ["baseline", "h3-alpha20", "h3-gamma-sd025"],
    },
    "H4": {
        "statement": (
            "Fixing U removes 384 coordinates and improves H0 / gamma mixing, "
            "at a cost in calibration, relative to sampling U."
        ),
        "configs": ["baseline", "h4-fixed-u", "h4b-fixed-u-posterior"],
    },
}

CONFIGS = {
    "baseline": {"kwargs": {}, "description": "model of record"},
    "baseline-rep": {
        "kwargs": {},
        "description": "model of record, replication seeds",
        "seed": 10,
        "skip_fake": True,
    },
    "h1-softplus": {
        "kwargs": {"link": "softplus"},
        "description": "softplus-normalised Dirichlet mean",
    },
    "h1-softplus-rep": {
        "kwargs": {"link": "softplus"},
        "description": "softplus-normalised Dirichlet mean, replication seeds",
        "seed": 10,
        "skip_fake": True,
    },
    "h2-phi-per-programme": {
        "kwargs": {"dispersion": "per-programme"},
        "description": "phi_k per programme, mixed by usage",
    },
    "h3-alpha20": {
        "kwargs": {"alpha0": 20.0},
        "description": "tight usage prior",
    },
    "h3-gamma-sd025": {
        "kwargs": {"gamma_sd": 0.25},
        "description": "tight cell-type effect prior",
    },
    "h4-fixed-u": {
        "kwargs": {},  # fixed_u is filled from the pilot projection
        "description": "U fixed at the NNLS projection of the pilot H0",
    },
    "h4b-fixed-u-posterior": {
        "kwargs": {},
        "description": "U fixed at the pilot posterior mean",
    },
}


def planted_truth(panel, seed: int) -> dict:
    """Planted parameters of the recovery data set.

    The same construction as ``scripts/run_baseline_diagnostics.py``: a
    zero-mean structured prior, U drawn from its Dirichlet given the planted
    effects, and a block shift of +2 on each programme's loading residual so
    the programmes are separated.
    """
    from lppr_dag.reference import Prior, expand_gamma, expand_sum_zero

    prior = Prior()
    rng = np.random.default_rng(seed)
    planted = {
        "gamma": rng.normal(0.0, 1.0, (panel.k - 1, panel.t - 1)),
        "zeta": np.zeros((panel.k, panel.b)),
        "mu0": np.zeros(panel.k - 1),
        "phi0": np.zeros(panel.k - 1),
        "psi0": np.zeros((panel.k, panel.a)),
        "eps0": rng.normal(0.0, 0.4, (panel.k - 1, panel.g)),
        "log_phi": np.array(np.log(8.0)),
    }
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
        lo = prog * (panel.g // panel.k)
        hi = (prog + 1) * (panel.g // panel.k)
        planted["eps0"][prog, lo:hi] += 2.0
    return planted


def planted_h0(panel, planted: dict) -> np.ndarray:
    from lppr_dag.reference import expand_eps0, expand_sum_zero

    eta = expand_sum_zero(planted["phi0"], panel.k)[:, None] + expand_eps0(
        planted["eps0"], panel.k
    )
    h0 = np.exp(eta - eta.max(axis=0))
    return h0 / h0.sum(axis=0)


def fake_panel(panel, planted: dict, seed: int):
    from lppr_dag.reference import ControlData, simulate_counts

    counts = simulate_counts(planted, panel, seed=seed)
    return ControlData(
        counts=counts,
        size_factors=panel.size_factors,
        cell_type=panel.cell_type,
        n_cell_type=panel.n_cell_type,
        k=panel.k,
        donor=panel.donor,
        batch=panel.batch,
        annotations=None,
    )


def recovery(runs, panel, planted: dict) -> dict:
    from lppr_dag.diagnostics import best_match_cosine

    h0 = harness.h0_mean(runs, panel)
    truth_h0 = planted_h0(panel, planted)
    h0_score, h0_perm = best_match_cosine(h0, truth_h0)
    gamma = harness.double_centre(harness.gamma_mean(runs, panel))
    truth_gamma = harness.double_centre(
        np.asarray(planted_h0_gamma(panel, planted)).reshape(panel.k, panel.t)
    )
    gamma_score, gamma_perm = best_match_cosine(gamma, truth_gamma)
    return {
        "h0_cosine": float(h0_score),
        "h0_permutation": list(h0_perm),
        "gamma_contrast_cosine": float(gamma_score),
        "gamma_permutation": list(gamma_perm),
    }


def planted_h0_gamma(panel, planted: dict) -> np.ndarray:
    from lppr_dag.reference import expand_gamma

    return expand_gamma(planted["gamma"], panel.k, panel.t)


def run_config(name: str, panel, args, fixed_u=None) -> dict:
    kwargs = dict(CONFIGS[name]["kwargs"])
    if fixed_u is not None:
        kwargs["fixed_u"] = fixed_u
    seed = CONFIGS[name].get("seed", args.seed)
    started = time.time()
    runs = harness.run_chains(
        panel,
        kwargs,
        n_chains=args.chains,
        draws=args.draws,
        warmup=args.warmup,
        seed=seed,
        maxdepth=args.maxdepth,
        target_accept=args.target_accept,
        max_workers=args.workers,
    )
    elapsed = time.time() - started
    summary = harness.summarise_run(runs, panel, fixed_u=fixed_u is not None)
    summary["ppc"] = harness.ppc(panel, runs)
    summary["wall_seconds"] = round(elapsed, 1)
    summary["draws_per_chain"] = args.draws
    summary["warmup"] = args.warmup
    summary["chain_seeds"] = [seed + chain for chain in range(args.chains)]
    summary["phi_mean"] = float(np.mean(harness.pooled(runs, "phi")))
    summary["phi_programme_mean"] = (
        np.mean(harness.pooled(runs, "phi_programme"), axis=0).tolist()
    )
    return summary, runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=800)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--fake-chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maxdepth", type=int, default=8)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fake-seed", type=int, default=123)
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="subset of configuration names",
    )
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()

    names = args.only or list(CONFIGS)
    panel = harness.load_panel()
    result: dict = {
        "meta": {
            "panel": {
                "n_cells": panel.n,
                "n_genes": panel.g,
                "n_programmes": panel.k,
                "n_cell_type": panel.t,
                "n_batch": panel.b,
                "n_donors": int(np.unique(panel.donor).size),
                "source": "Kang 2018 untreated controls",
            },
            "settings": {
                "draws": args.draws,
                "warmup": args.warmup,
                "chains": args.chains,
                "fake_chains": args.fake_chains,
                "seed": args.seed,
                "maxdepth": args.maxdepth,
                "target_accept": args.target_accept,
            },
            "hypotheses": HYPOTHESES,
        },
        "configs": {},
    }

    # Real panel. The baseline runs first: its posterior-mean H0 is the pilot
    # that the fixed-U variant projects onto.
    real_runs: dict[str, list] = {}
    for name in names:
        fixed_u = None
        if name == "h4-fixed-u":
            if "baseline" not in real_runs:
                print("h4-fixed-u needs the baseline pilot; run it first", flush=True)
                continue
            h0 = harness.h0_mean(real_runs["baseline"], panel)
            fixed_u = harness.nnls_usage(panel, h0)
        elif name == "h4b-fixed-u-posterior":
            if "baseline" not in real_runs:
                print(
                    "h4b-fixed-u-posterior needs the baseline pilot; run it first",
                    flush=True,
                )
                continue
            fixed_u = harness.u_mean(real_runs["baseline"], panel)
        print(f"[real] {name}", flush=True)
        summary, runs = run_config(name, panel, args, fixed_u=fixed_u)
        if fixed_u is not None:
            summary["fixed_u"] = (
                "NNLS projection onto the baseline posterior-mean H0"
                if name == "h4-fixed-u"
                else "baseline posterior-mean U"
            )
        real_runs[name] = runs
        result["configs"].setdefault(name, {})["description"] = CONFIGS[name][
            "description"
        ]
        result["configs"][name]["kwargs"] = {
            key: (value if not isinstance(value, np.ndarray) else "pilot NNLS projection")
            for key, value in dict(CONFIGS[name]["kwargs"]).items()
        }
        result["configs"][name]["real"] = summary
        print(
            f"  divergences {summary['divergences']} rhat_max "
            f"{summary['rhat_max_over_blocks']:.3f} ppc_rejected "
            f"{summary['ppc']['n_rejected']}/{summary['ppc']['n_checks']} "
            f"({summary['wall_seconds']} s)",
            flush=True,
        )

    # Fake data recovery.
    planted = planted_truth(panel, seed=args.fake_seed)
    fake = fake_panel(panel, planted, seed=args.fake_seed)
    fake_runs: dict[str, list] = {}
    fake_args = argparse.Namespace(**vars(args))
    fake_args.chains = args.fake_chains
    for name in names:
        if CONFIGS[name].get("skip_fake"):
            continue
        fixed_u = None
        if name == "h4-fixed-u":
            if "baseline" not in fake_runs:
                print("h4-fixed-u needs the fake baseline pilot; run it first", flush=True)
                continue
            h0 = harness.h0_mean(fake_runs["baseline"], panel)
            fixed_u = harness.nnls_usage(fake, h0)
        elif name == "h4b-fixed-u-posterior":
            if "baseline" not in fake_runs:
                print(
                    "h4b-fixed-u-posterior needs the fake baseline pilot; run it first",
                    flush=True,
                )
                continue
            fixed_u = harness.u_mean(fake_runs["baseline"], panel)
        print(f"[fake] {name}", flush=True)
        summary, runs = run_config(name, fake, fake_args, fixed_u=fixed_u)
        fake_runs[name] = runs
        entry = {
            "recovery": recovery(runs, panel, planted),
            "divergences": summary["divergences"],
            "blocks": summary["blocks"],
            "wall_seconds": summary["wall_seconds"],
        }
        if fixed_u is not None:
            entry["fixed_u"] = (
                "NNLS projection onto the fake-baseline posterior-mean H0"
                if name == "h4-fixed-u"
                else "fake-baseline posterior-mean U"
            )
        result["configs"][name]["fake"] = entry
        print(
            f"  h0_cos {entry['recovery']['h0_cosine']:.3f} gamma_cos "
            f"{entry['recovery']['gamma_contrast_cosine']:.3f} "
            f"divergences {summary['divergences']}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
