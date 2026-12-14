#!/usr/bin/env python
"""Posterior-level prior sensitivity for the LPPR-DAG hyperpriors.

Moves one hyperprior at a time over the documented grid
(:data:`lppr_dag.sensitivity.GRID`), refits the *same* simulated data sets
under every value and records how SBC rejections, interval coverage and the
key posterior summaries move. Two truth modes are recorded (see
:mod:`lppr_dag.sensitivity`): ``fixed`` keeps the truth at the model of
record so only the inference prior moves (a robustness measure, not a proper
SBC), ``matched`` moves the truth prior with it (a proper SBC per cell).

The baseline model is swept for ``alpha0``, the annotation slab ``tau_a``
and the ``eps0`` slab; the structural model for ``tau_delta`` (the
half-Normal scale of ``tau_d``).

Usage:
    uv run python scripts/run_prior_sensitivity.py --sims 100 --jobs 20
    uv run python scripts/run_prior_sensitivity.py --only structural --sims 50
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lppr_dag.sbc import (  # noqa: E402
    match_programme_labels,
    pack_constrained,
    permute_programmes,
    rank_statistic,
)
from lppr_dag.sensitivity import (  # noqa: E402
    GRID,
    HYPERPRIOR_KEY,
    match_structural_labels,
    markdown_table,
    permute_structural,
    summarise_cell,
)

COVERAGE_LEVELS = (0.5, 0.8, 0.95)
BASELINE_DESIGN = {"n": 12, "g": 8, "k": 2, "t": 2, "b": 0, "a": 2}
STRUCTURAL_DESIGN = {
    "n": 40,
    "k": 3,
    "t": 3,
    "n_donor": 2,
    "n_pert": 2,
    "n_covariate": 1,
    # programme x cell type: marker pairs are the free gamma entries
    "markers": [
        [True, True, False],
        [False, True, False],
        [False, False, True],
    ],
}


def _load_core() -> None:
    """Make the built Rust extension importable as ``lppr_dag._core``.

    The extension is a cargo artifact, not an installed package, so the
    script loads ``target/{release,debug}/lib_core.*`` when the module is not
    already importable. Worker processes inherit the loaded module on fork.
    """
    try:
        import lppr_dag._core  # noqa: F401
    except ImportError:
        for profile in ("release", "debug"):
            library = next(
                (
                    path
                    for path in (ROOT / "target" / profile).glob("lib_core.*")
                    if path.suffix in (".so", ".dylib", ".dll")
                ),
                None,
            )
            if library is None:
                continue
            spec = importlib.util.spec_from_file_location("_core", library)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules["_core"] = module
            sys.modules["lppr_dag._core"] = module
            return
        raise SystemExit(
            "the Rust extension is required: cargo build --release -p lppr-py"
        )


def _limit_threads() -> None:
    """One BLAS thread per worker: the parallelism is across simulations."""
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")


def run_parallel(tasks: list[dict], worker, jobs: int) -> list[dict]:
    if jobs <= 1:
        return [worker(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(worker, tasks, chunksize=1))


# -- baseline model ----------------------------------------------------------


def baseline_annotations(design: dict) -> np.ndarray:
    """Deterministic gene x term matrix so the annotation slab is exercised."""
    rng = np.random.default_rng(0)
    return (rng.random((design["g"], design["a"])) < 0.5).astype(np.float64)


def baseline_parameter_names(design: dict) -> list[str]:
    """Names of the ranked coordinates, in ``pack_constrained`` + H0 order."""
    n, g, k, t = design["n"], design["g"], design["k"], design["t"]
    names: list[str] = []
    names += [f"u_free[{c},{j}]" for c in range(n) for j in range(k - 1)]
    names += [f"gamma[{j},{ct}]" for j in range(k - 1) for ct in range(t - 1)]
    names += [f"zeta[{j},{q}]" for j in range(k) for q in range(design["b"])]
    names += [f"mu0[{j}]" for j in range(k - 1)]
    names += [f"phi0[{j}]" for j in range(k - 1)]
    names += [f"psi0[{j},{q}]" for j in range(k) for q in range(design["a"])]
    names += [f"eps0[{j},{gene}]" for j in range(k - 1) for gene in range(g)]
    names += ["log_phi"]
    names += [f"H0[{j},{gene}]" for j in range(k) for gene in range(g)]
    return names


def _baseline_draw(
    run: dict, index: int, n: int, g: int, k: int, t: int, b: int, a: int
) -> dict:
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


def _baseline_worker(task: dict) -> dict:
    """One baseline simulation: truth, data, NUTS under the cell prior, ranks."""
    _limit_threads()
    from lppr_dag._core import BaselineModel

    design = task["design"]
    n, g, k, t, a = design["n"], design["g"], design["k"], design["t"], design["a"]
    seed = task["seed"]
    cell_type = np.arange(n) % t
    donor = np.zeros(n, dtype=np.int64)
    size_factors = np.ones(n)
    annotations = task["annotations"]
    placeholder = np.zeros((n, g))
    try:
        truth_model = BaselineModel(
            placeholder,
            size_factors,
            donor,
            cell_type,
            t,
            k,
            annotations=annotations,
            **task["truth_prior"],
        )
        truth = truth_model.sample_prior(seed)
        theta = pack_constrained(truth)
        counts = truth_model.simulate_counts(theta, seed + 1)
        model = BaselineModel(
            np.ascontiguousarray(counts),
            size_factors,
            donor,
            cell_type,
            t,
            k,
            annotations=annotations,
            **task["prior"],
        )
        draws: list[np.ndarray] = []
        summaries: dict[str, list[float]] = {
            "u_max": [],
            "log_phi": [],
            "eps0_abs": [],
            "psi0_abs": [],
            "h0_max": [],
        }
        divergences = 0
        for chain in range(task["chains"]):
            run = model.sample(
                draws=task["draws"],
                warmup=task["warmup"],
                seed=seed * 100 + chain,
                maxdepth=task["maxdepth"],
                target_accept=task["target_accept"],
            )
            divergences += int(run["divergences"])
            for index in range(int(run["phi"].size)):
                draw = _baseline_draw(run, index, n, g, k, t, design["b"], a)
                permutation = match_programme_labels(draw, truth)
                draw = permute_programmes(draw, permutation)
                draws.append(
                    np.concatenate(
                        [pack_constrained(draw), np.asarray(draw["h0"]).ravel()]
                    )
                )
                u = np.asarray(draw["u"])
                summaries["u_max"].append(float(np.max(u, axis=1).mean()))
                summaries["log_phi"].append(float(np.log(draw["phi"])))
                summaries["eps0_abs"].append(float(np.abs(draw["eps0"]).mean()))
                psi0 = np.asarray(draw["psi0"])
                summaries["psi0_abs"].append(
                    float(np.abs(psi0).mean()) if psi0.size else 0.0
                )
                summaries["h0_max"].append(
                    float(np.max(np.asarray(draw["h0"]), axis=0).mean())
                )
        draws = np.asarray(draws)
        target = np.concatenate([theta, np.asarray(truth["h0"]).ravel()])
        tie_rng = np.random.default_rng(seed)
        ranks = [
            rank_statistic(draws[:, j], target[j], tie_rng)
            for j in range(draws.shape[1])
        ]
        coverage = {
            str(level): (
                lambda tail: (
                    (np.quantile(draws, tail, axis=0) <= target)
                    & (target <= np.quantile(draws, 1.0 - tail, axis=0))
                ).astype(float)
            )((1.0 - level) / 2.0)
            for level in COVERAGE_LEVELS
        }
        return {
            "seed": seed,
            "ranks": ranks,
            "coverage": coverage,
            "posterior": {
                "u_max_median": float(np.median(summaries["u_max"])),
                "log_phi_median": float(np.median(summaries["log_phi"])),
                "eps0_abs_median": float(np.median(summaries["eps0_abs"])),
                "psi0_abs_median": float(np.median(summaries["psi0_abs"])),
                "h0_max_median": float(np.median(summaries["h0_max"])),
            },
            "divergences": divergences,
        }
    except Exception as error:  # a failed fit is a sensitivity outcome
        return {"seed": seed, "error": f"{type(error).__name__}: {error}"}


# -- structural model --------------------------------------------------------


def structural_arrays(design: dict) -> dict:
    """Constructor arguments of the structural wrapper, without ``y``."""
    n, k, t = design["n"], design["k"], design["t"]
    donor = np.arange(n) % design["n_donor"]
    pert = (np.arange(n) // design["n_donor"]) % design["n_pert"]
    cell_type = (
        np.arange(n) // (design["n_donor"] * design["n_pert"])
    ) % t
    covariates = (
        ((np.arange(n) % 5) / 2.0 - 1.0)[:, None]
        if design["n_covariate"]
        else None
    )
    return {
        "donor": donor,
        "pert": pert,
        "cell_type": cell_type,
        "marker_mask": np.asarray(design["markers"], dtype=bool),
        "covariates": covariates,
        "n_donor": design["n_donor"],
        "n_pert": design["n_pert"],
        "n_cell_type": t,
    }


def structural_names(design: dict) -> list[str]:
    """Names of the unconstrained structural coordinates, in pack order."""
    k, t = design["k"], design["t"]
    markers = np.asarray(design["markers"], dtype=bool)
    n_group = design["n_donor"] * design["n_pert"]
    names = [f"mu0[{j}]" for j in range(k)]
    names += [
        f"gamma[{j},{ct}]"
        for j in range(k)
        for ct in range(t)
        if markers[j, ct]
    ]
    names += [f"delta[{group},{j}]" for group in range(n_group) for j in range(k)]
    names += ["log_tau_d"]
    names += [
        f"zeta[{q},{j}]" for q in range(design["n_covariate"]) for j in range(k)
    ]
    names += ["log_alpha0"]
    return names


def _structural_worker(task: dict) -> dict:
    """One structural simulation: truth, data, NUTS under the cell prior."""
    _limit_threads()
    from lppr_dag.structural import StructuralModel

    design = task["design"]
    arrays = task["arrays"]
    placeholder = np.full((design["n"], design["k"]), 1.0 / design["k"])
    seed = task["seed"]
    k = design["k"]
    identity = tuple(range(k))
    try:
        truth_model = StructuralModel(
            y=placeholder, **arrays, prior=task["truth_prior"]
        )
        truth = truth_model.sample_prior(seed)
        usage = truth_model.simulate_usage(truth, seed + 1)
        model = StructuralModel(y=usage, **arrays, prior=task["prior"])
        target = model.pack(truth)
        draws: list[np.ndarray] = []
        summaries: dict[str, list[float]] = {
            "tau_d": [],
            "alpha0": [],
            "delta_abs": [],
            "label_switch": [],
        }
        divergences = 0
        for chain in range(task["chains"]):
            run = model.sample(
                draws=task["draws"],
                warmup=task["warmup"],
                seed=seed * 100 + chain,
                target_accept=task["target_accept"],
            )
            divergences += int(run["divergences"])
            for index in range(int(run["log_tau_d"].size)):
                draw = {
                    key: run[key][index]
                    for key in (
                        "mu0",
                        "gamma",
                        "delta",
                        "log_tau_d",
                        "zeta",
                        "log_alpha0",
                    )
                }
                # The marker mask is not permutation invariant, so the labels
                # are only exchangeable when every programme has the same
                # mask; otherwise the best match is recorded as a diagnostic
                # and the draw keeps its labels.
                permutation = match_structural_labels(draw, truth)
                summaries["label_switch"].append(float(permutation != identity))
                if task["exchangeable"]:
                    draw = permute_structural(draw, permutation)
                draws.append(model.pack(draw))
                summaries["tau_d"].append(float(np.exp(draw["log_tau_d"])))
                summaries["alpha0"].append(float(np.exp(draw["log_alpha0"])))
                summaries["delta_abs"].append(float(np.abs(draw["delta"]).mean()))
        draws = np.asarray(draws)
        tie_rng = np.random.default_rng(seed)
        ranks = [
            rank_statistic(draws[:, j], target[j], tie_rng)
            for j in range(draws.shape[1])
        ]
        coverage = {
            str(level): (
                lambda tail: (
                    (np.quantile(draws, tail, axis=0) <= target)
                    & (target <= np.quantile(draws, 1.0 - tail, axis=0))
                ).astype(float)
            )((1.0 - level) / 2.0)
            for level in COVERAGE_LEVELS
        }
        return {
            "seed": seed,
            "ranks": ranks,
            "coverage": coverage,
            "posterior": {
                "tau_d_median": float(np.median(summaries["tau_d"])),
                "alpha0_median": float(np.median(summaries["alpha0"])),
                "delta_abs_median": float(np.median(summaries["delta_abs"])),
                "label_switch_share": float(np.mean(summaries["label_switch"])),
            },
            "divergences": divergences,
        }
    except Exception as error:  # a failed fit is a sensitivity outcome
        return {"seed": seed, "error": f"{type(error).__name__}: {error}"}


# -- driver ------------------------------------------------------------------


def cells_for(
    hyperpriors: list[str], modes: tuple[str, ...]
) -> list[dict]:
    """One record per (hyperprior, mode, value), with the two priors."""
    cells = []
    for hyperprior in hyperpriors:
        model, key = HYPERPRIOR_KEY[hyperprior]
        for mode in modes:
            for value in GRID[hyperprior]:
                overrides = {key: float(value)}
                cells.append(
                    {
                        "hyperprior": hyperprior,
                        "value": float(value),
                        "model": model,
                        "mode": mode,
                        "prior": overrides,
                        "truth_prior": overrides if mode == "matched" else {},
                    }
                )
    return cells


def run_cell(cell: dict, args: argparse.Namespace) -> dict:
    """Run one cell and reduce it to a :class:`SensitivityRow` record."""
    if cell["model"] == "baseline":
        worker = _baseline_worker
        names = baseline_parameter_names(BASELINE_DESIGN)
        shared = {
            "design": BASELINE_DESIGN,
            "annotations": baseline_annotations(BASELINE_DESIGN),
        }
    else:
        worker = _structural_worker
        names = structural_names(STRUCTURAL_DESIGN)
        markers = np.asarray(STRUCTURAL_DESIGN["markers"], dtype=bool)
        shared = {
            "design": STRUCTURAL_DESIGN,
            "arrays": structural_arrays(STRUCTURAL_DESIGN),
            # labels are exchangeable only if every programme has the same mask
            "exchangeable": bool(np.all(markers == markers[0])),
        }
    tasks = [
        {
            **shared,
            "seed": args.seed * 1000 + simulation,
            "chains": args.chains,
            "draws": args.draws,
            "warmup": args.warmup,
            "maxdepth": args.maxdepth,
            "target_accept": args.target_accept,
            "prior": cell["prior"],
            "truth_prior": cell["truth_prior"],
        }
        for simulation in range(args.sims)
    ]
    print(
        f"  {cell['hyperprior']}={cell['value']:g} {cell['mode']}: "
        f"{len(tasks)} simulations on {args.jobs} workers",
        flush=True,
    )
    results = run_parallel(tasks, worker, args.jobs)
    completed = [result for result in results if "ranks" in result]
    failures = [result["error"] for result in results if "error" in result]
    if not completed:
        return {**cell, "failures": failures[:10], "error": "every fit failed"}
    ranks = np.asarray([result["ranks"] for result in completed])
    coverage = {
        str(level): np.mean(
            [result["coverage"][str(level)] for result in completed], axis=0
        )
        for level in COVERAGE_LEVELS
    }
    posterior = {
        name: np.asarray([result["posterior"][name] for result in completed])
        for name in completed[0]["posterior"]
    }
    row = summarise_cell(
        hyperprior=cell["hyperprior"],
        value=cell["value"],
        model=cell["model"],
        mode=cell["mode"],
        ranks=ranks,
        names=names,
        n_draws=args.chains * args.draws,
        coverage=coverage,
        posterior=posterior,
    )
    divergences = int(sum(result["divergences"] for result in completed))
    print(
        f"    rejected {row.rejected}/{row.n_parameters}, "
        f"95% coverage {row.coverage['0.95']:.3f}, "
        f"divergences {divergences}",
        flush=True,
    )
    return {
        **row.as_dict(),
        "prior": cell["prior"],
        "truth_prior": cell["truth_prior"],
        "simulations_completed": len(completed),
        "failures": failures[:10],
        "divergences": divergences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", default="all", help="comma separated: baseline,structural"
    )
    parser.add_argument(
        "--hyperpriors",
        default=",".join(GRID),
        help="comma separated subset of the documented grid names",
    )
    parser.add_argument("--modes", default="fixed,matched", help="fixed,matched")
    parser.add_argument("--sims", type=int, default=100)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maxdepth", type=int, default=8)
    parser.add_argument("--target-accept", type=float, default=0.9)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "docs/prior-sensitivity.json"
    )
    parser.add_argument("--table", type=Path, default=None, help="also write the Markdown table")
    args = parser.parse_args()

    if args.sims < 50:
        raise SystemExit("--sims must be at least 50 for the rank test to have power")
    _limit_threads()
    _load_core()
    only = (
        {"baseline", "structural"}
        if args.only == "all"
        else set(args.only.split(","))
    )
    hyperpriors = [name.strip() for name in args.hyperpriors.split(",") if name.strip()]
    unknown = sorted(set(hyperpriors) - set(GRID))
    if unknown:
        raise SystemExit(f"unknown hyperprior(s) {unknown}; documented: {sorted(GRID)}")
    modes = tuple(mode.strip() for mode in args.modes.split(",") if mode.strip())
    cells = [
        cell
        for cell in cells_for(hyperpriors, modes)
        if cell["model"] in only
    ]
    if not cells:
        raise SystemExit("no cell selected")
    started = time.time()
    rows = [run_cell(cell, args) for cell in cells]
    result = {
        "settings": {
            "sims": args.sims,
            "chains": args.chains,
            "draws": args.draws,
            "warmup": args.warmup,
            "maxdepth": args.maxdepth,
            "target_accept": args.target_accept,
            "seed": args.seed,
            "jobs": args.jobs,
            "modes": list(modes),
        },
        "designs": {
            "baseline": BASELINE_DESIGN,
            "structural": STRUCTURAL_DESIGN,
        },
        "grid": {name: list(GRID[name]) for name in hyperpriors},
        "note": (
            "fixed = truth from the model of record, only the inference prior "
            "moves (robustness, not SBC); matched = truth prior moves with it "
            "(proper SBC per cell)"
        ),
        "rows": rows,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.table:
        from lppr_dag.sensitivity import SensitivityRow

        table_rows = [
            SensitivityRow(
                hyperprior=row["hyperprior"],
                value=row["value"],
                model=row["model"],
                mode=row["mode"],
                simulations=row["simulations"],
                rejected=row["rejected"],
                n_parameters=row["n_parameters"],
                block_rejected=row["block_rejected"],
                block_median_p=row["block_median_p"],
                median_p_value=row["median_p_value"],
                coverage=row["coverage"],
                posterior=row["posterior"],
            )
            for row in rows
            if "rejected" in row
        ]
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(markdown_table(table_rows) + "\n")
        print(f"wrote {args.table}", flush=True)
    print(f"wrote {args.out} in {result['elapsed_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
