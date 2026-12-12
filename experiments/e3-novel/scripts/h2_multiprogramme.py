"""H2: multi-programme recovery (L > 1) and the triangular pin.

The truth has three novel programmes with deliberately different
recoverability: a strong isolated one, one overlapping it, and a weak one.
The joint model is fitted with ``L = 3`` from several restarts.  Because the
likelihood only identifies the novel *subspace*, individual rows are expected
to be rotated; the triangular pin then fixes a representative.  We report

- subspace angle (should be small if the subspace is recovered),
- per-row correlation with the truth before and after pinning,
- cross-restart agreement of the rows before and after pinning,
- admissibility of the pinned solution (negative usage fraction),
- the rotation orbit: likelihood is exactly flat, rows are not.

Run from the repository root::

    uv run python experiments/e3-novel/scripts/h2_multiprogramme.py
"""

from __future__ import annotations

import argparse

import numpy as np

from common import import_core, max_angle, summarise, write_results

import lppr_dag.model as M
from lppr_dag.identifiability import (
    loading_loglik,
    match_programmes,
    novel_rotation,
    pivot_genes,
    principal_angles,
    triangular_pin,
)
from lppr_dag.simulate import simulate_novel

GENES = 48
N_CELLS = 120
N_TREATED = 90
N_TYPES = 3
PHI = 10.0
L = 3


def problem(seed: int, configuration: str = "hard"):
    rng = np.random.default_rng(seed)
    h0 = np.zeros((2, GENES))
    h0[0, 0:8] = rng.gamma(2.0, 1.0, 8)
    h0[1, 6:14] = rng.gamma(2.0, 1.0, 8)
    d_h = np.zeros((L, GENES))
    if configuration == "hard":
        # Strong and isolated, overlapping with it, and weak and isolated.
        d_h[0, 16:24] = rng.gamma(2.0, 1.0, 8)
        d_h[1, 20:28] = 0.6 * rng.gamma(2.0, 1.0, 8)
        d_h[2, 32:40] = 0.25 * rng.gamma(2.0, 1.0, 8)
        n_cells, n_treated = N_CELLS, N_TREATED
    elif configuration == "clean":
        # Equal strength and disjoint supports: the best case.
        d_h[0, 16:22] = rng.gamma(2.0, 1.0, 6)
        d_h[1, 26:32] = rng.gamma(2.0, 1.0, 6)
        d_h[2, 36:42] = rng.gamma(2.0, 1.0, 6)
        n_cells, n_treated = 240, 200
    else:
        raise ValueError(f"unknown configuration {configuration}")
    simulation = simulate_novel(
        rng,
        h0=h0,
        d_h=d_h,
        n_cells=n_cells,
        n_treated=n_treated,
        n_types=N_TYPES,
        phi=PHI,
    )
    return {
        "rng": rng,
        "h0": h0,
        "d_h": d_h,
        "v": simulation.v,
        "u": simulation.baseline_usage,
        "treated": simulation.treated,
        "size_factor": simulation.size_factor,
        "cell_type": simulation.cell_type,
        "counts": simulation.residual,
        "priors": simulation.priors,
    }


def _pin_metrics(d_h_hat, v_hat, truth, pivots=None):
    assignment, correlations = match_programmes(d_h_hat, truth)
    pinned_d_h, pinned_v = triangular_pin(d_h_hat, v_hat, pivots=pivots)
    pinned_assignment, pinned_correlations = match_programmes(pinned_d_h, truth)
    treated = v_hat.sum(axis=1) > 0
    return {
        "subspace_angle": max_angle(d_h_hat, truth),
        "angles": principal_angles(d_h_hat, truth),
        "assignment": assignment,
        "correlations": correlations,
        "pinned_assignment": pinned_assignment,
        "pinned_correlations": pinned_correlations,
        "pinned_negative_fraction": float((pinned_v[treated] < 0).mean()),
        "pinned_row_sum_deviation": float(
            np.abs(pinned_v[treated].sum(axis=1) - 1.0).mean()
        ),
        "row_norms": np.linalg.norm(d_h_hat, axis=1),
        "pinned_row_norms": np.linalg.norm(pinned_d_h, axis=1),
        "pivots": pivots if pivots is not None else pivot_genes(d_h_hat),
        "pinned_d_h": pinned_d_h,
    }


def run_seed(seed: int, restarts: int, configuration: str = "hard") -> dict:
    p = problem(seed, configuration)
    model = M.model_from_arrays(
        residual=p["counts"],
        size_factor=p["size_factor"],
        treated=p["treated"],
        h0=p["h0"],
        n_novel=L,
        n_types=N_TYPES,
        priors=p["priors"],
    )
    included = np.ones((L, GENES), dtype=bool)
    fits = []
    for restart in range(restarts):
        rng = np.random.default_rng(100 * seed + restart)
        init = M.initial_state_from_residual(
            p["counts"], p["treated"], p["h0"], L, N_TYPES, rng, scale=0.3
        )
        fit = M.fit_map(
            model,
            init,
            p["cell_type"],
            p["u"],
            included,
            M.FitConfig(max_iter=500),
        )
        d_h = model.d_h(fit.state.a, included)
        fits.append((fit, d_h))

    oracle_pivots = (
        np.array([16, 24, 32])
        if configuration == "hard"
        else np.array([16, 26, 36])
    )
    records = []
    for fit, d_h in fits:
        records.append(
            {
                "data_driven": _pin_metrics(d_h, fit.state.v, p["d_h"]),
                "oracle_pivots": _pin_metrics(
                    d_h, fit.state.v, p["d_h"], oracle_pivots
                ),
                "phi": float(fit.state.phi),
                "logp": float(fit.logp),
            }
        )

    # Cross-restart agreement of individual rows, before and after pinning.
    pairwise = []
    for i in range(len(fits)):
        for j in range(i + 1, len(fits)):
            d_i, d_j = fits[i][1], fits[j][1]
            after_i = records[i]["data_driven"]["pinned_d_h"]
            after_j = records[j]["data_driven"]["pinned_d_h"]
            _, before = match_programmes(d_i, d_j)
            _, after = match_programmes(after_i, after_j)
            pairwise.append(
                {
                    "subspace_angle": float(principal_angles(d_i, d_j).max()),
                    "row_correlation_before": float(np.abs(before).min()),
                    "row_correlation_after": float(np.abs(after).min()),
                }
            )

    # Rotation orbit of the truth: likelihood exactly flat, rows differ.
    counts = p["counts"]
    rotated_d_h, rotated_v = novel_rotation(p["d_h"], p["v"], mixing=0.2)
    before_assignment, before = match_programmes(p["d_h"], p["d_h"])
    _, rotated = match_programmes(rotated_d_h, p["d_h"])
    pinned_rotated, _ = triangular_pin(rotated_d_h, rotated_v, pivots=oracle_pivots)
    pinned_truth, _ = triangular_pin(p["d_h"], p["v"], pivots=oracle_pivots)
    _, pinned_rotated_corr = match_programmes(pinned_rotated, p["d_h"])
    _, pinned_truth_corr = match_programmes(pinned_truth, p["d_h"])
    rotation = {
        "likelihood": loading_loglik(counts, p["size_factor"], p["d_h"], p["v"], PHI),
        "rotated_likelihood": loading_loglik(
            counts, p["size_factor"], rotated_d_h, rotated_v, PHI
        ),
        "row_correlation_before_pin": rotated,
        "row_correlation_after_pin": pinned_rotated_corr,
        "truth_row_correlation_after_pin": pinned_truth_corr,
    }
    return {
        "seed": seed,
        "runs": [{k: v for k, v in r.items()} for r in records],
        "pairwise": pairwise,
        "rotation": rotation,
    }


def build_summary(records: list[dict], args, configuration: str) -> dict:
    return {
        "configuration": {
            "configuration": configuration,
            "genes": GENES,
            "n_novel": L,
            "phi": PHI,
            "seeds": args.seeds,
            "restarts": args.restarts,
        },
        "runs": [
            {
                "seed": record["seed"],
                "runs": record["runs"],
                "pairwise": record["pairwise"],
                "rotation": record["rotation"],
            }
            for record in records
        ],
        "aggregate": {
            "subspace_angle": summarise(
                [run["data_driven"]["subspace_angle"] for record in records for run in record["runs"]]
            ),
            "angle_by_component": [
                summarise(
                    [
                        float(run["data_driven"]["angles"][l])
                        for record in records
                        for run in record["runs"]
                    ]
                )
                for l in range(L)
            ],
            "correlation_before_pin": summarise(
                [abs(run["data_driven"]["correlations"])[0] for record in records for run in record["runs"]]
            ),
            "correlation_after_pin": [
                summarise(
                    [abs(run["data_driven"]["pinned_correlations"])[l] for record in records for run in record["runs"]]
                )
                for l in range(L)
            ],
            "oracle_pivot_correlation_after_pin": [
                summarise(
                    [abs(run["oracle_pivots"]["pinned_correlations"])[l] for record in records for run in record["runs"]]
                )
                for l in range(L)
            ],
            "pinned_negative_fraction": summarise(
                [run["data_driven"]["pinned_negative_fraction"] for record in records for run in record["runs"]]
            ),
            "pairwise": {
                "subspace_angle": summarise(
                    [pair["subspace_angle"] for record in records for pair in record["pairwise"]]
                ),
                "row_correlation_before": summarise(
                    [pair["row_correlation_before"] for record in records for pair in record["pairwise"]]
                ),
                "row_correlation_after": summarise(
                    [pair["row_correlation_after"] for record in records for pair in record["pairwise"]]
                ),
            },
            "rotation": {
                "max_abs_likelihood_difference": float(
                    max(abs(r["rotation"]["rotated_likelihood"] - r["rotation"]["likelihood"]) for r in records)
                ),
                "row_correlation_before_pin": summarise(
                    [float(np.abs(r["rotation"]["row_correlation_before_pin"]).mean()) for r in records]
                ),
                "row_correlation_after_pin": summarise(
                    [float(np.abs(r["rotation"]["row_correlation_after_pin"]).mean()) for r in records]
                ),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument(
        "--configurations", nargs="+", default=["hard", "clean"],
        choices=["hard", "clean"],
    )
    args = parser.parse_args()
    import_core()
    outputs = {}
    for configuration in args.configurations:
        records = [
            run_seed(seed, args.restarts, configuration) for seed in args.seeds
        ]
        outputs[f"H2_{configuration}"] = build_summary(records, args, configuration)
    path = write_results(outputs)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
