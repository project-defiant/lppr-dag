"""H1: joint (orthogonality + novelty) vs sequential NMF vs unconstrained.

Simulated full counts ``Y = s (U H0 + V dH)`` with one novel programme
(``L = 1``), sparse ``H0`` and a positive ``dH`` on genes outside the
baseline support (the feasibility limitation of a single signed programme,
see docs/decisions.md #9 in the novel stage).  Each estimator is scored on
the same truth:

- subspace angle between the estimated novel loading and ``dH``;
- matched correlation of the loading and of the usage;
- spike-and-slab mask precision/recall when the indicators are updated;
- exact LOO of the joint model vs the sequential baseline;
- rotation: the likelihood is invariant under a combined H0/dH rotation but
  the novelty prior is not.

Run from the repository root::

    uv run python experiments/e3-novel/scripts/h1_comparison.py
"""

from __future__ import annotations

import argparse

import numpy as np

from common import auroc, import_core, max_angle, summarise, write_results  # noqa: F401

import lppr_dag.model as M
import lppr_dag.sequential as S
import lppr_dag.identifiability as I
import lppr_dag.loo as L
from lppr_dag.residual import project_onto_h0

GENES = 40
N_CELLS = 90
N_TREATED = 66
N_TYPES = 3
PHI = 10.0
H0_BLOCK = slice(0, 15)
DH_BLOCK = slice(16, 30)


def problem(seed: int):
    """Simulated residual stage: sparse H0, a positive dH outside its support.

    The residual is simulated directly (as in the unit fixtures).  With
    ``L = 1`` and ``V > 0`` the mean ``s V dH`` has the sign of ``dH``, so a
    full-count simulation with baseline noise on H0 genes would make the
    joint model infeasible; that is the L = 1 limitation recorded in the
    report, not something this experiment can fix.
    """
    from lppr_dag.simulate import simulate_novel

    rng = np.random.default_rng(seed)
    h0 = np.zeros((3, GENES))
    h0[0, 0:8] = rng.gamma(2.0, 1.0, 8)
    h0[1, 4:12] = rng.gamma(2.0, 1.0, 8)
    h0[2, 8:15] = rng.gamma(2.0, 1.0, 7)
    d_h = np.zeros((1, GENES))
    d_h[0, DH_BLOCK] = rng.gamma(2.0, 1.0, DH_BLOCK.stop - DH_BLOCK.start)
    simulation = simulate_novel(
        rng,
        h0=h0,
        d_h=d_h,
        n_cells=N_CELLS,
        n_treated=N_TREATED,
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
    }


def _fit_joint(problem, *, n_novel, h0, residual, update, seeds, priors=None):
    priors = priors or M.NovelPriors()
    model = M.model_from_arrays(
        residual=residual,
        size_factor=problem["size_factor"],
        treated=problem["treated"],
        h0=h0,
        n_novel=n_novel,
        n_types=N_TYPES,
        priors=priors,
    )
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        init = M.initial_state_from_residual(
            residual, problem["treated"], h0, n_novel, N_TYPES, rng, scale=0.3
        )
        baseline_usage = (
            problem["u"] if h0.shape[0] else np.zeros((N_CELLS, 0))
        )
        fit = M.fit_map(
            model,
            init,
            problem["cell_type"],
            baseline_usage,
            np.ones((n_novel, GENES), dtype=bool),
            M.FitConfig(max_iter=400),
            update_inclusion=update,
            spike_scale=0.3,
            n_em=4,
        )
        results.append((model, fit))
    return results


def _scores(estimated, truth, usage, true_usage, treated):
    from lppr_dag.identifiability import match_programmes

    _, correlations = match_programmes(estimated, truth)
    assignment, usage_correlation = match_programmes(
        usage[treated].T, true_usage[treated].T
    )
    return {
        "angle": max_angle(estimated, truth),
        "abs_correlation": float(np.abs(correlations).mean()),
        "usage_correlation": float(np.abs(usage_correlation).mean()),
        "usage_assignment": assignment,
    }


def rotation_prior(seed: int, model: M.NovelModel, fit, problem) -> dict:
    """Likelihood invariance and novelty-prior preference under a rotation.

    The rotation mixes one baseline row into the novel row and the matching
    usage columns, so ``U H0 + V dH`` is unchanged.  It is evaluated on full
    counts simulated from the same truth, because this stage's likelihood
    only sees ``V dH``; the point is the split between ``H0`` and ``dH``.
    """
    rng = np.random.default_rng(seed + 100)
    d_h = model.d_h(fit.state.a, fit.included)
    loadings = np.vstack([problem["h0"], d_h])
    usage = np.hstack([problem["u"], fit.state.v])
    mu = problem["size_factor"][:, None] * (usage @ loadings)
    full_counts = rng.negative_binomial(PHI, PHI / (PHI + mu))
    angle = 0.25
    rotated_loadings, rotated_usage = I.combined_rotation(
        loadings, usage, angle=angle, rng=np.random.default_rng(seed)
    )
    rotated_d_h = rotated_loadings[3:]
    likelihood = I.loading_loglik(
        full_counts, problem["size_factor"], loadings, usage, PHI
    )
    rotated_likelihood = I.loading_loglik(
        full_counts, problem["size_factor"], rotated_loadings, rotated_usage, PHI
    )
    pi = model.inclusion_probabilities()
    slab = model.novelty_slab

    def novelty_logp(loadings_row):
        included = np.abs(loadings_row) > 1e-8
        total = 0.0
        for gene, keep in enumerate(included):
            if keep:
                total += np.log(pi[gene]) - 0.5 * np.log(2 * np.pi * slab**2)
                total -= 0.5 * loadings_row[gene] ** 2 / slab**2
            else:
                total += np.log1p(-pi[gene])
        return float(total)

    return {
        "angle": angle,
        "likelihood": float(likelihood),
        "rotated_likelihood": float(rotated_likelihood),
        "likelihood_difference": float(rotated_likelihood - likelihood),
        "novelty_logp": novelty_logp(d_h[0]),
        "rotated_novelty_logp": novelty_logp(rotated_d_h[0]),
        "orthogonality_before": float(np.abs(d_h @ problem["h0"].T).max()),
        "orthogonality_after": float(np.abs(rotated_d_h @ problem["h0"].T).max()),
    }


def mask_scores(mask: np.ndarray, truth: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool).reshape(np.shape(truth))
    true_support = np.abs(truth) > 1e-8
    true_zero = ~true_support
    return {
        "sensitivity": float(mask[true_support].mean()),
        "specificity": float((~mask[true_zero]).mean()),
        "precision": float(true_support[mask].mean()) if mask.any() else 0.0,
        "n_included": int(mask.sum()),
        "n_true": int(true_support.sum()),
    }


def run_seed(seed: int) -> dict:
    p = problem(seed)
    projection = project_onto_h0(p["counts"], p["size_factor"], p["h0"])
    residual = projection.residual
    fit_seeds = [10 + seed, 20 + seed, 30 + seed]

    record: dict = {"seed": seed, "estimators": {}}

    # Joint: orthogonality + novelty prior, indicators updated by hard EM.
    joint = _fit_joint(
        p, n_novel=1, h0=p["h0"], residual=residual, update=True, seeds=fit_seeds
    )
    joint_scores = []
    joint_masks = []
    for model, fit in joint:
        d_h = model.d_h(fit.state.a, fit.included)
        scores = _scores(d_h, p["d_h"], fit.state.v, p["v"], p["treated"])
        scores["mask"] = mask_scores(fit.included, p["d_h"])
        scores["phi"] = float(fit.state.phi)
        joint_scores.append(scores)
        joint_masks.append(fit.included.ravel())
    record["estimators"]["joint"] = {
        "runs": joint_scores,
        "summary": {
            key: summarise([run[key] for run in joint_scores])
            for key in ("angle", "abs_correlation", "usage_correlation")
        },
    }
    frequencies = np.mean(joint_masks, axis=0)
    credible = frequencies >= 0.6
    record["estimators"]["joint"]["credible_set"] = mask_scores(credible, p["d_h"])
    record["estimators"]["joint"]["mask_frequency"] = frequencies.tolist()

    # Orthogonality only: no novelty prior, fixed all-included mask.
    orth = _fit_joint(
        p,
        n_novel=1,
        h0=p["h0"],
        residual=residual,
        update=False,
        seeds=fit_seeds,
        priors=M.NovelPriors(novelty_kappa=0.0, novelty_pi0=0.5),
    )
    record["estimators"]["orthogonality_only"] = {
        "runs": [
            _scores(model.d_h(fit.state.a, fit.included), p["d_h"], fit.state.v, p["v"], p["treated"])
            for model, fit in orth
        ]
    }

    # Unconstrained: no H0 at all, no orthogonality and no novelty update.
    unconstrained = _fit_joint(
        p,
        n_novel=1,
        h0=np.zeros((0, GENES)),
        residual=p["counts"],
        update=False,
        seeds=fit_seeds,
        priors=M.NovelPriors(novelty_kappa=0.0, novelty_pi0=0.5),
    )
    unconstrained_scores = []
    for model, fit in unconstrained:
        d_h = model.d_h(fit.state.a, fit.included)
        q, _ = np.linalg.qr(p["h0"].T)
        novel_part = d_h @ (np.eye(GENES) - q @ q.T)
        unconstrained_scores.append(
            _scores(novel_part, p["d_h"], fit.state.v, p["v"], p["treated"])
        )
    record["estimators"]["unconstrained"] = {
        "runs": unconstrained_scores,
        "summary": {
            key: summarise([run[key] for run in unconstrained_scores])
            for key in ("angle", "abs_correlation", "usage_correlation")
        },
    }

    # Sequential NMF on the residual.
    sequential = S.fit_sequential(
        p["counts"], p["size_factor"], p["treated"], p["h0"], 1, seed=seed
    )
    record["estimators"]["sequential"] = _scores(
        sequential.d_h, p["d_h"], sequential.v, p["v"], p["treated"]
    )

    # Rotation: likelihood flat, novelty prior not.
    model, fit = joint[0]
    record["rotation"] = rotation_prior(seed, model, fit, p)

    # Exact LOO over every held-out treated cell (joint vs sequential).
    loo_joint = L.exact_loo_joint(
        residual=residual,
        size_factor=p["size_factor"],
        treated=p["treated"],
        h0=p["h0"],
        n_novel=1,
        n_types=N_TYPES,
        priors=M.NovelPriors(),
        cell_type=p["cell_type"],
        baseline_usage=p["u"],
        config=M.FitConfig(max_iter=150),
        seed=seed,
    )
    loo_sequential = L.exact_loo_sequential(
        counts=p["counts"],
        size_factor=p["size_factor"],
        treated=p["treated"],
        h0=p["h0"],
        n_novel=1,
        seed=seed,
    )
    record["loo"] = {
        "joint_total": loo_joint.total,
        "sequential_total": loo_sequential.total,
        "difference": loo_joint.total - loo_sequential.total,
        "joint_wins": int(np.sum(loo_joint.loglik > loo_sequential.loglik)),
        "n_folds": int(loo_joint.n_folds),
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    import_core()
    records = [run_seed(seed) for seed in args.seeds]

    def flat(name: str, metric: str) -> list[float]:
        out = []
        for record in records:
            entry = record["estimators"][name]
            runs = entry["runs"] if isinstance(entry, dict) and "runs" in entry else [entry]
            out.extend(run[metric] for run in runs)
        return out

    summary = {
        "configuration": {
            "genes": GENES,
            "cells": N_CELLS,
            "treated": N_TREATED,
            "n_types": N_TYPES,
            "phi": PHI,
            "h0_block": [H0_BLOCK.start, H0_BLOCK.stop],
            "dh_block": [DH_BLOCK.start, DH_BLOCK.stop],
            "seeds": args.seeds,
            "fit_restarts_per_estimator": 3,
        },
        "runs": records,
        "aggregate": {
            metric: {
                name: summarise(flat(name, metric))
                for name in (
                    "joint",
                    "orthogonality_only",
                    "unconstrained",
                    "sequential",
                )
            }
            for metric in ("angle", "abs_correlation", "usage_correlation")
        }
        | {
            "loo": {
                "difference": summarise([r["loo"]["difference"] for r in records]),
                "joint_wins": int(sum(r["loo"]["joint_wins"] for r in records)),
                "n_folds": int(sum(r["loo"]["n_folds"] for r in records)),
            },
            "rotation": {
                "max_abs_likelihood_difference": float(
                    max(abs(r["rotation"]["likelihood_difference"]) for r in records)
                ),
                "novelty_prior_prefers_fit": int(
                    sum(
                        r["rotation"]["novelty_logp"] > r["rotation"]["rotated_novelty_logp"]
                        for r in records
                    )
                ),
                "n": len(records),
            },
        },
    }
    path = write_results({"H1": summary})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
