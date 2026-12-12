"""H4: masked projector, spike enforcement, gradient, noise levels.

Four checks of the constrained kernel and one of its usability:

- ``masked_projector``: with a dense, overlapping ``H0`` and random masks,
  ``dH H0^T`` stays zero and excluded entries stay exactly zero, including
  when the mask hides genes that H0 needs (pseudo-inverse path) and when H0
  is rank deficient.
- ``spike_enforcement``: changing the raw coordinate of an excluded entry
  does not change ``dH`` at all, for any magnitude.
- ``gradient``: finite differences of the joint log density against the
  analytic gradient, with a non-trivial mask.
- ``noise_levels``: MAP recovery of a known ``dH`` for a grid of dispersion
  values and size-factor scales.
- ``mask_feasibility``: as the mask gets tighter on a dense H0, the initial
  negative-binomial mean eventually becomes infeasible; the fraction where
  it is feasible is recorded.

Run from the repository root::

    uv run python experiments/e3-novel/scripts/h4_robustness.py
"""

from __future__ import annotations

import numpy as np

from common import import_core, max_angle, summarise, write_results

import lppr_dag.model as M
from lppr_dag.simulate import simulate_novel

GENES = 30
N_BASELINE = 3


def dense_h0(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 1.0, (N_BASELINE, GENES))


def random_mask(rng: np.random.Generator, rows: int, fraction: float) -> np.ndarray:
    return rng.random((rows, GENES)) < fraction


def masked_projector(seeds: range) -> dict:
    records = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        h0 = dense_h0(seed)
        if seed % 3 == 0:
            h0[2] = h0[0]  # rank deficient basis
        model = M.model_from_arrays(
            residual=np.zeros((4, GENES)),
            size_factor=np.ones(4),
            treated=np.ones(4, dtype=bool),
            h0=h0,
            n_novel=2,
            n_types=1,
            priors=M.NovelPriors(),
        )
        for fraction in (1.0, 0.6, 0.3):
            included = random_mask(rng, 2, fraction)
            a = rng.normal(size=(2, GENES))
            d_h = model.d_h(a, included)
            records.append(
                {
                    "seed": seed,
                    "rank_deficient_h0": bool(seed % 3 == 0),
                    "included_fraction": float(included.mean()),
                    "max_orthogonality_violation": float(np.abs(d_h @ h0.T).max()),
                    "max_excluded_entry": float(
                        np.abs(d_h[~included]).max(initial=0.0)
                    ),
                }
            )
    return {
        "runs": records,
        "max_orthogonality_violation": max(
            r["max_orthogonality_violation"] for r in records
        ),
        "max_excluded_entry": max(r["max_excluded_entry"] for r in records),
    }


def spike_enforcement(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    h0 = dense_h0(seed)
    included = random_mask(rng, 1, 0.5)
    model = M.model_from_arrays(
        residual=np.zeros((2, GENES)),
        size_factor=np.ones(2),
        treated=np.ones(2, dtype=bool),
        h0=h0,
        n_novel=1,
        n_types=1,
        priors=M.NovelPriors(),
    )
    a = rng.normal(size=(1, GENES))
    reference = model.d_h(a, included)
    changes = []
    for index in np.flatnonzero(~included[0])[:5]:
        moved = a.copy()
        moved[0, index] = 1e3
        changes.append(float(np.abs(model.d_h(moved, included) - reference).max()))
    return {"n_excluded_moved": len(changes), "max_change": max(changes, default=0.0)}


def gradient_check(seed: int = 1) -> dict:
    """Finite differences against the analytic gradient on a feasible state.

    The state is built from :func:`simulate_novel` (positive ``dH`` outside
    the sparse ``H0`` support, Dirichlet ``V``), so ``logp`` is finite.  A
    state that is not feasible makes every gradient entry zero and every
    finite difference NaN; that is an error here, not a pass.
    """
    rng = np.random.default_rng(seed)
    h0 = np.zeros((2, 36))
    h0[0, 0:8] = rng.gamma(2.0, 1.0, 8)
    h0[1, 4:12] = rng.gamma(2.0, 1.0, 8)
    d_h = np.zeros((1, 36))
    d_h[0, 16:28] = rng.gamma(2.0, 1.0, 12)
    sim = simulate_novel(
        rng, h0=h0, d_h=d_h, n_cells=6, n_treated=4, n_types=2, phi=10.0
    )
    included = np.ones((1, 36), dtype=bool)
    included[0, :12] = False  # H0 support: excluded, so dH stays positive
    model = M.model_from_arrays(
        residual=sim.residual,
        size_factor=sim.size_factor,
        treated=sim.treated,
        h0=h0,
        n_novel=1,
        n_types=2,
        priors=sim.priors,
    )
    state = M.State(
        a=sim.d_h.copy(),
        v=sim.v.copy(),
        phi=sim.phi,
        nu0=sim.nu0.copy(),
        gamma1=sim.gamma1.copy(),
        beta=sim.beta.copy(),
    )
    value, grad = model.logp_grad(
        state, sim.cell_type, sim.baseline_usage, included
    )
    if not np.isfinite(value):
        raise RuntimeError("gradient check state is not feasible: logp = -inf")

    eps = 1e-6
    errors = []
    # Perturb only coordinates where the state's dH is clearly positive:
    # elsewhere a perturbation can push the mean negative and make both the
    # density and the finite difference -inf/NaN.
    d_h_state = model.d_h(state.a, included)[0]
    for gene in np.argsort(-d_h_state)[:6]:
        plus, minus = state.a.copy(), state.a.copy()
        plus[0, gene] += eps
        minus[0, gene] -= eps
        fd = (
            model.logp(state.with_(a=plus), sim.cell_type, sim.baseline_usage, included)
            - model.logp(state.with_(a=minus), sim.cell_type, sim.baseline_usage, included)
        ) / (2 * eps)
        if not np.isfinite(fd):
            raise RuntimeError(f"non-finite finite difference for a[0, {gene}]: {fd}")
        errors.append(abs(fd - grad.a[0, gene]) / max(1.0, abs(fd), abs(grad.a[0, gene])))
    for cell in np.flatnonzero(sim.treated)[:4]:
        plus, minus = state.v.copy(), state.v.copy()
        plus[cell, 0] += eps
        minus[cell, 0] -= eps
        fd = (
            model.logp(state.with_(v=plus), sim.cell_type, sim.baseline_usage, included)
            - model.logp(state.with_(v=minus), sim.cell_type, sim.baseline_usage, included)
        ) / (2 * eps)
        if not np.isfinite(fd):
            raise RuntimeError(f"non-finite finite difference for v[{cell}, 0]: {fd}")
        errors.append(abs(fd - grad.v[cell, 0]) / max(1.0, abs(fd), abs(grad.v[cell, 0])))
    error = float(np.max(errors))
    return {
        "max_relative_error": error,
        "n_checks": len(errors),
        "logp": float(value),
        "eps": eps,
    }


def noise_levels(seeds: list[int]) -> dict:
    records = []
    for seed in seeds:
        for phi in (1.0, 5.0, 20.0, 100.0):
            for scale in (0.5, 1.0, 2.0):
                rng = np.random.default_rng(seed)
                h0 = np.zeros((2, 36))
                h0[0, 0:8] = rng.gamma(2.0, 1.0, 8)
                h0[1, 4:12] = rng.gamma(2.0, 1.0, 8)
                d_h = np.zeros((1, 36))
                d_h[0, 16:28] = rng.gamma(2.0, 1.0, 12)
                sim = simulate_novel(
                    rng, h0=h0, d_h=d_h, n_cells=70, n_treated=50, n_types=2, phi=phi
                )
                size_factor = sim.size_factor * scale
                residual = np.round(sim.residual * scale)
                model = M.model_from_arrays(
                    residual=residual,
                    size_factor=size_factor,
                    treated=sim.treated,
                    h0=h0,
                    n_novel=1,
                    n_types=2,
                    priors=M.NovelPriors(phi_log_mean=np.log(phi), phi_log_sd=1.0),
                )
                init = M.initial_state_from_residual(
                    residual,
                    sim.treated,
                    h0,
                    1,
                    2,
                    np.random.default_rng(seed),
                    scale=0.3,
                )
                try:
                    fit = M.fit_map(
                        model,
                        init,
                        sim.cell_type,
                        sim.baseline_usage,
                        np.ones((1, 36), dtype=bool),
                        M.FitConfig(max_iter=300),
                    )
                    angle = max_angle(model.d_h(fit.state.a, fit.included), d_h)
                    records.append(
                        {
                            "seed": seed,
                            "phi": phi,
                            "scale": scale,
                            "angle": angle,
                            "fitted_phi": float(fit.state.phi),
                            "status": "fitted",
                        }
                    )
                except ValueError as error:
                    records.append(
                        {
                            "seed": seed,
                            "phi": phi,
                            "scale": scale,
                            "status": "infeasible",
                            "error": str(error),
                        }
                    )
    summary = {}
    for phi in (1.0, 5.0, 20.0, 100.0):
        angles = [r["angle"] for r in records if r.get("phi") == phi and "angle" in r]
        summary[f"phi_{phi:g}"] = {
            "angle": summarise(angles) if angles else None,
            "n_infeasible": sum(
                1 for r in records if r.get("phi") == phi and r["status"] == "infeasible"
            ),
        }
    return {"runs": records, "by_phi": summary}


def mask_feasibility(seed: int = 0) -> dict:
    """How tight a mask on a dense H0 can the initial state survive, per L?"""
    rng = np.random.default_rng(seed)
    h0 = dense_h0(seed)
    n_cells = 40
    residual = rng.poisson(2.0, size=(n_cells, GENES)).astype(float)
    size_factor = np.ones(n_cells)
    treated = np.ones(n_cells, dtype=bool)
    cell_type = np.zeros(n_cells, dtype=int)
    baseline_usage = rng.dirichlet(np.ones(N_BASELINE), size=n_cells)
    records = {}
    for n_novel in (1, 2):
        records[f"L={n_novel}"] = {}
        for fraction in (1.0, 0.8, 0.6, 0.4, 0.2):
            included = random_mask(rng, n_novel, fraction)
            model = M.model_from_arrays(
                residual=residual,
                size_factor=size_factor,
                treated=treated,
                h0=h0,
                n_novel=n_novel,
                n_types=1,
                priors=M.NovelPriors(),
            )
            init = M.initial_state_from_residual(
                residual,
                treated,
                h0,
                n_novel,
                1,
                np.random.default_rng(seed),
                scale=0.3,
            )
            try:
                M.fit_map(
                    model,
                    init,
                    cell_type,
                    baseline_usage,
                    included,
                    M.FitConfig(max_iter=50),
                )
                records[f"L={n_novel}"][f"{fraction:.1f}"] = {"status": "feasible"}
            except ValueError as error:
                records[f"L={n_novel}"][f"{fraction:.1f}"] = {
                    "status": "infeasible",
                    "error": str(error),
                }
    return records


def main() -> None:
    import_core()
    results = {
        "configuration": {"genes": GENES, "n_baseline": N_BASELINE},
        "masked_projector": masked_projector(range(6)),
        "spike_enforcement": spike_enforcement(),
        "gradient": gradient_check(),
        "noise_levels": noise_levels([0, 1]),
        "mask_feasibility": mask_feasibility(),
    }
    path = write_results({"H4": results})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
