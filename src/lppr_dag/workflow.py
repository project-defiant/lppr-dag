"""The seven-step Bayesian-workflow gate, as far as this stage can run it.

Steps and their evidence in this worktree:

1. **Prior predictive** - :func:`prior_predictive` draws parameters from the
   priors and then data from the model.
2. **Fake data** - ``tests/test_model.py::test_fit_improves_the_logp_and_recovers_the_loading_subspace``
   recovers a known loading from simulated counts.
3. **SBC** - powered SBC of the baseline NUTS sampler, recorded in
   ``docs/calibration.json`` (see ``scripts/run_calibration.py``).
4. **PPC** - :func:`posterior_predictive_check` plus the per-block
   composition/zero/activity checks in ``scripts/run_calibration.py``.
5. **Diagnostics** - finite-difference gradient tests in Rust and the
   rank-normalised R-hat / bulk / tail ESS table in ``docs/calibration.json``.
6. **Exact LOO** - :mod:`lppr_dag.loo`.
7. **Prior sensitivity** - :func:`prior_sensitivity`.

The table is recorded in ``docs/workflow.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from lppr_dag.model import (
    NovelModel,
    NovelPriors,
    State,
    fit_map,
    initial_state_from_residual,
    model_from_arrays,
)


@dataclass(frozen=True)
class PriorPredictive:
    """One draw from the prior predictive distribution."""

    residual: np.ndarray
    size_factor: np.ndarray
    treated: np.ndarray
    d_h: np.ndarray
    v: np.ndarray
    phi: float


def prior_predictive(
    rng: np.random.Generator,
    *,
    h0: np.ndarray,
    n_cells: int,
    n_treated: int,
    n_types: int,
    n_novel: int,
    priors: NovelPriors,
) -> PriorPredictive:
    """Draw parameters from the priors and then counts from the model."""
    h0 = np.asarray(h0, dtype=float)
    n_baseline, n_genes = h0.shape
    treated = np.zeros(n_cells, dtype=bool)
    treated[:n_treated] = True

    # Novelty spike-and-slab on the raw coordinates, then the projection.
    column_norm = np.sqrt((h0**2).sum(axis=0))
    max_norm = column_norm.max() if column_norm.size else 0.0
    novelty = 1.0 - column_norm / max_norm if max_norm > 0.0 else np.ones(n_genes)
    logit = np.log(priors.novelty_pi0 / (1.0 - priors.novelty_pi0))
    inclusion = 1.0 / (
        1.0 + np.exp(-(logit + priors.novelty_kappa * novelty))
    )
    raw = rng.normal(0.0, priors.novelty_slab, size=(n_novel, n_genes))
    raw *= rng.random((n_novel, n_genes)) < inclusion[None, :]
    q, _ = np.linalg.qr(h0.T)
    d_h = raw @ (np.eye(n_genes) - q @ q.T)

    cell_type = rng.integers(0, n_types, size=n_cells)
    baseline_usage = rng.dirichlet(np.ones(n_baseline), size=n_cells)
    nu0 = rng.normal(0.0, 0.5, n_novel)
    gamma1 = rng.normal(0.0, 0.5, size=(n_types, n_novel))
    beta = rng.normal(0.0, 0.5, size=(n_baseline, n_novel))
    eta = nu0 + gamma1[cell_type] + baseline_usage @ beta
    eta -= eta.max(axis=1, keepdims=True)
    mean = np.exp(eta)
    mean /= mean.sum(axis=1, keepdims=True)

    phi = float(np.exp(rng.normal(priors.phi_log_mean, priors.phi_log_sd)))
    size_factor = rng.uniform(0.5, 2.0, size=n_cells)
    v = np.zeros((n_cells, n_novel))
    for c in np.flatnonzero(treated):
        v[c] = rng.dirichlet(priors.dirichlet_concentration * mean[c])
    mu = size_factor[:, None] * (v @ d_h)
    mu = np.maximum(mu, 0.0)
    residual = np.zeros((n_cells, n_genes))
    residual[treated] = rng.negative_binomial(
        phi, phi / (phi + mu[treated]), size=(n_treated, n_genes)
    )
    return PriorPredictive(
        residual=residual,
        size_factor=size_factor,
        treated=treated,
        d_h=d_h,
        v=v,
        phi=phi,
    )


@dataclass(frozen=True)
class PpcResult:
    """Posterior predictive check of the fitted novel model."""

    observed: dict[str, float]
    replicated: dict[str, np.ndarray]
    p_values: dict[str, float]


def posterior_predictive_check(
    model: NovelModel,
    state: State,
    rng: np.random.Generator,
    *,
    n_rep: int = 100,
) -> PpcResult:
    """Simulate replicated residual counts at the MAP and compare statistics.

    Discrepancies are the mean, the variance and the fraction of zeros over
    treated entries.  The Bayesian p-value is ``P(T_rep >= T_obs)``; values
    near 0 or 1 flag a statistic the model does not reproduce.
    """
    residual, size_factor, treated = model.data()
    d_h = model.d_h(state.a)
    mu = size_factor[:, None] * (state.v @ d_h)
    mu = np.maximum(mu, 0.0)
    phi = state.phi
    observed_values = residual[treated].ravel()
    observed = {
        "mean": float(observed_values.mean()),
        "variance": float(observed_values.var()),
        "zero_fraction": float((observed_values == 0.0).mean()),
    }
    replicated: dict[str, list[float]] = {key: [] for key in observed}
    for _ in range(n_rep):
        draw = rng.negative_binomial(
            phi,
            phi / (phi + mu[treated]),
            size=(int(treated.sum()), residual.shape[1]),
        ).astype(float)
        replicated["mean"].append(float(draw.mean()))
        replicated["variance"].append(float(draw.var()))
        replicated["zero_fraction"].append(float((draw == 0.0).mean()))
    replicated_arrays = {key: np.asarray(values) for key, values in replicated.items()}
    p_values = {
        key: float(np.mean(replicated_arrays[key] >= observed[key]))
        for key in observed
    }
    return PpcResult(
        observed=observed,
        replicated=replicated_arrays,
        p_values=p_values,
    )


@dataclass(frozen=True)
class PriorSensitivityRun:
    """One refit under a changed prior."""

    slab_scale: float
    logp: float
    subspace_angle: float
    """Largest principal angle (degrees) to the first run's loading subspace."""


def prior_sensitivity(
    *,
    residual: np.ndarray,
    size_factor: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    n_novel: int,
    n_types: int,
    cell_type: np.ndarray,
    baseline_usage: np.ndarray,
    slab_scales: tuple[float, ...] = (0.5, 1.0, 2.0),
    seed: int = 0,
) -> list[PriorSensitivityRun]:
    """Refit under different novelty slab scales and compare the subspaces."""
    runs: list[PriorSensitivityRun] = []
    reference: np.ndarray | None = None
    included = np.ones((n_novel, np.asarray(h0).shape[1]), dtype=bool)
    for slab in slab_scales:
        priors = replace(NovelPriors(), novelty_slab=slab)
        model = model_from_arrays(
            residual=residual,
            size_factor=size_factor,
            treated=treated,
            h0=h0,
            n_novel=n_novel,
            n_types=n_types,
            priors=priors,
        )
        init = initial_state_from_residual(
            residual,
            treated,
            h0,
            n_novel,
            n_types,
            np.random.default_rng(seed),
        )
        fit = fit_map(model, init, cell_type, baseline_usage, included)
        d_h = model.d_h(fit.state.a, included)
        if reference is None:
            reference = d_h
            angle = 0.0
        else:
            q_ref, _ = np.linalg.qr(reference.T)
            q_run, _ = np.linalg.qr(d_h.T)
            cosines = np.linalg.svd(q_ref.T @ q_run, compute_uv=False)
            angle = float(
                np.degrees(np.arccos(np.clip(cosines.max(), -1.0, 1.0)))
            )
        runs.append(
            PriorSensitivityRun(
                slab_scale=slab,
                logp=fit.logp,
                subspace_angle=angle,
            )
        )
    return runs

from dataclasses import dataclass

STEPS: tuple[str, ...] = (
    "Prior predictive",
    "Fake data",
    "SBC",
    "PPC",
    "Diagnostics",
    "Exact LOO",
    "Prior sensitivity",
)

STATUSES: tuple[str, ...] = ("done", "partial", "deferred")


@dataclass(frozen=True)
class StepRecord:
    """What was done for one workflow step and where the evidence lives."""

    step: str
    status: str
    evidence: str
    notes: str = ""

    def __post_init__(self) -> None:
        if self.step not in STEPS:
            raise ValueError(f"unknown workflow step {self.step!r}")
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")


def table(records: list[StepRecord]) -> str:
    """Render the records as a Markdown table ordered like :data:`STEPS`."""
    by_step = {record.step: record for record in records}
    lines = [
        "| Step | Status | Evidence | Notes |",
        "| --- | --- | --- | --- |",
    ]
    for step in STEPS:
        record = by_step.get(step)
        if record is None:
            lines.append(f"| {step} | deferred | - | not recorded |")
        else:
            lines.append(
                f"| {step} | {record.status} | {record.evidence} | {record.notes} |"
            )
    return "\n".join(lines)


def default_records() -> list[StepRecord]:
    """The record of the baseline-programme task."""
    return [
        StepRecord(
            "Prior predictive",
            "done",
            "`crates/dag-core/tests/simulate.rs`, `docs/bayesian-workflow.json`",
            "Prior draws are valid simplices and the implied counts are finite.",
        ),
        StepRecord(
            "Fake data",
            "done",
            "`crates/dag-core/tests/sampler.rs`, `tests/test_reference.py`, "
            "`docs/bayesian-workflow.json`",
            "Planted H0 recovered by NUTS and by the NumPyro reference; "
            "gamma is scored as a double-centred contrast and is weakly "
            "identified on short chains.",
        ),
        StepRecord(
            "SBC",
            "done",
            "`scripts/run_calibration.py`, `docs/calibration.json`",
            "400 simulations from the prior with randomised tie-breaking: "
            "H0, eps0, gamma, phi0 and u_free are miscalibrated; mu0 and "
            "log_phi are not. The direction is a U-H0 ridge (H0/U/gamma/phi0 "
            "too wide, eps0 too narrow). A tighter alpha0 helps only when "
            "the truth prior is tightened with it, so it is not a fix.",
        ),
        StepRecord(
            "PPC",
            "done",
            "`docs/calibration.json`",
            "Composition ILR mean/dispersion, zero fraction and activity on "
            "the Kang panel: all four blocks reject at p < 0.05.",
        ),
        StepRecord(
            "Diagnostics",
            "done",
            "`docs/calibration.json`",
            "4 chains x 600 draws after 1,000 warm-up on the Kang panel: 469 "
            "divergences; rank-normalised R-hat < 1.01 and bulk/tail ESS > 400 "
            "fail for U, u_free, gamma, mu0 and phi0 (counted over free "
            "coordinates), pass for log_phi, and hold for the median "
            "H0/eps0 coordinate. Per-parameter values are in the record.",
        ),
        StepRecord(
            "Exact LOO",
            "partial",
            "`scripts/run_loo.py`, `docs/loo.json`",
            "Exact leave-one-cell-out on the synthetic panel (one refit per "
            "cell, latent U integrated by Monte Carlo) and PSIS-LOO with "
            "Pareto-k on the Kang panel; exact LOO on the real panel is "
            "deferred because it needs one refit per held-out cell.",
        ),
        StepRecord(
            "Prior sensitivity",
            "done",
            "`docs/bayesian-workflow.json`",
            "Two slab scales compared by the cosine of the H0 posterior mean.",
        ),
    ]
