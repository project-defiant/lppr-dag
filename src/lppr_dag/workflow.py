"""The seven-step Bayesian workflow gate for the baseline programme model.

Every stage of LPPR-DAG records the same gate (see ``docs/dag.md`` section 5):
prior predictive, fake data, simulation-based calibration (SBC), posterior
predictive checks (PPC), sampler diagnostics, exact LOO and prior
sensitivity. This module is the single source of the step names and renders
the record as a Markdown table.
"""

from __future__ import annotations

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
            "partial",
            "`scripts/run_baseline_diagnostics.py --sbc-sims`",
            "Rank test harness exists; only a handful of simulations is run, "
            "which has no power to detect miscalibration - no calibration "
            "claim is made.",
        ),
        StepRecord(
            "PPC",
            "done",
            "`docs/bayesian-workflow.json`",
            "Mean, variance and zero fraction per cell type and per donor.",
        ),
        StepRecord(
            "Diagnostics",
            "partial",
            "`docs/bayesian-workflow.json`",
            "Divergences and split R-hat / ESS after canonicalising the "
            "exchangeable programme labels. phi converges, but divergences "
            "remain and gamma does not reach R-hat < 1.01 / ESS > 400.",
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
