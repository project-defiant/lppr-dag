"""The seven-step Bayesian workflow record."""

from __future__ import annotations

from pathlib import Path

import pytest

from lppr_dag.workflow import STEPS, StepRecord, default_records, table


def test_table_lists_all_seven_steps():
    rendered = table(default_records())
    lines = rendered.strip().splitlines()
    assert len(lines) == 2 + len(STEPS)
    for step in STEPS:
        assert step in rendered
    assert len(STEPS) == 7


def test_unknown_step_or_status_is_rejected():
    with pytest.raises(ValueError):
        StepRecord("not a step", "done", "-")
    with pytest.raises(ValueError):
        StepRecord("PPC", "maybe", "-")


def test_records_are_unique_and_cover_the_gate():
    records = default_records()
    assert len({r.step for r in records}) == len(records)
    assert {r.step for r in records} == set(STEPS)


def test_workflow_doc_records_the_same_table():
    doc = Path("docs/bayesian-workflow.md")
    if not doc.exists():
        pytest.skip("workflow documentation not written yet")
    text = doc.read_text()
    for step in STEPS:
        assert step in text, f"{step} missing from docs/bayesian-workflow.md"
