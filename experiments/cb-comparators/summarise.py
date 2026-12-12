#!/usr/bin/env python
"""Render the comparator benchmark results as Markdown.

Reads ``results.json`` next to this script and prints the tables that
``docs/comparator-benchmark.md`` embeds. Run after ``run_benchmark.py``:

    uv run python experiments/cb-comparators/summarise.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"

ORDER = ["m0", "cellot", "cellcap", "cinemaot", "dspin"]
KIND = {
    "m0": "baseline",
    "cellot": "predictive",
    "cellcap": "predictive",
    "cinemaot": "effect (bridged)",
    "dspin": "effect (bridged)",
}


def fmt(value: dict | None, metric: str = "mean") -> str:
    if not value or value.get(metric) is None:
        return "n/a"
    number = value[metric]
    if isinstance(number, float) and number != number:  # NaN
        return "n/a"
    return f"{number:.3f}"


def main() -> None:
    run = json.loads(RESULTS.read_text())
    dataset = run["dataset"]
    split = dataset["split"]
    print(
        f"Dataset: {dataset['name']}, {dataset['cells']} cells, "
        f"{dataset['genes_used']} of {dataset['genes_total']} genes "
        f"({dataset['hvg_selection']}).\n"
    )
    print(
        f"Split: {split['fraction_held_out']:.0%} of cells held out, seed "
        f"{split['seed']}, stratified by {split['stratified_by']} "
        f"({split['fit_cells']} fit / {split['held_out_cells']} held out, "
        f"{dataset['groups']} donor x cell-type groups scored).\n"
    )

    print("## Method status\n")
    print("| method | kind | status | groups | seconds | peak RSS (MB) | note |")
    print("|---|---|---|---|---|---|---|")
    for name in ORDER:
        record = run["methods"].get(name)
        if record is None:
            continue
        note = ""
        if record["status"] != "ran":
            note = record.get("error", "")
        elif record.get("n_missing"):
            note = f"{record['n_missing']} groups missing"
        print(
            f"| {name} | {KIND.get(name, '')} | {record['status']} | "
            f"{record.get('scores', {}).get('n_groups', 'n/a')} | "
            f"{record.get('seconds', 'n/a')} | "
            f"{record.get('peak_rss_mb', 'n/a')} | {note} |"
        )

    print("\n## Held-out shift (mean over groups, sd in brackets)\n")
    print(
        "| method | ctrl-ref rmse | ctrl-ref corr | ctrl-ref shift corr | "
        "centroid-ref shift corr | centroid-ref sign agreement |"
    )
    print("|---|---|---|---|---|---|")
    for name in ORDER:
        record = run["methods"].get(name)
        if record is None or record["status"] != "ran":
            continue
        row = [
            fmt(record.get("control_reference_rmse")),
            fmt(record.get("control_reference_corr")),
            fmt(record.get("control_reference_shift_corr")),
            fmt(record.get("centroid_reference_shift_corr")),
            fmt(record.get("centroid_reference_sign_agreement")),
        ]
        print(f"| {name} | " + " | ".join(row) + " |")

    print("\n## Calibration and uncertainty\n")
    print("| method | uncertainty output | coverage |")
    print("|---|---|---|")
    for name in ORDER:
        record = run["methods"].get(name)
        if record is None:
            continue
        print(
            f"| {name} | {record.get('uncertainty') or 'none'} | "
            f"{fmt(record.get('control_reference_coverage'))} |"
        )

    print("\n## Control-reference shift correlation by cell type\n")
    cell_types = sorted(
        {
            group["cell_type"]
            for record in run["methods"].values()
            for group in record.get("scores", {}).get("groups", [])
        }
    )
    header = "| method | " + " | ".join(f"type {t}" for t in cell_types) + " |"
    print(header)
    print("|" + "---|" * (len(cell_types) + 1))
    for name in ORDER:
        record = run["methods"].get(name)
        if record is None or record["status"] != "ran":
            continue
        values = {}
        for group in record["scores"]["groups"]:
            values.setdefault(group["cell_type"], []).append(
                group["control_reference"]["shift_corr"]
            )
        row = [
            fmt({"mean": float(np.nanmean(v))} if np.any(~np.isnan(v)) else None)
            for v in (values.get(t, [float("nan")]) for t in cell_types)
        ]
        print(f"| {name} | " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
