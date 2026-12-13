#!/usr/bin/env python
"""Prepare the Tahoe-100M subset and assess its interaction power.

Reads the downloaded metadata and expression shards (data/raw/tahoe,
git-ignored), aggregates them per (well, cell line), projects the pseudobulks
onto the frozen K562 programme basis and writes the prepared tensors
(data/processed/tahoe.npz) plus a JSON record. The power assessment uses the
full sample metadata (all 14 plates) and the prepared subset; its small
summary is committed as docs/tahoe-power.json.

The scaling table re-estimates the interaction noise edge on the rows of the
first 1, 2, ... plates of the prepared subset, so the change of the edge with
the number of plates is explicit.

Usage:
    uv run python scripts/prepare_tahoe.py
    uv run python scripts/prepare_tahoe.py --min-cells 50
"""

from __future__ import annotations

import os

# OpenBLAS starts one thread per core for the tiny 12-column NNLS systems and
# is much slower than one thread when called per pseudobulk row. Keep a
# caller-provided setting if there is one.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lppr_dag.fetch import sha256_file
from lppr_dag.paths import raw_root
from lppr_dag.tahoe import (
    ACCESSION,
    LICENCE,
    filter_plates,
    interaction_noise,
    parse_drug_conc,
    power_assessment,
    prepare_tahoe,
    replicate_variability,
)

ROOT = Path(__file__).resolve().parents[1]


def _rel(path: Path) -> str:
    """Path relative to the repository root when it lies inside it."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _scaling(prepared: dict, plates: list[str]) -> list[dict]:
    """Edge and replicate sd after each additional plate."""
    condition = np.array(
        [f"{c}@{d:g}" for c, d in zip(prepared["compound"], prepared["dose"])]
    )
    rows = []
    for n in range(1, len(plates) + 1):
        subset = np.isin(prepared["plate"], plates[:n])
        noise = interaction_noise(
            prepared["y"][subset],
            prepared["cell_line"][subset],
            condition[subset],
        )
        replicate = replicate_variability(
            prepared["y"][subset],
            prepared["cell_line"][subset],
            condition[subset],
        )
        active_rep = np.array(
            [
                r
                for r, p in zip(
                    [q["sd"] for q in replicate["programmes"]], noise["programmes"]
                )
                if p["active"] and r is not None
            ]
        )
        n_conditions = int(np.unique(condition[subset]).shape[0])
        rows.append(
            {
                "plates": n,
                "plate_labels": plates[:n],
                "wells": int(np.unique(prepared["well"][subset]).shape[0]),
                "rows": int(subset.sum()),
                "conditions": n_conditions,
                "median_sd_active": noise["median_sd_active"],
                "median_edge_active": noise["median_edge_active"],
                "n_above_edge": int(
                    sum(p["n_above_edge"] for p in noise["programmes"])
                ),
                "top_singular_max": float(
                    max(p["top_singular"] for p in noise["programmes"])
                ),
                "replicate_df": replicate["df"],
                "replicate_median_sd_active": (
                    float(np.median(active_rep)) if active_rep.size else None
                ),
                "replicate_implied_edge_active": (
                    float(
                        np.median(active_rep)
                        * (np.sqrt(noise["rows"]) + np.sqrt(n_conditions))
                    )
                    if active_rep.size
                    else None
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=raw_root() / "tahoe")
    parser.add_argument(
        "--frozen-order",
        type=Path,
        default=ROOT / "config/gene_order_k562_gwps.tsv",
    )
    parser.add_argument(
        "--basis", type=Path, default=ROOT / "data/processed/k562_guides.npz"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data/processed/tahoe.npz"
    )
    parser.add_argument(
        "--record", type=Path, default=ROOT / "data/processed/tahoe.json"
    )
    parser.add_argument(
        "--power", type=Path, default=ROOT / "docs/tahoe-power.json"
    )
    parser.add_argument("--min-cells", type=int, default=50)
    parser.add_argument("--floor", type=float, default=1e-6)
    parser.add_argument(
        "--exclude-plates",
        default="",
        help="comma-separated plate labels to drop before the power assessment",
    )
    parser.add_argument(
        "--from-prepared",
        type=Path,
        default=None,
        help="reuse a prepared npz (with --record) instead of re-aggregating",
    )
    args = parser.parse_args()

    frozen = pd.read_csv(args.frozen_order, sep="\t")
    basis = np.load(args.basis, allow_pickle=False)
    if args.from_prepared is not None:
        with np.load(args.from_prepared, allow_pickle=False) as archive:
            prepared = {key: archive[key] for key in archive.files}
        prepared["record"] = json.loads(args.record.read_text())
        aggregation_seconds = 0.0
    else:
        start = time.time()
        prepared = prepare_tahoe(
            args.raw_dir,
            frozen_gene_ids=frozen["gene_id"].tolist(),
            h_encoded=basis["h_encoded"],
            min_cells=args.min_cells,
            floor=args.floor,
        )
        aggregation_seconds = time.time() - start
    exclude = [p for p in args.exclude_plates.split(",") if p]
    if exclude:
        prepared = filter_plates(prepared, exclude)

    record = prepared["record"]
    record["seconds"] = {"aggregation_and_projection": aggregation_seconds}
    record["inputs"] = {
        "frozen_order": {
            "path": _rel(args.frozen_order),
            "sha256": sha256_file(args.frozen_order),
        },
        "basis": {
            "path": _rel(args.basis),
            "sha256": sha256_file(args.basis),
        },
        "metadata": {
            name: sha256_file(args.raw_dir / "metadata" / f"{name}.parquet")
            for name in (
                "sample_metadata",
                "gene_metadata",
                "drug_metadata",
                "cell_line_metadata",
            )
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        usage=prepared["usage"],
        y=prepared["y"],
        x=prepared["x"],
        active=prepared["active"],
        activity=prepared["activity"],
        is_control=prepared["is_control"],
        plate=np.array(prepared["plate"], dtype=str),
        well=np.array(prepared["well"], dtype=str),
        cell_line=np.array(prepared["cell_line"], dtype=str),
        cell_line_name=np.array(prepared["cell_line_name"], dtype=str),
        compound=np.array(prepared["compound"], dtype=str),
        dose=prepared["dose"],
        n_cells=prepared["n_cells"],
        total_counts=prepared["total_counts"],
    )
    record["outputs"] = {args.out.name: sha256_file(args.out)}

    # --- power assessment -------------------------------------------------
    sample_metadata = pd.read_parquet(
        args.raw_dir / "metadata" / "sample_metadata.parquet"
    )
    n_lines = int(np.unique(prepared["cell_line"]).shape[0])
    power = power_assessment(
        sample_metadata, n_cell_lines=n_lines, k=record["projection"]["k"]
    )

    # Per-cell counts of the prepared subset: the well is the replicate unit.
    wells = pd.DataFrame({"well": prepared["well"], "n_cells": prepared["n_cells"]})
    cells_per_well = wells.groupby("well")["n_cells"].sum()
    power["plate_subset"] = {
        "plates": record["n_plates"],
        "plate_labels": record["plate"],
        "wells": record["n_wells"],
        "cell_lines": n_lines,
        "rows": record["n_rows"],
        "cells": record["n_cells_used"],
        "cells_per_well": {
            "min": int(cells_per_well.min()),
            "median": float(cells_per_well.median()),
            "max": int(cells_per_well.max()),
        },
        "cells_per_row": record["cells_per_row"],
    }

    # Data-driven per-entry noise of the interaction on the prepared subset.
    condition = np.array(
        [f"{c}@{d:g}" for c, d in zip(prepared["compound"], prepared["dose"])]
    )
    noise = interaction_noise(prepared["y"], prepared["cell_line"], condition)
    power["interaction"]["noise"] = {
        "source": "MAD residual sd of the additive (cell line + condition) model on the prepared subset",
        "n_active": noise["n_active"],
        "median_sd": noise["median_sd"],
        "median_edge": noise["median_edge"],
        "median_sd_active": noise["median_sd_active"],
        "median_edge_active": noise["median_edge_active"],
        "per_programme_active": [p["active"] for p in noise["programmes"]],
        "per_programme_sd": [p["sd"] for p in noise["programmes"]],
        "per_programme_edge": [p["edge"] for p in noise["programmes"]],
        "per_programme_top_singular": [
            p["top_singular"] for p in noise["programmes"]
        ],
        "per_programme_above_edge": [p["n_above_edge"] for p in noise["programmes"]],
        "n_above_edge": int(sum(p["n_above_edge"] for p in noise["programmes"])),
    }

    # Replicate wells of the same (cell line, condition): DMSO wells are
    # replicated on every plate, and replicated compounds appear across plates.
    replicate = replicate_variability(
        prepared["y"], prepared["cell_line"], condition
    )
    replicate_sd = [p["sd"] for p in replicate["programmes"]]
    n_cond_plate = int(np.unique(condition).shape[0])
    active_rep = np.array(
        [
            r
            for r, p in zip(replicate_sd, noise["programmes"])
            if p["active"] and r is not None
        ]
    )
    power["replicate_variability"] = {
        "source": "pooled within-(cell line, condition) sd of replicate wells on the prepared subset",
        "n_groups": replicate["n_groups"],
        "n_replicated_groups": replicate["n_replicated_groups"],
        "df": replicate["df"],
        "median_sd": replicate["median_sd"],
        "median_sd_active": float(np.median(active_rep)) if active_rep.size else None,
        "per_programme_sd": replicate_sd,
        "implied_edge_active": (
            float(np.median(active_rep) * (np.sqrt(n_lines) + np.sqrt(n_cond_plate)))
            if active_rep.size
            else None
        ),
        "note": (
            "Within-subset line x well estimate from replicate wells of the "
            "same (cell line, condition); a lower bound for compound wells "
            "that are not replicated"
        ),
    }

    # Edge as a function of the number of plates.
    plates = record["plate"]
    power["scaling"] = {
        "source": "interaction noise re-estimated on the rows of the first N plates",
        "per_plate_count": _scaling(prepared, plates),
    }

    # K562 anchor: one context, so the context x perturbation interaction has
    # no identified rank there; guides per target give the within-context
    # replication.
    target_index = basis["target_index"]
    guides_per_target = np.bincount(target_index[target_index >= 0])
    power["k562"] = {
        "contexts": 1,
        "rank_bound_context_interaction": 0,
        "guides": int(basis["x"].shape[0]),
        "targets": int(guides_per_target.shape[0]),
        "guides_per_target": {
            "one": int((guides_per_target == 1).sum()),
            "two_or_more": int((guides_per_target >= 2).sum()),
        },
    }

    args.power.parent.mkdir(parents=True, exist_ok=True)
    args.power.write_text(json.dumps(power, indent=2, sort_keys=True) + "\n")
    record["power"] = {
        "path": _rel(args.power),
        "sha256": sha256_file(args.power),
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    print(f"wrote {args.out}, {args.record} and {args.power}")
    print(
        f"plates {record['plate']}: {record['n_wells']} wells x "
        f"{record['n_cell_lines']} lines = {record['n_rows']} rows from "
        f"{record['n_cells_used']} cells ({aggregation_seconds:.0f} s)"
    )
    print(
        f"genes matched {record['n_genes_matched']}/{record['n_genes_basis']} "
        f"(missing zero-filled: {record['n_genes_missing']})"
    )
    print(
        f"full design: {power['n_wells']} wells, {power['n_compounds']} compounds, "
        f"{power['n_conditions']} conditions, wells/condition median "
        f"{power['wells_per_condition']['median']:g}"
    )
    print(
        f"interaction: rank bound {power['interaction']['rank_bound']}, "
        f"observations {power['interaction']['observations']}, "
        f"active programmes {noise['n_active']}/{len(noise['programmes'])}, "
        f"median active noise sd {noise['median_sd_active']:.2e}, "
        f"edge {noise['median_edge_active']:.2e}, "
        f"above edge {power['interaction']['noise']['n_above_edge']}"
    )
    print(
        f"replicate wells ({power['replicate_variability']['n_replicated_groups']} "
        f"groups, {power['replicate_variability']['df']} df): median active sd "
        f"{power['replicate_variability']['median_sd_active']:.2e}, implied edge "
        f"{power['replicate_variability']['implied_edge_active']:.2e}"
    )
    for row in power["scaling"]["per_plate_count"]:
        print(
            f"  {row['plates']} plates: {row['conditions']} conditions, "
            f"{row['rows']} rows, edge {row['median_edge_active']:.3e}, "
            f"above edge {row['n_above_edge']}, replicate sd "
            f"{row['replicate_median_sd_active']}"
        )


if __name__ == "__main__":
    main()
