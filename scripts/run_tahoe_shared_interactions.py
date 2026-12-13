#!/usr/bin/env python
"""Shared low-rank programme interactions on the scaled Tahoe subset.

Fits the shared-interaction model against M2 (diagonal) and M3 (full) on a
deterministic subset of Tahoe conditions, selects the rank r on the grid 1-3
by exact leave-one-fold-out elpd and reads out the synergy structure of the
selected rank. Writes ``docs/tahoe-shared-interactions.md`` and
``docs/tahoe-shared-interactions.json``.

The sampler is the LPPR ``Level1Model`` extension (LPPR main, read-only); the
readout and the input construction are ``lppr_dag.shared_interactions`` in
this repository. Set ``PYTHONPATH`` to the LPPR main ``src`` directory (and
``PYTHONDONTWRITEBYTECODE=1`` so the read-only worktree is never written).

Protocol
--------
- Unit of inference: the (well, cell line) pseudobulk row. ``y`` is the
  observed programme composition, ``x`` the DMSO reference composition of the
  same cell line (estimated once per line from every control well), ``t`` the
  activity, ``pert`` the (compound, dose) condition and ``target`` the
  compound (doses of one compound share a target mean).
- Folds are stratified within condition (round-robin over each condition's
  rows), so a held-out row's condition is always seen in training - a whole
  new condition would sit at the prior mean interaction and could never be
  credited to the shared-interaction model.
- Exact LOO means a refit per fold and the held-out predictive density
  ``logsumexp(ll) - log S`` from the fold posterior, not PSIS.
- Kinds are fitted in parallel worker processes; each worker records its own
  runtime and peak RSS.

Usage:
    PYTHONPATH=/path/to/LPPR/main/src uv run python scripts/run_tahoe_shared_interactions.py
    ... --n-conditions 8 --n-folds 2 --draws 50 --warmup 100 --quick
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lppr_dag.shared_interactions import (
    build_tahoe_inputs,
    paired_elpd,
    row_folds,
    select_rank,
    synergy_readout,
)

ROOT = Path(__file__).resolve().parents[1]

RANKS = (1, 2, 3)
LOAD_KEYS = (
    "y",
    "x",
    "activity",
    "compound",
    "dose",
    "cell_line",
    "well",
    "is_control",
    "plate",
)


def _fit_task(task) -> tuple[str, dict]:
    """Exact LOO of one model kind in a worker process."""
    from lppr.shared_interactions import exact_loo

    kind, inputs, folds, sampler = task
    start = time.time()
    try:
        out = exact_loo(inputs, kind, folds, **sampler)
        out["elpd_folds"] = np.asarray(out["elpd_folds"], float).tolist()
        out["n_rows_folds"] = [int(v) for v in out["n_rows_folds"]]
        out["elpd"] = float(out["elpd"])
    except Exception as exc:  # recorded, not hidden
        out = {"error": str(exc)}
    out["seconds"] = time.time() - start
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return kind, out


def _synergy_task(task) -> dict:
    """Full-data fit and synergy readout in a worker process."""
    from lppr.shared_interactions import fit_kind

    inputs, kind, sampler, k = task
    start = time.time()
    draws = fit_kind(inputs, kind, **sampler)
    readout = synergy_readout(draws, k)
    return {
        "kind": kind,
        "seconds": time.time() - start,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "divergences": int(np.sum(draws["diverging"])),
        "score_mean": readout["score_mean"].tolist(),
        "score_lo": readout["score_lo"].tolist(),
        "score_hi": readout["score_hi"].tolist(),
        "top_pairs": readout["top_pairs"],
        "interaction_lo": readout["interaction_lo"].tolist(),
        "interaction_hi": readout["interaction_hi"].tolist(),
        "max_abs_interaction": float(np.abs(readout["interaction_mean"]).max()),
    }


def _compare(payload: dict, base: str) -> dict:
    els = payload["loo"]
    out = {}
    for kind, rec in els.items():
        if kind == base or "elpd_folds" not in rec or "elpd_folds" not in els.get(base, {}):
            continue
        out[kind] = paired_elpd(
            np.asarray(rec["elpd_folds"]), np.asarray(els[base]["elpd_folds"])
        )
    return out


def _render(payload: dict) -> str:
    cfg = payload["config"]
    lines = [
        "# Shared low-rank programme interactions on Tahoe-100M",
        "",
        f"Subset: {cfg['n_rows']} rows of {cfg['n_pert']} conditions from "
        f"{cfg['n_plates']} plates ({cfg['plate_labels']}); k = {cfg['k']} "
        f"programmes. Folds: {cfg['n_folds']} stratified within condition; "
        "exact leave-one-fold-out elpd.",
        "",
        f"Sampler: {cfg['sampler']} (draws, warmup, target acceptance, seed).",
        "",
        "The interaction is `Delta_p = Q L C_p Q^T` added to the shared "
        "response, with a horseshoe on the scores of each perturbation and an "
        "estimated global scale.",
        "",
        "## Exact LOO comparison",
        "",
        "| model | elpd | per-fold | seconds | peak RSS (MB) |",
        "|---|---|---|---|---|",
    ]
    for kind, rec in payload["loo"].items():
        if "elpd" not in rec:
            lines.append(f"| {kind} | FAILED: {rec.get('error', '')} | | | |")
            continue
        folds = ", ".join(f"{v:.1f}" for v in rec["elpd_folds"])
        lines.append(
            f"| {kind} | {rec['elpd']:.2f} | {folds} | {rec['seconds']:.0f} | "
            f"{rec['max_rss_mb']:.0f} |"
        )
    for base, title in (("full", "M3 (full response)"), ("diag", "M2 (diagonal response)")):
        lines += ["", f"### Paired differences against {title}", ""]
        for kind, diff in payload[f"vs_{base}"].items():
            sig = (
                " - evidence at the two-standard-error rule"
                if abs(diff["difference"]) > 2 * diff["se"]
                else " - no evidence"
            )
            lines.append(
                f"- {kind}: {diff['difference']:+.2f} (se {diff['se']:.2f}){sig}"
            )
    lines += ["", "## Rank selection", "", f"- selected rank: {payload['selected_rank']}", ""]
    synergy = payload.get("synergy", {})
    if synergy:
        labels = ", ".join(
            f"{i} = {label}"
            for i, label in enumerate(payload["config"]["perturbation_labels"])
        )
        lines += [
            "## Synergy readout",
            "",
            f"Perturbations: {labels}.",
            "",
            f"Full-data fit at the selected rank ({synergy['kind']}), "
            f"{synergy['seconds']:.0f} s, peak RSS {synergy['max_rss_mb']:.0f} MB, "
            f"{synergy['divergences']} divergences. `interaction[p, j, l]` is the "
            "extra change of programme `j` caused by the state along programme "
            "`l` in perturbation `p`; the score is the Frobenius norm. Intervals "
            "are equal-tailed 95% posterior intervals.",
            "",
            "| perturbation | score | 95% interval |",
            "|---|---|---|",
        ]
        for p, (mean, lo, hi) in enumerate(
            zip(synergy["score_mean"], synergy["score_lo"], synergy["score_hi"])
        ):
            lines.append(f"| {p} | {mean:.4f} | [{lo:.4f}, {hi:.4f}] |")
        lines += [
            "",
            "| perturbation | source l | outcome j | interaction | 95% interval |",
            "|---|---|---|---|---|",
        ]
        for p, l, j, value in synergy["top_pairs"]:
            lo = synergy["interaction_lo"][p][j][l]
            hi = synergy["interaction_hi"][p][j][l]
            lines.append(
                f"| {p} | {l} | {j} | {value:+.4f} | [{lo:+.4f}, {hi:+.4f}] |"
            )
        lines += ["", "## Interpretation", "", payload["interpretation"]]
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/processed/tahoe.npz")
    parser.add_argument("--n-conditions", type=int, default=8)
    parser.add_argument("--n-folds", type=int, default=2)
    parser.add_argument("--draws", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--target-accept", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument(
        "--kinds",
        default="diag,full,shared:1,shared:2,shared:3",
        help="comma-separated model kinds",
    )
    parser.add_argument(
        "--out-md", type=Path, default=ROOT / "docs/tahoe-shared-interactions.md"
    )
    parser.add_argument(
        "--out-json", type=Path, default=ROOT / "docs/tahoe-shared-interactions.json"
    )
    parser.add_argument(
        "--readout-scale",
        type=float,
        default=None,
        help="fix the horseshoe scale of the synergy readout (default: estimate it)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.n_conditions = 3
        args.draws = 10
        args.warmup = 20
        args.kinds = "shared:1"

    with np.load(args.prepared, allow_pickle=False) as archive:
        prepared = {key: archive[key] for key in LOAD_KEYS if key in archive}
    inputs = build_tahoe_inputs(prepared, args.n_conditions)
    folds = row_folds(inputs, args.n_folds)
    sampler = {
        "draws": args.draws,
        "warmup": args.warmup,
        "target_accept": args.target_accept,
        "seed": args.seed,
    }
    payload = {
        "config": {
            "prepared": str(args.prepared.relative_to(ROOT))
            if args.prepared.is_relative_to(ROOT)
            else str(args.prepared),
            "n_conditions_requested": args.n_conditions,
            "n_pert": inputs["n_pert"],
            "n_target": inputs["n_target"],
            "n_rows": int(inputs["y"].shape[0]),
            "rows_per_condition": inputs["rows_per_condition"],
            "k": inputs["k"],
            "n_folds": args.n_folds,
            "sampler": sampler,
            "perturbation_labels": inputs["perturbation_labels"],
            "compound_labels": inputs["compound_labels"],
            "plate_labels": sorted(set(prepared["plate"].tolist())),
            "n_plates": int(len(set(prepared["plate"].tolist()))),
        },
        "loo": {},
    }
    if args.resume and args.out_json.exists():
        payload = json.loads(args.out_json.read_text())
    kinds = [k for k in args.kinds.split(",") if k and k not in payload["loo"]]
    tasks = [(kind, inputs, folds, sampler) for kind in kinds]
    if tasks:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as pool:
            for kind, out in pool.map(_fit_task, tasks):
                payload["loo"][kind] = out
                print(f"{kind}: {out.get('elpd', out.get('error'))} ({out['seconds']:.0f} s)", flush=True)
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(json.dumps(payload, indent=2, default=float) + "\n")

    rank_elpd = {
        int(kind.split(":")[1]): np.asarray(rec["elpd_folds"])
        for kind, rec in payload["loo"].items()
        if kind.startswith("shared:") and "elpd_folds" in rec
    }
    payload["selected_rank"] = select_rank(rank_elpd) if rank_elpd else 0
    payload["vs_full"] = _compare(payload, "full")
    payload["vs_diag"] = _compare(payload, "diag")

    if payload["selected_rank"]:
        synergy_sampler = {
            **sampler,
            "draws": 2 * args.draws,
            "warmup": 2 * args.warmup,
            "seed": args.seed + 100,
        }
        readout_kind = f"shared:{payload['selected_rank']}"
        if args.readout_scale is not None:
            readout_kind += f":{args.readout_scale:g}"
        with ProcessPoolExecutor(max_workers=1) as pool:
            synergy = pool.submit(
                _synergy_task,
                (inputs, readout_kind, synergy_sampler, inputs["k"]),
            ).result()
        payload["synergy_sampler"] = synergy_sampler
        payload["synergy"] = synergy
        score = np.asarray(synergy["score_mean"])
        dominant = int(np.argmax(score))
        others = np.delete(score, dominant)
        n_evidence = sum(
            1
            for p, l, j, _v in synergy["top_pairs"]
            if synergy["interaction_lo"][p][j][l] > 0
            or synergy["interaction_hi"][p][j][l] < 0
        )
        diff = payload["vs_full"].get(f"shared:{payload['selected_rank']}", {})
        scale_note = (
            f" The readout is at the fixed horseshoe scale "
            f"{payload['synergy']['kind'].split(':')[2]}, not the estimated "
            "one: the estimated-scale full-data fit collapsed the interaction "
            "to zero, so the fixed scale is a sensitivity check, not a "
            "data-selected value."
            if payload["synergy"]["kind"].count(":") == 2
            else ""
        )
        payload["interpretation"] = (
            f"The rank grid selects r = {payload['selected_rank']}. The "
            f"strongest entries are on perturbation {dominant} (max "
            f"|interaction| = {synergy['max_abs_interaction']:.2e}; {n_evidence} "
            f"of {len(synergy['top_pairs'])} strongest entries have a 95% "
            f"interval excluding zero) and perturbation {dominant}'s synergy "
            f"score is {score[dominant]:.3f} against "
            f"{others.min():.3f}-{others.max():.3f} for the others. The "
            "estimated-scale fit against M3 gives "
            f"{diff.get('difference', float('nan')):+.1f} (se "
            f"{diff.get('se', float('nan')):.1f}) in exact LOO." + scale_note
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    args.out_md.write_text(_render(payload))
    print(f"wrote {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
