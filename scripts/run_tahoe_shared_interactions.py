#!/usr/bin/env python
"""Shared low-rank programme interactions on the scaled Tahoe subset.

Fits the shared-interaction model against M2 (diagonal) and M3 (full) on a
deterministic subset of Tahoe conditions, selects the rank r on the grid 1-3
by exact leave-one-fold-out elpd and reads out the synergy structure. Writes
``docs/tahoe-shared-interactions.md`` and ``docs/tahoe-shared-interactions.json``.

The sampler is the LPPR ``Level1Model`` extension (LPPR main, read-only); the
readout and the input construction are ``lppr_dag.shared_interactions`` in
this repository. Set ``LPPR_SRC`` to the LPPR ``src`` directory (and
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

The readout is run for several horseshoe scales (``estimated`` plus fixed
ones) and several chains each, because the interaction magnitude is
prior-conditional: the estimated global scale can shrink to zero in the
full-data posterior even when the shared parameterisation wins the LOO
comparison. Per scale it reports the tau posterior, its split R-hat and bulk
ESS, and the pooled interaction summary.

Usage:
    LPPR_SRC=/path/to/LPPR/main/src uv run python scripts/run_tahoe_shared_interactions.py
    ... --n-conditions 8 --n-folds 2 --draws 50 --warmup 100 --quick
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lppr_dag.paths import lppr_src
from lppr_dag.shared_interactions import (
    build_tahoe_inputs,
    bulk_ess,
    paired_elpd,
    row_folds,
    select_rank,
    split_rhat,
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
    """One chain of one readout scale in a worker process.

    Returns the raw shared factors (small) so the parent can pool the chains
    exactly, plus the tau draws and the sampler diagnostics.
    """
    from lppr.shared_interactions import fit_kind

    inputs, kind, sampler, chain = task
    start = time.time()
    draw = fit_kind(inputs, kind, **sampler)
    return {
        "kind": kind,
        "chain": int(chain),
        "seconds": time.time() - start,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "divergences": int(np.sum(draw["diverging"])),
        "log_tau_shared": np.asarray(draw["log_tau_shared"], float).tolist(),
        "shared_lambda": np.asarray(draw["shared_lambda"], float).tolist(),
        "shared_scores": np.asarray(draw["shared_scores"], float).tolist(),
    }


def _summarise_readout(
    chains: list[dict], k: int, level: float = 0.95, tau_fixed: bool = False
) -> dict:
    """Pool the chains of one readout scale into a summary."""
    log_tau = np.stack([np.asarray(c["log_tau_shared"], float) for c in chains])
    tau = np.exp(log_tau)
    alpha = (1.0 - level) / 2.0
    pooled = {
        "shared_lambda": np.concatenate(
            [np.asarray(c["shared_lambda"], float) for c in chains]
        ),
        "shared_scores": np.concatenate(
            [np.asarray(c["shared_scores"], float) for c in chains]
        ),
    }
    readout = synergy_readout(pooled, k, level=level)
    per_chain_max = []
    per_chain_excluding = []
    for c in chains:
        one = synergy_readout(
            {
                "shared_lambda": np.asarray(c["shared_lambda"], float),
                "shared_scores": np.asarray(c["shared_scores"], float),
            },
            k,
            level=level,
        )
        per_chain_max.append(float(np.abs(one["interaction_mean"]).max()))
        per_chain_excluding.append(
            int(
                sum(
                    1
                    for p, l, j, _v in one["top_pairs"]
                    if one["interaction_lo"][p][j][l] > 0
                    or one["interaction_hi"][p][j][l] < 0
                )
            )
        )
    n_excluding = sum(
        1
        for p, l, j, _v in readout["top_pairs"]
        if readout["interaction_lo"][p][j][l] > 0
        or readout["interaction_hi"][p][j][l] < 0
    )
    return {
        "kind": chains[0]["kind"],
        "chains": len(chains),
        "seconds": [c["seconds"] for c in chains],
        "max_rss_mb": max(c["max_rss_mb"] for c in chains),
        "divergences": [c["divergences"] for c in chains],
        "tau": {
            "median": float(np.median(tau)),
            "lo": float(np.quantile(tau, alpha)),
            "hi": float(np.quantile(tau, 1.0 - alpha)),
            "fixed": bool(tau_fixed),
            "rhat": (
                split_rhat(log_tau) if len(chains) >= 2 and not tau_fixed else None
            ),
            "ess": bulk_ess(log_tau) if len(chains) >= 2 and not tau_fixed else None,
        },
        "max_abs_interaction": float(np.abs(readout["interaction_mean"]).max()),
        "max_abs_interaction_per_chain": per_chain_max,
        "n_top_excluding_zero_per_chain": per_chain_excluding,
        "n_top_excluding_zero": int(n_excluding),
        "n_top": len(readout["top_pairs"]),
        "top_pairs": readout["top_pairs"],
        "score_mean": readout["score_mean"].tolist(),
        "score_lo": readout["score_lo"].tolist(),
        "score_hi": readout["score_hi"].tolist(),
        "interaction_mean": readout["interaction_mean"].tolist(),
        "interaction_lo": readout["interaction_lo"].tolist(),
        "interaction_hi": readout["interaction_hi"].tolist(),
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


def _verdict(diff: dict, first: str, second: str) -> str:
    """Signed verdict of a paired difference: a positive value favours ``first``."""
    value = diff["difference"]
    if abs(value) <= 2 * diff["se"]:
        return "no evidence"
    winner = first if value > 0 else second
    return f"favours {winner} at two standard errors"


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
        "**Reading the comparison:** higher elpd is better. A paired "
        "difference is written as `first - second`, so a positive value "
        "favours the first model; the verdict is 'no evidence' unless the "
        "difference exceeds two standard errors.",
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
            lines.append(
                f"- {kind} - {base}: {diff['difference']:+.2f} "
                f"(se {diff['se']:.2f}) - {_verdict(diff, kind, base)}"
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
            f"{synergy['chains']} chains per scale ({synergy['sampler']}), pooled "
            "exactly. tau is the horseshoe global scale; R-hat and bulk ESS are "
            "rank-normalised split diagnostics on log tau across the chains. "
            "The interaction summary pools the chains of one scale.",
            "",
            "| scale | tau median [95%] | R-hat | bulk ESS | max \\|interaction\\| | top entries excluding 0 | divergences |",
            "|---|---|---|---|---|---|---|",
        ]
        for scale, rec in synergy["scales"].items():
            tau = rec["tau"]
            rhat = f"{tau['rhat']:.3f}" if tau["rhat"] is not None else "-"
            ess = f"{tau['ess']:.0f}" if tau["ess"] is not None else "-"
            lines.append(
                f"| {scale} | {tau['median']:.3g} [{tau['lo']:.3g}, {tau['hi']:.3g}] | "
                f"{rhat} | {ess} | "
                f"{rec['max_abs_interaction']:.3g} | "
                f"{rec['n_top_excluding_zero']}/{rec['n_top']} | "
                f"{sum(rec['divergences'])} |"
            )
        lines += [
            "",
            "Per-chain max |interaction| (the pooled value above is the mean over "
            "the pooled draws, not the mean of these):",
            "",
        ]
        for scale, rec in synergy["scales"].items():
            per_chain = ", ".join(f"{v:.3g}" for v in rec["max_abs_interaction_per_chain"])
            lines.append(f"- `{scale}`: [{per_chain}]")
        for scale, rec in synergy["scales"].items():
            lines += [
                "",
                f"### Strongest entries at scale `{scale}`",
                "",
                "| perturbation | source l | outcome j | interaction | 95% interval |",
                "|---|---|---|---|---|",
            ]
            for p, l, j, value in rec["top_pairs"]:
                lo = rec["interaction_lo"][p][j][l]
                hi = rec["interaction_hi"][p][j][l]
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
        "--readout-scales",
        default="estimated",
        help="comma-separated horseshoe scales of the readout ('estimated' or a number)",
    )
    parser.add_argument("--readout-chains", type=int, default=3)
    parser.add_argument(
        "--out-md", type=Path, default=ROOT / "docs/tahoe-shared-interactions.md"
    )
    parser.add_argument(
        "--out-json", type=Path, default=ROOT / "docs/tahoe-shared-interactions.json"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    src = lppr_src()
    if src is None:
        raise SystemExit(
            "LPPR_SRC is not set: point it at the LPPR src directory that "
            "provides lppr.shared_interactions (see README)"
        )
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    if args.quick:
        args.n_conditions = 3
        args.draws = 10
        args.warmup = 20
        args.kinds = "shared:1"
        args.readout_scales = "estimated"
        args.readout_chains = 1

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
        rank = payload["selected_rank"]
        readout_sampler = {
            **sampler,
            "draws": 2 * args.draws,
            "warmup": 2 * args.warmup,
            "seed": args.seed + 100,
        }
        scales = [s.strip() for s in args.readout_scales.split(",") if s.strip()]
        flat = []
        for scale in scales:
            kind = f"shared:{rank}" if scale == "estimated" else f"shared:{rank}:{scale}"
            for chain in range(args.readout_chains):
                chain_sampler = {**readout_sampler, "seed": readout_sampler["seed"] + chain}
                flat.append((scale, (inputs, kind, chain_sampler, chain)))
        results: dict[str, list[dict]] = {scale: [] for scale in scales}
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(flat))) as pool:
            for (scale, _task), out in zip(flat, pool.map(_synergy_task, [t for _, t in flat])):
                results[scale].append(out)
                print(
                    f"readout {out['kind']} chain {out['chain']}: "
                    f"{out['seconds']:.0f} s, {out['divergences']} divergences",
                    flush=True,
                )
        payload["synergy"] = {
            "sampler": readout_sampler,
            "chains": args.readout_chains,
            "scales": {
                scale: _summarise_readout(
                    chains, inputs["k"], tau_fixed=scale != "estimated"
                )
                for scale, chains in results.items()
            },
        }
        summary = payload["synergy"]["scales"]
        estimated = summary.get("estimated")
        fixed = {s: v for s, v in summary.items() if s != "estimated"}
        diff = payload["vs_full"].get(f"shared:{rank}", {})
        if estimated is not None:
            tau = estimated["tau"]
            if tau["rhat"] is not None:
                collapse = (
                    f"At the estimated scale the tau posterior is "
                    f"{tau['median']:.3g} [{tau['lo']:.3g}, {tau['hi']:.3g}] "
                    f"(R-hat {tau['rhat']:.2f}, ESS {tau['ess']:.0f}) and the "
                    f"interaction is max |interaction| = "
                    f"{estimated['max_abs_interaction']:.1e}."
                )
            else:
                collapse = (
                    f"At the estimated scale the interaction is max "
                    f"|interaction| = {estimated['max_abs_interaction']:.1e}."
                )
        else:
            collapse = ""
        if fixed:
            strongest = max(fixed.items(), key=lambda kv: kv[1]["max_abs_interaction"])
            fixed_text = (
                f" At fixed scales the interaction is prior-conditional: the "
                f"largest is at scale {strongest[0]} "
                f"(max |interaction| = {strongest[1]['max_abs_interaction']:.3g}, "
                f"{strongest[1]['n_top_excluding_zero']}/{strongest[1]['n_top']} "
                "top entries exclude zero)."
            )
        else:
            fixed_text = ""
        payload["interpretation"] = (
            f"The rank grid selects r = {rank}. {collapse}{fixed_text} "
            "The LOO gain of the shared parameterisation over M3 "
            f"({diff.get('difference', float('nan')):+.1f}, se "
            f"{diff.get('se', float('nan')):.1f}) is about the shared low-rank "
            "response, which regularises the per-perturbation response matrix; "
            "it is not evidence that the interaction scores are non-zero. The "
            "readout magnitudes are set by the prior scale, so only their "
            "structure is interpretable, and the fixed-scale summaries are "
            "illustrations, not data-selected values."
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    args.out_md.write_text(_render(payload))
    print(f"wrote {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
