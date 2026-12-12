#!/usr/bin/env python
"""Build the sparse annotation matrix ``A`` for the frozen LPPR gene order.

The raw downloads live in ``data/annotations/raw`` (see
``scripts/fetch_annotations.sh``); the matrix and a JSON summary are written
under ``data/annotations/processed``.  Neither directory is tracked by git.

Example:

    PYTHONPATH=src uv run python scripts/build_annotations.py \
        --gene-order /path/to/LPPR/config/gene_order_k562_gwps.tsv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lppr_dag.build import DEFAULT_GUARD_TERMS, DEFAULT_GO_NAMESPACES, build_annotations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-order", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/annotations"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--min-genes", type=int, default=5)
    parser.add_argument("--max-genes", type=int, default=500)
    parser.add_argument(
        "--guard-term",
        action="append",
        default=None,
        help=f"confounder term kept outside the size filter (default: {', '.join(DEFAULT_GUARD_TERMS)})",
    )
    parser.add_argument(
        "--namespace",
        action="append",
        default=None,
        help="GO namespace to keep (repeatable; default: all three aspects)",
    )
    parser.add_argument(
        "--no-propagate",
        action="store_true",
        help="use direct GO annotations instead of propagating to is_a ancestors",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="keep terms whose aligned gene sets are identical",
    )
    args = parser.parse_args()

    output = args.output or args.data_dir / "processed" / "annotations.npz"
    summary_path = args.summary or output.with_suffix(".summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    result = build_annotations(
        args.gene_order,
        args.data_dir / "raw",
        go_namespaces=tuple(args.namespace) if args.namespace else DEFAULT_GO_NAMESPACES,
        propagate_go=not args.no_propagate,
        min_genes=args.min_genes,
        max_genes=args.max_genes,
        deduplicate=not args.no_dedup,
        guard_term_ids=tuple(args.guard_term) if args.guard_term else DEFAULT_GUARD_TERMS,
    )
    result.matrix.save(output)
    summary = {
        **result.stats,
        "output": str(output),
        "min_genes": args.min_genes,
        "max_genes": args.max_genes,
        "propagate_go": not args.no_propagate,
        "deduplicate": not args.no_dedup,
        "guard_terms": list(args.guard_term) if args.guard_term else list(DEFAULT_GUARD_TERMS),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
