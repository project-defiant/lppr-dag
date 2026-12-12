"""Assemble annotation terms from the raw downloads into matrix ``A``.

This module is the seam between ingestion (:mod:`lppr_dag.annotations`) and
the prior (:mod:`lppr_dag.prior`): it parses the pinned raw files, maps GO
symbols onto the frozen gene order, and returns the sparse matrix together
with the counts needed to document coverage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .annotations import (
    AnnotationMatrix,
    build_annotation_matrix,
    go_term_genes,
    parse_gaf,
    parse_go_obo,
    parse_reactome,
    reactome_term_genes,
    read_gene_order,
    symbol_to_ensembl,
)

__all__ = ["BuildResult", "build_annotations", "DEFAULT_GO_NAMESPACES", "DEFAULT_GUARD_TERMS"]

DEFAULT_GO_NAMESPACES = (
    "biological_process",
    "cellular_component",
    "molecular_function",
)

# Broad compartments that confound enrichment: a programme dominated by
# mitochondrial or ribosomal genes would otherwise load on every child term.
DEFAULT_GUARD_TERMS = ("GO:0005739", "GO:0005840")


@dataclass(frozen=True)
class BuildResult:
    """Annotation matrix plus the counts that document its construction."""

    matrix: AnnotationMatrix
    stats: Mapping[str, int]


def build_annotations(
    gene_order_path: Path | str,
    raw_dir: Path | str,
    *,
    reactome_filename: str = "Ensembl2Reactome_All_Levels.txt",
    obo_filename: str = "go-basic.obo",
    gaf_filename: str = "goa_human.gaf.gz",
    hgnc_filename: str = "hgnc_complete_set.txt",
    go_namespaces: Iterable[str] = DEFAULT_GO_NAMESPACES,
    propagate_go: bool = True,
    min_genes: int = 5,
    max_genes: int = 500,
    deduplicate: bool = True,
    guard_term_ids: Iterable[str] = (),
) -> BuildResult:
    """Parse every raw source and build the aligned annotation matrix.

    GO annotations are propagated to ``is_a`` ancestors by default (standard
    for GO gene sets); pass ``propagate_go=False`` for direct annotations only.
    HGNC is used when present to resolve symbols that the frozen gene order's
    ``gene_name`` column does not know.
    """
    raw_dir = Path(raw_dir)
    gene_order = read_gene_order(gene_order_path)
    reactome = parse_reactome(raw_dir / reactome_filename)
    obo = parse_go_obo(raw_dir / obo_filename)
    gaf = parse_gaf(raw_dir / gaf_filename)
    hgnc_path = raw_dir / hgnc_filename
    symbol_map = symbol_to_ensembl(gene_order, hgnc_path if hgnc_path.exists() else None)

    reactome_terms = list(reactome_term_genes(reactome))
    go_terms = list(
        go_term_genes(
            gaf,
            obo,
            symbol_map,
            namespaces=go_namespaces,
            propagate=propagate_go,
        )
    )

    known_go_ids = set(obo)
    known_go_ids.update(alt for term in obo.values() for alt in term.alt_ids)
    missing_go_terms = sum(1 for go_id in gaf if go_id not in known_go_ids)

    matrix = build_annotation_matrix(
        [*reactome_terms, *go_terms],
        gene_order,
        min_genes=min_genes,
        max_genes=max_genes,
        deduplicate=deduplicate,
        guard_term_ids=guard_term_ids,
    )
    stats = {
        "genes": len(gene_order.gene_ids),
        "reactome_terms": len(reactome_terms),
        "go_terms": len(go_terms),
        "go_annotations_missing_term": missing_go_terms,
        "symbols": len(symbol_map),
        "terms": len(matrix.terms),
        "n_genes_with_term": matrix.n_genes_with_term,
        **{f"coverage_{source}": count for source, count in matrix.coverage.items()},
    }
    return BuildResult(matrix=matrix, stats=stats)
