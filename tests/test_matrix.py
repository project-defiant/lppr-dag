"""Tests for the sparse gene x term annotation matrix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lppr_dag.annotations import (
    AnnotationMatrix,
    GeneOrder,
    TermGenes,
    build_annotation_matrix,
    read_gene_order,
)


GENE_ORDER_TSV = """\
position\tgene_id\tgene_name
1\tENSG00000000001\tAAA
2\tENSG00000000002\tBBB
3\tENSG00000000003\tCCC
4\tENSG00000000004\tDDD
5\tENSG00000000005\tEEE
6\tENSG00000000006\tFFF
7\tENSG00000000007\tGGG
8\tENSG00000000008\tHHH
9\tENSG00000000009\tIII
10\tENSG00000000010\tJJJ
"""


def _write_gene_order(tmp_path: Path) -> Path:
    path = tmp_path / "gene_order.tsv"
    path.write_text(GENE_ORDER_TSV)
    return path


def _term(
    term_id: str,
    genes: set[str],
    *,
    source: str = "go",
    name: str | None = None,
    aspect: str | None = None,
) -> TermGenes:
    return TermGenes(
        term_id=term_id,
        name=name or term_id,
        genes=frozenset(genes),
        source=source,
        aspect=aspect,
    )


def test_read_gene_order_preserves_order_and_names(tmp_path: Path) -> None:
    order = read_gene_order(_write_gene_order(tmp_path))

    assert order.gene_ids == tuple(f"ENSG000000000{i:02d}" for i in range(1, 11))
    assert order.gene_names == ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ")
    assert order.index["ENSG00000000005"] == 4


def test_read_gene_order_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "dupes.tsv"
    path.write_text(
        "position\tgene_id\tgene_name\n1\tENSG1\tA\n2\tENSG1\tB\n"
    )

    with pytest.raises(ValueError, match="duplicate"):
        read_gene_order(path)


def test_build_matrix_aligns_to_frozen_order_and_filters_by_size(tmp_path: Path) -> None:
    order = read_gene_order(_write_gene_order(tmp_path))
    genes = list(order.gene_ids)
    terms = [
        _term("T1", set(genes[0:5])),  # kept
        _term("T2", set(genes[0:3])),  # too small
        _term("T3", set(genes[0:6])),  # kept
        _term("T4", set(genes[0:4]) | {"ENSG_UNKNOWN"}),  # 4 mapped genes -> dropped
    ]

    A = build_annotation_matrix(terms, order, min_genes=5, max_genes=500)

    assert isinstance(A, AnnotationMatrix)
    assert A.gene_ids == order.gene_ids
    assert A.matrix.shape == (10, 2)
    assert [t.term_id for t in A.terms] == ["T1", "T3"]
    assert A.matrix.dtype == np.uint8
    dense = A.matrix.toarray()
    assert dense[0:5, 0].tolist() == [1, 1, 1, 1, 1]
    assert dense[5, 0] == 0
    assert dense[0:6, 1].tolist() == [1, 1, 1, 1, 1, 1]


def test_build_matrix_deduplicates_identical_gene_sets(tmp_path: Path) -> None:
    order = read_gene_order(_write_gene_order(tmp_path))
    genes = set(order.gene_ids[:5])
    terms = [
        _term("T2", genes, source="go"),
        _term("T1", genes, source="reactome"),
    ]

    A = build_annotation_matrix(terms, order, min_genes=5, max_genes=500)

    assert len(A.terms) == 1
    kept = A.terms[0]
    assert kept.term_id == "T1"
    assert kept.source == "reactome"
    assert kept.aliases == ("go:T2",)


def test_guard_terms_bypass_size_filter_and_win_deduplication(tmp_path: Path) -> None:
    order = read_gene_order(_write_gene_order(tmp_path))
    genes = set(order.gene_ids)
    terms = [
        _term("GO:SMALL", genes, source="go"),
        _term("GO:MITO", genes, source="go"),
    ]

    A = build_annotation_matrix(
        terms,
        order,
        min_genes=5,
        max_genes=500,
        guard_term_ids=("GO:MITO",),
    )

    assert len(A.terms) == 1
    assert A.terms[0].term_id == "GO:MITO"
    assert A.terms[0].aliases == ("go:GO:SMALL",)


def test_matrix_coverage_counts_genes_with_any_term(tmp_path: Path) -> None:
    order = read_gene_order(_write_gene_order(tmp_path))
    genes = list(order.gene_ids)
    terms = [
        _term("T1", set(genes[0:5])),
        _term("T2", set(genes[3:8])),
    ]

    A = build_annotation_matrix(terms, order, min_genes=5, max_genes=500)

    assert A.n_genes_with_term == 8
    assert A.coverage["go"] == 8
    assert A.coverage["reactome"] == 0


def test_matrix_roundtrip(tmp_path: Path) -> None:
    order = read_gene_order(_write_gene_order(tmp_path))
    genes = set(order.gene_ids[:6])
    A = build_annotation_matrix(
        [_term("T1", genes), _term("T2", set(order.gene_ids[2:9]))],
        order,
        min_genes=5,
        max_genes=500,
    )

    path = tmp_path / "A.npz"
    A.save(path)
    loaded = AnnotationMatrix.load(path)

    assert loaded.gene_ids == A.gene_ids
    assert [t.term_id for t in loaded.terms] == [t.term_id for t in A.terms]
    assert (loaded.matrix != A.matrix).nnz == 0
