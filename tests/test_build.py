"""Integration tests for assembling the annotation matrix from raw sources."""

from __future__ import annotations

from pathlib import Path

from lppr_dag.build import build_annotations


GENE_ORDER = """\
position\tgene_id\tgene_name
1\tENSG1\tAAA
2\tENSG2\tBBB
3\tENSG3\tCCC
"""

REACTOME = """\
ENSG1\tR-HSA-1\thttps://reactome.org/R-HSA-1\tPathway One\tTAS\tHomo sapiens
ENSG2\tR-HSA-1\thttps://reactome.org/R-HSA-1\tPathway One\tTAS\tHomo sapiens
ENSP9\tR-HSA-1\thttps://reactome.org/R-HSA-1\tPathway One\tTAS\tHomo sapiens
"""

OBO = """\
format-version: 1.2
data-version: releases/test

[Term]
id: GO:parent
name: parent process
namespace: biological_process

[Term]
id: GO:child
name: child process
namespace: biological_process
is_a: GO:parent ! parent process

[Term]
id: GO:cc
name: mitochondrion
namespace: cellular_component
"""

GAF = """\
!gaf-version: 2.2
UniProtKB\tP1\tAAA\t\tGO:child\tPMID:1\tIDA\t\tP\tAAA\t\tprotein\ttaxon:9606\t20260101\tHGNC
UniProtKB\tP2\tBBB\t\tGO:cc\tPMID:2\tIDA\t\tC\tBBB\t\tprotein\ttaxon:9606\t20260101\tHGNC
UniProtKB\tP3\tCCC\t\tGO:parent\tPMID:3\tIDA\t\tP\tCCC\t\tprotein\ttaxon:9606\t20260101\tHGNC
UniProtKB\tP3\tCCC\t\tGO:missing\tPMID:4\tIDA\t\tP\tCCC\t\tprotein\ttaxon:9606\t20260101\tHGNC
UniProtKB\tP4\tCCC\tNOT\tGO:cc\tPMID:5\tIDA\t\tC\tCCC\t\tprotein\ttaxon:9606\t20260101\tHGNC
"""

HGNC = """\
hgnc_id\tsymbol\tensembl_gene_id
HGNC:1\tAAA\tENSG1
HGNC:2\tBBB\tENSG2
HGNC:3\tCCC\tENSG3
"""


def _write_raw(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "Ensembl2Reactome_All_Levels.txt").write_text(REACTOME)
    (raw / "go-basic.obo").write_text(OBO)
    (raw / "goa_human.gaf").write_text(GAF)
    (raw / "hgnc_complete_set.txt").write_text(HGNC)
    gene_order = tmp_path / "gene_order.tsv"
    gene_order.write_text(GENE_ORDER)
    return gene_order, raw


def test_build_annotations_assembles_sources_and_stats(tmp_path: Path) -> None:
    gene_order, raw = _write_raw(tmp_path)

    result = build_annotations(
        gene_order,
        raw,
        gaf_filename="goa_human.gaf",
        min_genes=1,
        max_genes=500,
        propagate_go=True,
    )

    matrix = result.matrix
    assert matrix.gene_ids == ("ENSG1", "ENSG2", "ENSG3")
    term_ids = {t.term_id for t in matrix.terms}
    assert term_ids == {"R-HSA-1", "GO:child", "GO:parent", "GO:cc"}
    by_id = {t.term_id: t for t in matrix.terms}
    assert by_id["R-HSA-1"].n_genes == 2  # ENSP9 is not a gene in the frozen order
    assert by_id["GO:parent"].n_genes == 2  # one direct plus one propagated from GO:child
    assert by_id["GO:cc"].n_genes == 1
    assert matrix.coverage["reactome"] == 2
    assert matrix.coverage["go"] == 3

    assert result.stats["reactome_terms"] == 1
    assert result.stats["go_terms"] == 3
    assert result.stats["go_annotations_missing_term"] == 1


def test_build_annotations_keeps_guard_terms_outside_size_filter(tmp_path: Path) -> None:
    gene_order, raw = _write_raw(tmp_path)

    result = build_annotations(
        gene_order,
        raw,
        gaf_filename="goa_human.gaf",
        min_genes=2,
        max_genes=2,
        guard_term_ids=("GO:cc",),
    )

    term_ids = {t.term_id for t in result.matrix.terms}
    assert "GO:cc" in term_ids  # only 1 gene, kept because it is a guard
    assert "GO:child" not in term_ids  # 1 gene, not a guard
