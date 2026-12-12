"""Tests for annotation ingestion and the gene x term matrix."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from lppr_dag.annotations import (
    GeneOrder,
    GOTerm,
    ReactomeTerm,
    go_term_genes,
    parse_gaf,
    parse_go_obo,
    parse_reactome,
    reactome_term_genes,
    symbol_to_ensembl,
)


REACTOME_TEXT = """\
ENSG00000141510\tR-HSA-1640170\tCell Cycle\tTAS\tHomo sapiens
ENSG00000141510\tR-HSA-69278\tCell Cycle, Mitotic\tTAS\tHomo sapiens
ENSG00000012048\tR-HSA-1640170\tCell Cycle\tTAS\tHomo sapiens
ENSG00000012048\tR-HSA-1640170\tCell Cycle\tTAS\tHomo sapiens
ENSG00000012048\tR-HSA-1640170\tCell Cycle\tTAS\tMus musculus
ENSG00000139618.12\tR-HSA-1640170\tCell Cycle\tTAS\tHomo sapiens
"""


def test_parse_reactome_filters_species_and_deduplicates(tmp_path: Path) -> None:
    path = tmp_path / "Ensembl2Reactome_All_Levels.txt"
    path.write_text(REACTOME_TEXT)

    terms = parse_reactome(path)

    assert set(terms) == {"R-HSA-1640170", "R-HSA-69278"}
    assert terms["R-HSA-1640170"].genes == {
        "ENSG00000141510",
        "ENSG00000012048",
        "ENSG00000139618",  # version suffix stripped
    }
    assert terms["R-HSA-1640170"].name == "Cell Cycle"
    assert terms["R-HSA-69278"].name == "Cell Cycle, Mitotic"


REACTOME_SIX_COLUMN = """\
ENSG00000141510\tR-HSA-1640170\thttps://reactome.org/PathwayBrowser/#/R-HSA-1640170\tCell Cycle\tTAS\tHomo sapiens
ENSG00000012048\tR-HSA-1640170\thttps://reactome.org/PathwayBrowser/#/R-HSA-1640170\tCell Cycle\tTAS\tHomo sapiens
"""


def test_parse_reactome_handles_six_column_download_format(tmp_path: Path) -> None:
    path = tmp_path / "Ensembl2Reactome_All_Levels.txt"
    path.write_text(REACTOME_SIX_COLUMN)

    terms = parse_reactome(path)

    assert set(terms) == {"R-HSA-1640170"}
    assert terms["R-HSA-1640170"].name == "Cell Cycle"
    assert terms["R-HSA-1640170"].genes == {"ENSG00000141510", "ENSG00000012048"}


GO_OBO_TEXT = """\
format-version: 1.2
data-version: releases/2026-01-01

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0007049
name: cell cycle
namespace: biological_process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0005739
name: mitochondrion
namespace: cellular_component
is_a: GO:0005575 ! cellular_component
alt_id: GO:0005740
"""


def test_parse_go_obo_reads_terms_namespaces_and_alt_ids(tmp_path: Path) -> None:
    path = tmp_path / "go-basic.obo"
    path.write_text(GO_OBO_TEXT)

    terms = parse_go_obo(path)

    assert terms["GO:0007049"].name == "cell cycle"
    assert terms["GO:0007049"].namespace == "biological_process"
    assert terms["GO:0007049"].is_a == ("GO:0008150",)
    assert terms["GO:0005739"].alt_ids == ("GO:0005740",)
    assert terms["GO:0008150"].is_a == ()


GAF_TEXT = """\
!gaf-version: 2.2
!generated-by: test
UniProtKB\tP04637\tTP53\t\tGO:0007049\tPMID:1\tIPI\t\tP\tP53\t\tprotein\ttaxon:9606\t20240101\tHGNC
UniProtKB\tP04637\tTP53\tNOT\tGO:0007049\tPMID:1\tIDA\t\tP\tP53\t\tprotein\ttaxon:9606\t20240101\tHGNC
UniProtKB\tQ00987\tMDM2\t\tGO:0007049\tPMID:2\tIDA\t\tP\tMDM2\t\tprotein\ttaxon:9606\t20240101\tHGNC
UniProtKB\tP06493\tCDK1\t\tGO:0007049\tPMID:3\tIDA\t\tP\tCDK1\t\tprotein\ttaxon:10090\t20240101\tHGNC
UniProtKB\tP06493\tCDK1\t\tGO:0006915\tPMID:4\tIDA\t\tP\tCDK1\t\tprotein\ttaxon:9606\t20240101\tHGNC
"""


def test_parse_gaf_filters_human_and_not_qualifiers(tmp_path: Path) -> None:
    path = tmp_path / "goa_human.gaf"
    path.write_text(GAF_TEXT)

    annotations = parse_gaf(path)

    assert annotations["GO:0007049"] == {"TP53", "MDM2"}
    assert annotations["GO:0006915"] == {"CDK1"}


def test_symbol_to_ensembl_maps_gene_order_symbols() -> None:
    order = GeneOrder(
        gene_ids=("ENSG1", "ENSG2", "ENSG3"),
        gene_names=("TP53", "TP53", "MDM2"),
    )

    mapping = symbol_to_ensembl(order)

    assert mapping["TP53"] == frozenset({"ENSG1", "ENSG2"})
    assert mapping["MDM2"] == frozenset({"ENSG3"})


def test_symbol_to_ensembl_uses_hgnc_when_given(tmp_path: Path) -> None:
    order = GeneOrder(gene_ids=("ENSG1", "ENSG2"), gene_names=("OLD1", "OLD2"))
    hgnc = tmp_path / "hgnc_complete_set.txt"
    hgnc.write_text(
        "hgnc_id\tsymbol\tensembl_gene_id\n"
        "HGNC:1\tNEW1\tENSG1\n"
        "HGNC:2\tNEW2\tENSG_NOT_IN_ORDER\n"
    )

    mapping = symbol_to_ensembl(order, hgnc)

    assert mapping["NEW1"] == frozenset({"ENSG1"})
    assert "NEW2" not in mapping


def test_go_term_genes_maps_symbols_filters_namespaces_and_drops_ambiguity() -> None:
    go_terms = {
        "GO:1": GOTerm("GO:1", "cell cycle", "biological_process"),
        "GO:2": GOTerm("GO:2", "mitochondrion", "cellular_component"),
        "GO:3": GOTerm("GO:3", "obsolete", "biological_process", obsolete=True),
    }
    annotations = {
        "GO:1": {"TP53", "UNKNOWN", "AMBIG"},
        "GO:2": {"MDM2"},
        "GO:3": {"TP53"},
    }
    symbol_map = {
        "TP53": frozenset({"E1"}),
        "AMBIG": frozenset({"E2", "E3"}),
        "MDM2": frozenset({"E4"}),
    }

    terms = {
        term.term_id: term
        for term in go_term_genes(
            annotations,
            go_terms,
            symbol_map,
            namespaces=("biological_process",),
        )
    }

    assert set(terms) == {"GO:1"}
    assert terms["GO:1"].genes == frozenset({"E1"})
    assert terms["GO:1"].source == "go"
    assert terms["GO:1"].aspect == "biological_process"


def test_go_term_genes_propagates_annotations_to_ancestors() -> None:
    go_terms = {
        "GO:child": GOTerm("GO:child", "child", "biological_process", is_a=("GO:parent",)),
        "GO:parent": GOTerm("GO:parent", "parent", "biological_process", is_a=("GO:root",)),
        "GO:root": GOTerm("GO:root", "root", "biological_process"),
    }
    annotations = {"GO:child": {"TP53"}}
    symbol_map = {"TP53": frozenset({"E1"})}

    direct = {t.term_id: t for t in go_term_genes(annotations, go_terms, symbol_map)}
    propagated = {
        t.term_id: t
        for t in go_term_genes(annotations, go_terms, symbol_map, propagate=True)
    }

    assert set(direct) == {"GO:child"}
    assert propagated["GO:parent"].genes == frozenset({"E1"})
    assert propagated["GO:root"].genes == frozenset({"E1"})


def test_reactome_term_genes_adapter() -> None:
    reactome = {"R-HSA-1": ReactomeTerm("R-HSA-1", "Path", frozenset({"E1", "E2"}))}

    terms = list(reactome_term_genes(reactome))

    assert len(terms) == 1
    assert terms[0].term_id == "R-HSA-1"
    assert terms[0].source == "reactome"
    assert terms[0].genes == frozenset({"E1", "E2"})
    assert terms[0].aspect is None
