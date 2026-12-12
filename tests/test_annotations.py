"""Tests for annotation ingestion and the gene x term matrix."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from lppr_dag.annotations import parse_gaf, parse_go_obo, parse_reactome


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
