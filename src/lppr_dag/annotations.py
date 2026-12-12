"""Annotation ingestion and the sparse gene x term matrix ``A``.

The annotation layer feeds the structured prior on programme loadings

.. math::

    \\log H_{k,g} = \\phi_k + \\sum_a \\psi_{k,a} A_{g,a} + \\varepsilon_{k,g},

so ``A`` must be aligned to the frozen LPPR gene order (Ensembl ids) and
terms must be deduplicated and size-filtered before they reach the prior.

Three sources are parsed here:

- Reactome pathway membership (``Ensembl2Reactome_All_Levels.txt``);
- the Gene Ontology graph (``go-basic.obo``) for term metadata;
- GO annotations for human (``goa_human.gaf``), which are keyed by gene
  symbol and therefore need an explicit symbol -> Ensembl mapping.

Every parser is pure (path in, plain Python out) so the ingestion layer can
be tested on small fixtures without the real downloads.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Iterable, Iterator

__all__ = [
    "GOTerm",
    "ReactomeTerm",
    "parse_gaf",
    "parse_go_obo",
    "parse_reactome",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _open_text(path: Path | str) -> IO[str]:
    """Open plain text or gzip-compressed text transparently."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _nonempty_lines(path: Path | str) -> Iterator[str]:
    with _open_text(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.strip():
                yield line


# ---------------------------------------------------------------------------
# Reactome
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReactomeTerm:
    """A Reactome pathway and the Ensembl genes annotated to it."""

    term_id: str
    name: str
    genes: frozenset[str]


def parse_reactome(path: Path | str, species: str = "Homo sapiens") -> dict[str, ReactomeTerm]:
    """Parse ``Ensembl2Reactome_All_Levels.txt``.

    Rows are ``gene_id, pathway_id, pathway_name, evidence, species``.  Only
    rows for ``species`` are kept, Ensembl version suffixes are stripped, and
    duplicate (pathway, gene) pairs collapse into a set.  The pathway name is
    taken from the first row seen for the pathway.
    """
    terms: dict[str, tuple[str, set[str]]] = {}
    for line_no, line in enumerate(_nonempty_lines(path), start=1):
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 5:
            raise ValueError(f"{path}:{line_no}: expected 5 tab-separated columns, got {len(fields)}")
        gene_id, term_id, term_name, _evidence, row_species = (f.strip() for f in fields[:5])
        if row_species != species:
            continue
        gene_id = gene_id.split(".", 1)[0]
        if not gene_id or not term_id:
            continue
        if term_id not in terms:
            terms[term_id] = (term_name, set())
        terms[term_id][1].add(gene_id)
    return {
        term_id: ReactomeTerm(term_id=term_id, name=name, genes=frozenset(genes))
        for term_id, (name, genes) in terms.items()
    }


# ---------------------------------------------------------------------------
# Gene Ontology graph
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GOTerm:
    """Metadata for one GO term from ``go-basic.obo``."""

    term_id: str
    name: str
    namespace: str
    is_a: tuple[str, ...] = ()
    alt_ids: tuple[str, ...] = ()
    obsolete: bool = False


def parse_go_obo(path: Path | str) -> dict[str, GOTerm]:
    """Parse term stanzas from ``go-basic.obo``.

    Only ``[Term]`` stanzas are returned; ``[Typedef]`` stanzas are ignored.
    ``is_a`` parents and ``alt_id`` synonyms are preserved so callers can
    propagate annotations or resolve obsolete identifiers.
    """
    terms: dict[str, GOTerm] = {}
    stanza: dict[str, list[str]] | None = None

    def flush() -> None:
        nonlocal stanza
        if stanza is None or "id" not in stanza:
            stanza = None
            return
        term_id = stanza["id"][0]
        terms[term_id] = GOTerm(
            term_id=term_id,
            name=stanza.get("name", [""])[0],
            namespace=stanza.get("namespace", [""])[0],
            is_a=tuple(v.split("!", 1)[0].strip() for v in stanza.get("is_a", [])),
            alt_ids=tuple(stanza.get("alt_id", [])),
            obsolete=stanza.get("is_obsolete", ["false"])[0].strip() == "true",
        )
        stanza = None

    for line in _nonempty_lines(path):
        if line.startswith("["):
            flush()
            if line.strip() == "[Term]":
                stanza = {}
            continue
        if stanza is None or line.startswith("!"):
            continue
        key, _, value = line.partition(":")
        stanza.setdefault(key.strip(), []).append(value.strip())
    flush()
    return terms


# ---------------------------------------------------------------------------
# GO annotations (GAF 2.2)
# ---------------------------------------------------------------------------

# Columns of a GAF 2.2 line, zero-based.
_GAF_SYMBOL = 2
_GAF_QUALIFIER = 3
_GAF_GO_ID = 4
_GAF_ASPECT = 8
_GAF_TAXON = 12
# 17 columns are specified, but trailing optional fields are often omitted;
# everything the parser needs is in the first 13.
_GAF_MIN_FIELDS = 13


def parse_gaf(path: Path | str, taxon: str = "taxon:9606") -> dict[str, set[str]]:
    """Parse a GAF 2.2 annotation file into ``GO id -> gene symbols``.

    Only annotations for ``taxon`` are kept and qualifiers containing
    ``NOT`` are dropped (they assert absence, not membership).  All evidence
    codes are kept; the caller decides whether to filter electronic ones.
    Gene products stay as symbols because GOA keys them by UniProt/symbol,
    not Ensembl; mapping to the frozen gene order happens at matrix build time.
    """
    annotations: dict[str, set[str]] = {}
    for line_no, line in enumerate(_nonempty_lines(path), start=1):
        if line.startswith("!"):
            continue
        fields = line.split("\t")
        if len(fields) < _GAF_MIN_FIELDS:
            raise ValueError(
                f"{path}:{line_no}: expected at least {_GAF_MIN_FIELDS} GAF columns, got {len(fields)}"
            )
        qualifiers = fields[_GAF_QUALIFIER].split("|")
        if any(q.strip().upper().startswith("NOT") for q in qualifiers):
            continue
        if fields[_GAF_TAXON].strip() != taxon:
            continue
        symbol = fields[_GAF_SYMBOL].strip()
        go_id = fields[_GAF_GO_ID].strip()
        if symbol and go_id:
            annotations.setdefault(go_id, set()).add(symbol)
    return annotations
