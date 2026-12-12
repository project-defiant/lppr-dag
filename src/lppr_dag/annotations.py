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

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Iterable, Iterator, Mapping

import numpy as np
from scipy import sparse

__all__ = [
    "AnnotationMatrix",
    "AnnotationTerm",
    "GeneOrder",
    "GOTerm",
    "ReactomeTerm",
    "TermGenes",
    "build_annotation_matrix",
    "go_term_genes",
    "parse_gaf",
    "parse_go_obo",
    "parse_reactome",
    "reactome_term_genes",
    "read_gene_order",
    "symbol_to_ensembl",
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

    The download has six columns
    ``gene_id, pathway_id, pathway_url, pathway_name, evidence, species``;
    the older five-column layout without the URL is also accepted.  Only rows
    for ``species`` are kept, Ensembl version suffixes are stripped, and
    duplicate (pathway, gene) pairs collapse into a set.  The pathway name is
    taken from the first row seen for the pathway.
    """
    terms: dict[str, tuple[str, set[str]]] = {}
    for line_no, line in enumerate(_nonempty_lines(path), start=1):
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 5:
            raise ValueError(f"{path}:{line_no}: expected 5 or 6 tab-separated columns, got {len(fields)}")
        gene_id = fields[0].strip()
        term_id = fields[1].strip()
        if len(fields) >= 6:
            term_name, row_species = fields[3].strip(), fields[5].strip()
        else:
            term_name, row_species = fields[2].strip(), fields[4].strip()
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


# ---------------------------------------------------------------------------
# Gene order
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneOrder:
    """The frozen gene order (Ensembl ids, optionally with symbols)."""

    gene_ids: tuple[str, ...]
    gene_names: tuple[str, ...] = ()

    @property
    def index(self) -> dict[str, int]:
        """Map Ensembl id -> row position."""
        return {gene_id: i for i, gene_id in enumerate(self.gene_ids)}


def read_gene_order(path: Path | str) -> GeneOrder:
    """Read the frozen LPPR gene-order TSV.

    The file has a header with ``position`` (1-based), ``gene_id`` (Ensembl)
    and ``gene_name``.  Row order is the authoritative order and is preserved
    exactly; duplicate gene ids are an error because every downstream matrix
    indexes genes by position.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "gene_id" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a TSV header containing 'gene_id'")
        has_names = "gene_name" in reader.fieldnames
        gene_ids: list[str] = []
        gene_names: list[str] = []
        seen: set[str] = set()
        for row_no, row in enumerate(reader, start=2):
            gene_id = (row.get("gene_id") or "").strip()
            if not gene_id:
                raise ValueError(f"{path}:{row_no}: empty gene_id")
            if gene_id in seen:
                raise ValueError(f"{path}:{row_no}: duplicate gene_id {gene_id!r}")
            seen.add(gene_id)
            gene_ids.append(gene_id)
            gene_names.append((row.get("gene_name") or "").strip() if has_names else "")
    if not gene_ids:
        raise ValueError(f"{path}: empty gene order")
    return GeneOrder(gene_ids=tuple(gene_ids), gene_names=tuple(gene_names))


# ---------------------------------------------------------------------------
# Symbol mapping and term adapters
# ---------------------------------------------------------------------------


def symbol_to_ensembl(
    gene_order: GeneOrder,
    hgnc_path: Path | str | None = None,
) -> dict[str, frozenset[str]]:
    """Map gene symbols to frozen-order Ensembl ids.

    Symbols come from the gene-order file itself and, when ``hgnc_path`` is
    given, from the approved ``symbol`` column of the HGNC complete set.
    Only Ensembl ids present in the frozen order are kept.  A symbol can map
    to several ids (duplicated or retired symbols); callers must decide how
    to treat that ambiguity rather than silently picking one.
    """
    allowed = set(gene_order.gene_ids)
    mapping: dict[str, set[str]] = {}
    for gene_id, name in zip(gene_order.gene_ids, gene_order.gene_names):
        if name:
            mapping.setdefault(name, set()).add(gene_id)
    if hgnc_path is not None:
        with Path(hgnc_path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None or "symbol" not in reader.fieldnames:
                raise ValueError(f"{hgnc_path}: expected a TSV header containing 'symbol'")
            has_ensembl = "ensembl_gene_id" in reader.fieldnames
            if not has_ensembl:
                raise ValueError(f"{hgnc_path}: expected an 'ensembl_gene_id' column")
            for row in reader:
                symbol = (row.get("symbol") or "").strip()
                gene_id = (row.get("ensembl_gene_id") or "").strip()
                if symbol and gene_id in allowed:
                    mapping.setdefault(symbol, set()).add(gene_id)
    return {symbol: frozenset(ids) for symbol, ids in mapping.items()}


def reactome_term_genes(terms: Mapping[str, ReactomeTerm]) -> Iterator[TermGenes]:
    """Adapt parsed Reactome pathways to :class:`TermGenes`."""
    for term in terms.values():
        yield TermGenes(
            term_id=term.term_id,
            name=term.name,
            genes=term.genes,
            source="reactome",
        )


def _ancestor_map(go_terms: Mapping[str, GOTerm]) -> dict[str, frozenset[str]]:
    """Transitive ``is_a`` ancestors for every non-obsolete GO term."""
    cache: dict[str, frozenset[str]] = {}

    def ancestors(term_id: str, stack: frozenset[str] = frozenset()) -> frozenset[str]:
        if term_id in cache:
            return cache[term_id]
        if term_id in stack or term_id not in go_terms:
            return frozenset()
        found: set[str] = set()
        for parent in go_terms[term_id].is_a:
            if parent in go_terms and not go_terms[parent].obsolete:
                found.add(parent)
                found.update(ancestors(parent, stack | {term_id}))
        cache[term_id] = frozenset(found)
        return cache[term_id]

    for term_id in go_terms:
        ancestors(term_id)
    return cache


def go_term_genes(
    annotations: Mapping[str, set[str]],
    go_terms: Mapping[str, GOTerm],
    symbol_map: Mapping[str, frozenset[str]],
    *,
    namespaces: Iterable[str] | None = None,
    propagate: bool = False,
) -> Iterator[TermGenes]:
    """Adapt GAF annotations to :class:`TermGenes`.

    ``annotations`` is ``GO id -> gene symbols`` (as returned by
    :func:`parse_gaf`), ``go_terms`` supplies names/namespaces/``is_a`` and
    ``symbol_map`` maps symbols to frozen-order Ensembl ids.  Symbols that map
    to zero or several Ensembl ids are dropped: guessing would silently move
    annotations between genes.

    ``namespaces`` restricts to GO namespaces (for example only
    ``biological_process``); ``None`` keeps all three aspects.  With
    ``propagate=True`` each annotation is also assigned to all transitive
    ``is_a`` ancestors.
    """
    allowed_namespaces = None if namespaces is None else frozenset(namespaces)
    alt_to_primary = {
        alt: term.term_id for term in go_terms.values() for alt in term.alt_ids
    }
    parent_genes: dict[str, set[str]] = {}
    for raw_id, symbols in annotations.items():
        term_id = alt_to_primary.get(raw_id, raw_id)
        term = go_terms.get(term_id)
        if term is None or term.obsolete:
            continue
        if allowed_namespaces is not None and term.namespace not in allowed_namespaces:
            continue
        genes = parent_genes.setdefault(term_id, set())
        for symbol in symbols:
            ids = symbol_map.get(symbol)
            if ids is not None and len(ids) == 1:
                genes.update(ids)
    if propagate:
        ancestors = _ancestor_map(go_terms)
        for term_id in list(parent_genes):
            for ancestor in ancestors.get(term_id, frozenset()):
                parent_genes.setdefault(ancestor, set()).update(parent_genes[term_id])
    for term_id in sorted(parent_genes):
        genes = parent_genes[term_id]
        term = go_terms[term_id]
        if genes and not term.obsolete:
            yield TermGenes(
                term_id=term_id,
                name=term.name,
                genes=frozenset(genes),
                source="go",
                aspect=term.namespace,
            )


# ---------------------------------------------------------------------------
# Annotation matrix A
# ---------------------------------------------------------------------------

_SOURCE_RANK = {"reactome": 0, "go": 1}


@dataclass(frozen=True)
class TermGenes:
    """One annotation term with its genes, before gene-order alignment."""

    term_id: str
    name: str
    genes: frozenset[str]
    source: str
    aspect: str | None = None


@dataclass(frozen=True)
class AnnotationTerm:
    """Metadata for one retained column of ``A``."""

    term_id: str
    name: str
    source: str
    n_genes: int
    aspect: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass
class AnnotationMatrix:
    """Sparse binary gene x term matrix aligned to a frozen gene order."""

    gene_ids: tuple[str, ...]
    matrix: sparse.csr_matrix
    terms: tuple[AnnotationTerm, ...]
    coverage: Mapping[str, int]

    @property
    def n_genes_with_term(self) -> int:
        """Number of genes annotated by at least one retained term."""
        return int(self.coverage["all"])

    def save(self, path: Path | str) -> None:
        """Write the matrix and its metadata to a compressed ``.npz`` file."""
        meta = [
            {
                "term_id": t.term_id,
                "name": t.name,
                "source": t.source,
                "n_genes": t.n_genes,
                "aspect": t.aspect,
                "aliases": list(t.aliases),
            }
            for t in self.terms
        ]
        np.savez_compressed(
            path,
            data=self.matrix.data,
            indices=self.matrix.indices,
            indptr=self.matrix.indptr,
            shape=np.asarray(self.matrix.shape),
            gene_ids=np.asarray(self.gene_ids),
            terms=np.asarray(json.dumps(meta)),
            coverage=np.asarray(json.dumps(dict(self.coverage))),
        )

    @classmethod
    def load(cls, path: Path | str) -> AnnotationMatrix:
        """Read a matrix written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as payload:
            matrix = sparse.csr_matrix(
                (payload["data"], payload["indices"], payload["indptr"]),
                shape=tuple(int(v) for v in payload["shape"]),
            )
            terms = tuple(
                AnnotationTerm(
                    term_id=item["term_id"],
                    name=item["name"],
                    source=item["source"],
                    n_genes=int(item["n_genes"]),
                    aspect=item["aspect"],
                    aliases=tuple(item["aliases"]),
                )
                for item in json.loads(str(payload["terms"]))
            )
            coverage = {k: int(v) for k, v in json.loads(str(payload["coverage"])).items()}
            return cls(
                gene_ids=tuple(str(g) for g in payload["gene_ids"]),
                matrix=matrix,
                terms=terms,
                coverage=coverage,
            )


def build_annotation_matrix(
    terms: Iterable[TermGenes],
    gene_order: GeneOrder | Iterable[str],
    *,
    min_genes: int = 5,
    max_genes: int = 500,
    deduplicate: bool = True,
    guard_term_ids: Iterable[str] = (),
) -> AnnotationMatrix:
    """Align terms to ``gene_order`` and build the sparse binary matrix ``A``.

    Steps, in order:

    1. map Ensembl ids onto the frozen order, dropping genes outside it;
    2. keep terms with ``min_genes <= n_genes <= max_genes`` (guard terms
       bypass the upper bound so that broad confounder sets can be retained);
    3. optionally merge terms with identical aligned gene sets, recording the
       dropped ids as aliases on the retained term;
    4. emit a deterministic ``uint8`` CSR matrix, columns sorted by
       (guard status, source, term id).
    """
    gene_ids = gene_order.gene_ids if isinstance(gene_order, GeneOrder) else tuple(gene_order)
    index = {gene_id: i for i, gene_id in enumerate(gene_ids)}
    guards = frozenset(guard_term_ids)

    # Merge repeated (source, term_id) records defensively.
    merged: dict[tuple[str, str], TermGenes] = {}
    for term in terms:
        key = (term.source, term.term_id)
        if key in merged:
            previous = merged[key]
            merged[key] = TermGenes(
                term_id=term.term_id,
                name=previous.name,
                genes=previous.genes | term.genes,
                source=term.source,
                aspect=previous.aspect or term.aspect,
            )
        else:
            merged[key] = term

    aligned: list[tuple[TermGenes, frozenset[int]]] = []
    for term in merged.values():
        rows = frozenset(index[g] for g in term.genes if g in index)
        if not rows:
            continue
        if term.term_id not in guards and not (min_genes <= len(rows) <= max_genes):
            continue
        aligned.append((term, rows))

    aligned.sort(
        key=lambda item: (
            0 if item[0].term_id in guards else 1,
            _SOURCE_RANK.get(item[0].source, 99),
            item[0].term_id,
        )
    )

    kept_terms: list[AnnotationTerm] = []
    kept_rows: list[frozenset[int]] = []
    canonical: dict[frozenset[int], int] = {}
    for term, rows in aligned:
        if deduplicate and rows in canonical:
            position = canonical[rows]
            previous = kept_terms[position]
            kept_terms[position] = AnnotationTerm(
                term_id=previous.term_id,
                name=previous.name,
                source=previous.source,
                n_genes=previous.n_genes,
                aspect=previous.aspect,
                aliases=previous.aliases + (f"{term.source}:{term.term_id}",),
            )
            continue
        canonical[rows] = len(kept_terms)
        kept_terms.append(
            AnnotationTerm(
                term_id=term.term_id,
                name=term.name,
                source=term.source,
                n_genes=len(rows),
                aspect=term.aspect,
            )
        )
        kept_rows.append(rows)

    n_genes = len(gene_ids)
    n_terms = len(kept_terms)
    if n_terms:
        row_idx = np.concatenate([np.fromiter(rows, dtype=np.int64) for rows in kept_rows])
        col_idx = np.concatenate(
            [np.full(len(rows), j, dtype=np.int64) for j, rows in enumerate(kept_rows)]
        )
        matrix = sparse.csr_matrix(
            (np.ones(row_idx.size, dtype=np.uint8), (row_idx, col_idx)),
            shape=(n_genes, n_terms),
            dtype=np.uint8,
        )
    else:
        matrix = sparse.csr_matrix((n_genes, 0), dtype=np.uint8)

    coverage: dict[str, int] = {source: 0 for source in _SOURCE_RANK}
    coverage.update({source: 0 for source in {t.source for t in merged.values()}})
    for source in sorted({t.source for t in kept_terms}):
        cols = [j for j, t in enumerate(kept_terms) if t.source == source]
        coverage[source] = int(np.count_nonzero(np.asarray(matrix[:, cols].sum(axis=1)).ravel()))
    coverage["all"] = int(np.count_nonzero(np.asarray(matrix.sum(axis=1)).ravel())) if n_terms else 0

    return AnnotationMatrix(
        gene_ids=gene_ids,
        matrix=matrix,
        terms=tuple(kept_terms),
        coverage=coverage,
    )
