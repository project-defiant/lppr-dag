# Annotation layer: Reactome, GO and the gene x term matrix A

The annotation layer supplies the observed matrix `A[g, a]` used by the
structured prior on programme loadings:

```
log H[k, g] = phi_k + sum_a psi[k, a] A[g, a] + eps[k, g]
```

Code: `src/lppr_dag/annotations.py` (parsers, alignment, matrix),
`src/lppr_dag/build.py` (assembly), `src/lppr_dag/prior.py` (readout),
`crates/lppr-core/src/annotation_prior.rs` (spike-and-slab log density and
gradient).

## Sources

Pinned in `config/annotation-sources.json`; downloaded by
`scripts/fetch_annotations.sh` into git-ignored `data/annotations/raw/`.

| Source | File | URL | Release |
| --- | --- | --- | --- |
| Reactome | `Ensembl2Reactome_All_Levels.txt` | https://reactome.org/download/98/Ensembl2Reactome_All_Levels.txt | Reactome release 98 |
| GO graph | `go-basic.obo` | https://release.geneontology.org/2026-08-05/ontology/go-basic.obo | GO 2026-08-05 (`data-version: releases/2026-07-26`) |
| GO annotations | `goa_human.gaf.gz` | https://ftp.ebi.ac.uk/pub/databases/GO/goa/HUMAN/goa_human.gaf.gz | GOA human, generated 2026-12-02 (`go-version` 2026-11-30) |
| Symbol map | `hgnc_complete_set.txt` | https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt | HGNC complete set, last modified 2026-12-08 |

Checksums are committed in `config/annotation-checksums.sha256`
(`sha256sum -c` format). Re-download and verify with:

```bash
./scripts/fetch_annotations.sh
```

Only pass `--update-checksums` when deliberately re-pinning a source; an
interrupted download goes to a `.part` file and never looks valid.

## GO subset

- **All three aspects** (`biological_process`, `cellular_component`,
  `molecular_function`) are used; the readout reports the aspect through the
  term's namespace.
- Annotations are **propagated to all `is_a` ancestors** by default
  (`propagate_go=True`), which is the standard GO gene-set convention. Use
  `--no-propagate` for direct annotations only.
- `NOT` qualifiers and non-human taxa are dropped by the GAF parser.
- GOA keys annotations by gene symbol. Symbols are mapped to Ensembl ids via
  the frozen gene order's `gene_name` column plus the HGNC approved `symbol`
  column. A symbol that maps to zero or several Ensembl ids is dropped rather
  than guessed.
- 27 GAF GO identifiers are absent from the pinned `go-basic.obo` (the GAF
  was generated against a newer go-plus release); annotations to those terms
  are dropped and counted in the build summary as
  `go_annotations_missing_term`.

## Matrix construction

`build_annotation_matrix` (in `annotations.py`):

1. map Ensembl ids onto the frozen LPPR gene order; genes outside it are
   dropped (Reactome rows include `ENSP`/`ENST` ids, which are not genes);
2. keep terms with **5 to 500 aligned genes** (guards bypass the upper bound);
3. merge columns with identical aligned gene sets, keeping the canonical term
   and recording the others as aliases;
4. emit a deterministic `uint8` CSR matrix, columns ordered by
   (guard status, source, term id).

## Guard terms

`GO:0005739` (mitochondrion) and `GO:0005840` (ribosome) are retained as
confounder guards. A programme dominated by mitochondrial genes would
otherwise enrich every oxidative child term; see
[`decisions.md`](decisions.md#6-confounder-guard-by-residualisation) and the
guard test in `tests/test_prior.py`.

## Built matrix (K562 GWPS gene order)

Built from the pinned sources above with the default parameters on
2026-12-12:

| Quantity | Value |
| --- | --- |
| Genes in frozen order | 8,248 |
| Genes with at least one term | 7,683 (93.15%) |
| Covered by Reactome | 5,229 |
| Covered by GO | 7,657 |
| Terms retained | 8,029 (1,534 Reactome + 6,495 GO) |
| Columns merged by deduplication | 688 (565 retained terms carry aliases) |
| Non-zero entries / density | 320,538 / 0.48% |
| Term size (min / median / max) | 5 / 16 / 1,157 (max is the mitochondrion guard) |

Reproduce (the gene order is read read-only from the LPPR repo):

```bash
PYTHONPATH=src uv run python scripts/build_annotations.py \
  --gene-order /path/to/LPPR/config/gene_order_k562_gwps.tsv
```

Outputs: `data/annotations/processed/annotations.npz` and a JSON summary.
Both are git-ignored; only this documentation and the checksums are tracked.
