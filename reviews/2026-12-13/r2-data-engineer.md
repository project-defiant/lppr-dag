# R2 - Data-engineering review of LPPR-DAG

- Repository: `/home/misio-pysio/projects/LPPR-DAG/main` (worktree of a bare repo; HEAD `f562e72`)
- Conventions compared against: `/home/misio-pysio/projects/LPPR/main`
- Reviewer role: independent data engineer (structure, ingestion, storage, reproduction)
- Mode: read-only. No file in the repository was modified; `git status` was clean before and after the review.

## Verdict

**reproducible-with-gaps**

The manuscript layer and the two raw-data layers that have fetch scripts (Tahoe-100M, annotation sources) are in good shape and were verified to regenerate. The control-cell layer that feeds E1, E3-H3 and the comparator benchmark cannot be rebuilt from this repository: there is no fetch script, no accession/URL for the sci-Plex h5ad, the documented hashes are never checked by code, and two experiment scripts default to absolute paths in sibling worktrees.

## Method

- Read every file in the focus list plus the surrounding scripts, docs and tests.
- Verified, without writing into the repo:
  - `git ls-files` and full history (`git rev-list --objects --all`): no data, `.so`, `target/` or `data/` blob was ever committed; largest blob is 625 KB (`docs/tahoe-shared-interactions.json`).
  - `uv lock --check --offline`: lock in sync with `pyproject.toml`.
  - `sha256sum config/gene_order_k562_gwps.tsv` = `82657f1c...a4c`: matches `docs/data-controls.md:11` and the copy in LPPR main (byte-identical).
  - `config/tahoe-checksums.sha256`: 1,209 entries, 4 metadata + 1,205 shards, contiguous `0..1204`, no duplicates, all 64-hex.
  - `collect_results.py --check` on the committed tree, and a full regenerate of `manuscript/results/` + `tables/` + `reports/` into `/tmp`: family tables, `index.tex`, `other.tex` and all reports are identical; the four per-experiment tables differ only in the caption source path (`manuscript/results/...` vs the `/tmp` path).
  - `make_figures.py` into `/tmp`: all four committed PDFs are byte-identical (sha256 equal), so the figures are deterministic from the committed experiment JSON.
  - `manuscript/scripts/check_latex.py`: 26 files, 0 errors, 0 warnings.
  - Small targeted probes of `lppr_dag.tahoe` / `lppr_dag.annotations` (details in the findings).

---

## Findings (severity-ranked)

### High

#### H1 - Control-cell data has no reproducible acquisition path in this repository
**Evidence**
- `README.md:118-124` tells the user to run `prepare_controls.py --k562-h5ad /path/to/...`, but nothing says where that h5ad comes from. `scripts/prepare_controls.py:281-288` requires it as an argument and defaults the Kang raw directory to `data/raw/kang`, with no fetch step.
- `docs/data-controls.md:19-47` records GEO accessions and SHA-256 hashes for the Kang files, and only a filename + hash for `SrivatsanTrapnell2020_sciplex3.h5ad` - no accession, URL or licence for the h5ad.
- The hashes are documentation only: `scripts/prepare_controls.py:295-301` hashes whatever file is passed and writes the result to the git-ignored `data/processed/controls.json`; nothing compares against the documented values.
- The sibling repo has the missing piece - `/home/misio-pysio/projects/LPPR/main/scripts/fetch_data.sh:1-50` downloads the Kang files from GEO and verifies `config/data-checksums.sha256` - but LPPR-DAG has no `fetch_data.sh` and no `data-checksums.sha256`.

**Why it matters.** Every committed aggregate that depends on control cells (E1, E3-H3, the comparator benchmark, `docs/bayesian-workflow.json`, `docs/loo.json`) is unreachable from a fresh checkout. A wrong or silently substituted h5ad would produce different numbers with no error.

**Recommendation.** Port `fetch_data.sh` + `config/data-checksums.sha256`, add the h5ad URL/accession (GEO GSE139944 / Zenodo 13350497 per LPPR's `prepare_sciplex.py` docstring) and a licence line per source, and verify the documented hashes in code.

#### H2 - Absolute cross-worktree paths are defaults in two experiment scripts
**Evidence**
- `experiments/cb-comparators/prepare_kang.py:42-44`: `DEFAULT_RAW = "/home/misio-pysio/projects/LPPR-DAG/feat/baseline-programmes/data/raw/kang"`.
- `experiments/e3-novel/scripts/h3_kang_isg.py:48-53`: absolute defaults for the Kang raw directory and for the annotation matrix in another worktree.
- `scripts/run_tahoe_shared_interactions.py:11-14` requires `PYTHONPATH` to the LPPR repo `src` because `_fit_task` imports `lppr.shared_interactions`.
- `experiments/e3-novel/scripts/common.py:8-10` documents the same cross-worktree reads; `docs/decisions.md:727-740` records the decision and admits "H3 is reproducible only where those worktrees exist".

**Why it matters.** These paths are machine-specific, break on any other checkout, and make the experiment depend on the mutable state of another worktree (no commit or hash of the inputs is recorded in `results.json`).

**Recommendation.** Remove the absolute defaults (require the arguments, or resolve through a `paths.py`-style `LPPR_DATA_RAW` root as LPPR main does), and record the input hashes in the experiment record.

#### H3 - Kang gene ids are aligned by position after dropping the first line of the genes file; two parsers disagree
**Evidence**
- `scripts/prepare_controls.py:129`: `source_ids = [... for line in genes_raw.splitlines()[1:]]`, then `:130-131` pads with empty ids when shorter than the matrix.
- `experiments/cb-comparators/prepare_kang.py:90,105-107`: same skip, then pad **and truncate**.
- `experiments/e3-novel/scripts/h3_kang_isg.py:73,95`: same skip, then pad only.
- The sibling parser reads **every** line: `/home/misio-pysio/projects/LPPR/main/src/lppr/kang.py:98-105` (`_read_ensembl`).
- `ENSEMBL.search(line).group(1)` in `prepare_controls.py:129` and `h3_kang_isg.py:73` would raise `AttributeError` on a line without an Ensembl id; `prepare_kang.py:92` silently inserts `""`.

**Why it matters.** If `GSE96583_genes.txt.gz` has no header, dropping line 1 shifts every gene id by one relative to the matrix rows - a silent, catastrophic misalignment of all counts that no test covers. I could not check the raw file (no `data/` in this checkout), so I cannot say which convention is right, but the two repositories cannot both be.

**Recommendation.** Parse the file once in a shared helper, assert `len(source_ids) == n_genes` instead of padding/truncating, and fail loudly on unparseable lines.

### Medium

#### M1 - A committed results file is not strict JSON (`NaN`)
**Evidence.** `experiments/cb-comparators/results.json` contains 96 bare `NaN` tokens (46 `shift_corr`, 46 `shift_spearman`, 2 `mean`, 2 `sd`). They originate in `src/lppr_dag/comparator.py:138-157` (NaN for constant vectors) and survive `run_benchmark.py:433-442`. Python's `json` and `jq` accept them; RFC 8259 does not, and `JSON.parse`/`serde_json` would reject the file.

**Recommendation.** Serialise non-finite values as `null` (and treat `null` as "not scored" in `summarise.py`/`adapt_results.py`).

#### M2 - Machine-dependent timing and RSS fields are part of committed aggregates
**Evidence.** `experiments/cb-comparators/results.json` (`seconds`, `peak_rss_mb`), `experiments/e1-geometry/results.json` (`wall_seconds`), `experiments/e2-structure/results.json` (`seconds`), `docs/tahoe-shared-interactions.json` (`seconds`, `max_rss_mb` per LOO fit and per chain). Written at `run_benchmark.py:486-505`, `run_tahoe_shared_interactions.py` (`_fit_task`, `_summarise_readout`).

**Why it matters.** A committed artifact that can never be regenerated byte-for-byte weakens the "regenerate and diff" check. Additionally `peak_rss_mb` is the process high-water mark (`ru_maxrss`), not the method's memory: the values include the ~900 MB base dataset and, when methods are merged from separate runs, they are not comparable per method.

**Recommendation.** Keep timing/RSS in a separate, clearly non-reproducible file (or a `runtime` sub-object that is filtered before diffing), and report `maxrss_delta_mb` rather than absolute RSS.

#### M3 - Experiment results are merged into an existing file and carry no provenance
**Evidence.** `experiments/cb-comparators/run_benchmark.py:520-525` and `experiments/e3-novel/scripts/common.py:114-120` update an existing `results.json` in place, so one file mixes runs (and, for cb, two incompatible environments). None of the four committed `results.json` records a git commit, an input-artifact hash (e.g. `kang_controls.npz`, `kang_ifnb.npz`), package versions or the environment - I searched all four. Only the prose `report.md` files mention seeds/branches.

**Recommendation.** Write one results file per run (id in the filename) and have the collector merge them, or add `provenance: {commit, inputs: {name: sha256}, environment}` to each file.

#### M4 - Tahoe shard range skips the mixed shard, yet the plates are called complete; no completeness check
**Evidence.** `scripts/fetch_tahoe.sh:31` (`END=236`, i.e. shards 0..235), with the comment at `:10-16` stating shard 236 mixes plate4 and plate5. `docs/tahoe-scaleup.md:44-58` labels plate4 "complete" and plate5 "complete" while noting 236 is skipped, and drops plate9 manually (`--exclude-plates`, `scripts/prepare_tahoe.py:142-146`). The aggregator itself assigns plate per row and only errors if one *sample* spans plates (`src/lppr_dag/tahoe.py:253-257`), so a mixed shard is not a problem for it.

**Why it matters.** Cells from both plates in shard 236 are silently absent, and nothing in the pipeline detects a truncated plate range - an operator who forgets `--exclude-plates` gets a noisy half-plate into the analysis.

**Recommendation.** Include shard 236 (it is handled correctly), or quantify the dropped cells in the record; and make `prepare_tahoe.py` reject plates whose `plate_shard_ranges` are not the expected contiguous block.

#### M5 - Zero-filled frozen genes are z-scored and then enter the NNLS basis without quantification
**Evidence.** `src/lppr_dag/tahoe.py:613-614`: `expression = zscore_log_cpm(...)` and `project_usage(expression, h_encoded)` on the full 8,248-gene basis although 6 genes are unmeasured (`docs/tahoe-scaleup.md:57-60`; the test `tests/test_tahoe.py:331-345` only checks the count). A zero-filled gene has mean 0 / sd 0 and stays 0 after z-scoring, i.e. it contributes a value at the population mean rather than a missing value, and every basis row that loads on it is projected against 0.

**Recommendation.** Record the programme load carried by the missing genes and either drop them from the projection (renormalising the basis) or report the sensitivity of `usage` to it.

#### M6 - Annotation gene order is assumed equal to the frozen order with no validation
**Evidence.** `experiments/e3-novel/scripts/h3_kang_isg.py:159-160` maps annotation rows with `member[gene_frozen_index]` under the comment "annotation gene order == frozen order"; the file is read from another worktree (`:51-53`). `src/lppr_dag/annotations.py:470-495` (`AnnotationMatrix.load`) never checks `gene_ids` against a caller's order. `by_id[term_id]` at `:154` raises `KeyError` if a requested term was dropped by the size filter or merged as an alias during dedup.

**Recommendation.** Assert `tuple(annotation_genes) == tuple(frozen_order)` on load, and fail with a clear message when an ISG term is absent.

#### M7 - `docs/tahoe-power.json` mixes full-design and subset quantities and uses two definitions of "active"
**Evidence.** `scripts/prepare_tahoe.py:222-264`: `power_assessment(sample_metadata, ...)` uses all 14 plates' metadata (1,134 conditions, `src/lppr_dag/tahoe.py:940-983`) while `power["interaction"]["noise"]` is computed on the 466-condition subset; `plate_subset` then adds subset counts. In the committed JSON, `interaction.observations = 1134 * 49` but the noise edge uses 466 conditions. "Active" means *max share > 1e-3* in `docs/tahoe-scaleup.md:105-113` (10 of 12) and *residual sd > 1e-12* in `docs/tahoe-power.json` (`interaction.noise.per_programme_active`, 8 of 12), which `docs/tahoe-scaleup.md` §3.2 then calls "every active programme". The power file also lacks the preparation settings (`min_cells` 50/10, floor, basis hash, excluded plates) - they exist only in the git-ignored `data/processed/tahoe.json`.

**Recommendation.** Namespace full-design and subset numbers explicitly (or drop the full-design arithmetic from the same object), use one "active" definition, and copy the preparation config into the committed power file.

#### M8 - Committed aggregates without the configuration that produced them
**Evidence.** `docs/loo.py` output (`docs/loo.json`) has no seed, draws, warmup, panel or data hash - the settings exist only as defaults in `scripts/run_loo.py:132-134`. `docs/tahoe-power.json` (see M7). Counter-example: `docs/bayesian-workflow.json` correctly records `settings` and `panel`.

**Recommendation.** Embed the argparse namespace (and the input hashes) in every committed JSON aggregate.

#### M9 - Rolling annotation URLs are pinned only by checksum, with no archival copy
**Evidence.** `config/annotation-sources.json:14-27`: the GOA-human and HGNC URLs point at "current" files; `config/annotation-checksums.sha256:3-4` pins their content. `src/lppr_dag/fetch.py:143-182` will correctly refuse a changed download, but the raw files are git-ignored and there is no alternative location for the pinned bytes.

**Why it matters.** The build is reproducible only until the next upstream update, after which the exact inputs cannot be obtained (Reactome 98 and GO 2026-08-05 are versioned; GOA/HGNC are not).

**Recommendation.** Point at dated/versioned URLs where they exist, or record an archival copy (Zenodo/Figshare) for the rolling ones.

### Low

#### L1 - `size_factors` are frozen-gene library sizes, documented as total UMI
`scripts/prepare_controls.py:93-101` computes the sum after `scatter_to_frozen` (`:148`, `:223`); `docs/data-controls.md:75` says "library size (total UMI) per cell". The model is over frozen genes so this is statistically fine, but the documentation is wrong - and Tahoe uses totals over *all* measured genes (`src/lppr_dag/tahoe.py:672-675`), so the two pipelines mean different things by the same offset.

#### L2 - `parse_drug_conc` silently keeps only the first compound
`src/lppr_dag/tahoe.py:75-80` takes `parsed[0]`. A combination well would be labelled with one compound and could be misclassified as control. Verified: `parse_drug_conc("[('A', 0.1, 'uM'), ('B', 1.0, 'uM')]")` returns `('A', 0.1, 'uM')`. Recommend raising when more than one entry is present.

#### L3 - `aggregate_shards` crashes on a trailing empty expression list
`src/lppr_dag/tahoe.py:271-276`: `first[offsets[:-1]] = True` indexes `offsets[n]` when the last cell row is empty. Verified with a three-row parquet whose last row is empty: `IndexError: index 4 is out of bounds for axis 0 with size 4`. Also, the first entry is assumed to be the CLS marker without checking that it is constant across cells; a layout change would silently drop a real gene. Recommend `keep = ~np.isin(np.arange(tokens.size), offsets[:-1])` plus a check that all first tokens are equal.

#### L4 - `filter_plates` leaves derived fields stale
`src/lppr_dag/tahoe.py:731-771`: `active` (computed at `:626-627` from `x`/`y`) is copied unchanged after `x` is recomputed, and `record["compounds"]`/`["doses"]` from `:659-661` are not updated, so an excluded plate's compounds can remain listed. `samples`/`plate` are updated.

#### L5 - No CI and no root task runner
There is no `.github/`, no pre-commit config and no root `Makefile` (only `manuscript/Makefile:62-67`, which has a `check` target). Nothing automatically verifies that the committed tables/figures match a regeneration, that checksums match, or that the Rust and Python suites pass together. The brief mentions a CI workflow; the repository has none.

#### L6 - Expected modules absent; data roots are hardcoded in Python
No `src/lppr_dag/paths.py`, `kang.py` or `sciplex.py` exists; the logic lives in `scripts/prepare_controls.py`. `scripts/fetch_tahoe.sh:25` honours `LPPR_DATA_RAW`, but `scripts/prepare_tahoe.py:122`, `scripts/prepare_controls.py:281` and `scripts/run_loo.py` do not - so a download into `$LPPR_DATA_RAW` is invisible to the preparation. LPPR main centralises this in `src/lppr/paths.py:26-36`.

#### L7 - Table captions embed the adapted-results path
`manuscript/scripts/collect_results.py:136-142` renders the path relative to the repo, but `:199-221` writes it into the caption. Regenerating from a different path (as I did under `/tmp`) changes four committed `.tex` files - verified diff is exactly that caption line. Use a stable logical name instead.

#### L8 - No LICENSE file despite a stated licence
`Cargo.toml:8` says "MIT OR Apache-2.0" and `manuscript/sections/methods.tex:145-148` says the code "is released under MIT or Apache-2.0", but no LICENSE/COPYING file is tracked and `pyproject.toml` has no `license` field. The data licences are also only partly recorded (Tahoe CC0 in `src/lppr_dag/tahoe.py:48-49`; Kang and sci-Plex have none).

#### L9 - The adapter drops metrics silently when a source path disappears
`manuscript/scripts/adapt_results.py:180-186` returns without a record when a dotted path is missing, and `:217-223` skips configs absent from `configs`. Record counts are pinned only against fixtures (`manuscript/tests/test_adapt_results.py:57-76`), while the test on the real files (`:218-232`) only checks validity and non-emptiness. A renamed key in an experiment would silently remove rows from the manuscript.

#### L10 - Comparator environment provenance is contradictory
`experiments/cb-comparators/requirements.txt:1-24` says the method repos are cloned at fixed commits and installed editable, then pins `dspin==1.5.4`, `cellot==0.1` (and `cellcap==0.1.1` in `requirements-cellcap.txt`) from PyPI. It also says "Data and results are never committed", but `experiments/cb-comparators/results.json` is tracked. `run_benchmark.py` has no per-method environment record.

#### L11 - Barcode/metadata joins are not length-checked
`scripts/prepare_controls.py:133-139` does `meta.loc[barcodes]` without an index-uniqueness check (a duplicated barcode would duplicate rows and misalign). `experiments/e3-novel/scripts/h3_kang_isg.py:97-102` uses `reindex`, silently dropping barcodes with no metadata, and `:120` does `meta.loc[barcodes_all]` without asserting the result has one row per cell. `experiments/cb-comparators/prepare_kang.py:104` concatenates the two pools' metadata without a duplicate check.

#### L12 - No per-cell QC for Tahoe
`src/lppr_dag/tahoe.py:505-565` keeps every cell; the only filter is `min_cells` per (well, cell line). Kang/sci-Plex controls use >= 500 counts and >= 250 genes (`scripts/prepare_controls.py:42-43,104-107`). No low-count, low-gene or doublet filter is applied or recorded for Tahoe.

#### L13 - Replication unit in the benchmark summaries
`experiments/cb-comparators/run_benchmark.py:410-442` reports mean/sd over 46 (donor, cell type) groups; the donor is the true biological replicate (8 donors), so the sd understates donor-level uncertainty and donors with more cell types weigh more. Similarly `scripts/run_tahoe_shared_interactions.py` compares exact-LOO elpd with a fold-level se while rows are (well, cell line) observations and the treatment unit is the well. Both are documented design choices, but a donor-level (or well-level) bootstrap would match the replication unit.

---

## What is solid (for balance)

- **Tahoe lineage**: HF dataset pinned to a revision (`scripts/fetch_tahoe.sh:27`), accession and licence recorded in code (`src/lppr_dag/tahoe.py:48-49`), checksums contiguous and complete over the downloaded range, and a JSON record with input hashes, plate/shard ranges and output hash (`scripts/prepare_tahoe.py:176-215`).
- **Unit of replication for Tahoe**: the well is documented and implemented as the unit (`src/lppr_dag/tahoe.py:5-7,50`), pseudobulk is per (well, cell line), and the interaction noise is assessed against a between-well replicate sd rather than cells (`docs/tahoe-scaleup.md` §3).
- **Storage hygiene**: nothing that belongs in git is missing from `.gitignore`, and nothing large was ever committed - no data, no `.so`, no `target/` in history; no symlinks; locks (`Cargo.lock`, `uv.lock` with hashes) are tracked and `uv lock --check` passes.
- **Annotation pipeline**: sources pinned with releases, checksums enforced at download time (`src/lppr_dag/fetch.py:143-182`), pure parsers with fixture tests, gene-order duplicates rejected (`src/lppr_dag/annotations.py:245-272`).
- **Manuscript artifacts**: regenerating from the committed experiment JSON reproduces the family tables, reports and all four figure PDFs byte-for-byte; only the per-experiment table caption path differs.

## Top 3 recommendations

1. **Close the control-cell lineage gap**: add `fetch_data.sh` + `data-checksums.sha256` for Kang (port from LPPR main), record the sci-Plex h5ad URL/accession and licence, and verify the documented hashes in `prepare_controls.py`.
2. **Remove cross-worktree coupling**: replace the absolute defaults in `prepare_kang.py` and `h3_kang_isg.py` with explicit arguments resolved through a shared data root (`paths.py`, `LPPR_DATA_RAW`), and record input hashes in each experiment record.
3. **Make committed aggregates auditable and machine-checkable**: strict JSON (`null`, not `NaN`), no timing/RSS in the diffable part, provenance (commit, input hashes, environment) in every `results.json`, and a CI job that regenerates tables/figures and fails on a diff.
