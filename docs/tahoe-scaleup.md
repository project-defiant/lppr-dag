# Tahoe-100M scale-up: preparation, power and shared interactions

Date: 2026-12-12/13. Source: **Hugging Face `tahoebio/Tahoe-100M`**, revision
`349e2a55f5538a3e73b32a06c6bdd8e9e87011e8`, licence **CC0-1.0**. Fetched by
`scripts/fetch_tahoe.sh`, prepared by `scripts/prepare_tahoe.py`, interacted
by `scripts/run_tahoe_shared_interactions.py`. The machine-readable records are
the git-ignored `data/processed/tahoe.json` and the committed
`docs/tahoe-power.json` and `docs/tahoe-shared-interactions.json`.

Tahoe-100M is a mixed-cell spheroid screen: each well of a 96-well plate is
treated with one compound at one dose, and the well contains cells from about
50 cancer cell lines. **The well is the treatment unit; a cell is never a
replicate**, and the cell line is a per-cell readout inside the well.

This is the scale-up of the first Tahoe preparation (one plate, documented in
the LPPR proof-of-concept repository). The preparation primitives were ported
into `lppr_dag.tahoe`; on plate4 alone the port reproduces the earlier
prepared tensors **exactly** (max |difference| = 0 on `y`, `x`, `usage` and
`activity`, all 4,596 rows).

## 1. Data acquired

The atlas is 95,624,334 cells in 3,388 parquet shards (338 GB compressed),
14 x 96-well plates, 378 compounds plus DMSO at three doses (0.05, 0.5 and
5 uM), 50 cell lines. The shards are stored in contiguous per-plate blocks,
so a plate is a contiguous shard range (~22 GB).

| file | content |
|---|---|
| `metadata/{sample,gene,drug,cell_line}_metadata.parquet` | small metadata tables |
| `shards/train-00000` ... `train-01204-of-03388.parquet` | 1,204 shards, 113 GB |

`config/tahoe-checksums.sha256` pins the published Hugging Face LFS sha256 of
every downloaded file; `sha256sum -c` verified all 1,204 shards before use.

Shard ranges of the downloaded plates (verified by reading the plate column
of the boundary shards):

| plate | shards | status |
|---|---|---|
| plate4 | 0-235 (+ mixed shard 236) | complete |
| plate5 | 237-475 | complete |
| plate6 | 476-717 | complete |
| plate7 | 718-959 | complete |
| plate8 | 960-1201 | complete |
| plate9 | 1202-1204 | **incomplete, excluded** |

Shard 236 mixes plate4 and plate5 and is skipped. The last three downloaded
shards are the beginning of plate9; a plate with only 3 of its ~240 shards
has sparse wells and a noisy control reference, so plate9 is dropped
(`--exclude-plates plate9`) and only complete plates enter the analysis.

**Why five plates.** Disk is not the binding constraint (1.6 TB free, 22 GB
per plate). The binding constraints are the download link (~10-15 MB/s at
the time of the run) and the aggregation cost (~11 minutes per plate on one
core). The scientific return is on the interaction condition axis: every
plate adds 96 wells of new (compound, dose) conditions - 96 more columns of
the cell-line x condition interaction - and more DMSO wells that replicate
the line x well technical sd. Five complete plates is the largest subset
within the task's time budget; the scaling table below shows the edge after
each plate, so the reader can see where returns flatten.

## 2. Preparation

Genes are matched to the frozen order by **Ensembl id**, never by symbol:
8,242 of the 8,248 frozen anchor genes are measured, 6 are zero-filled.
Normalisation and projection follow the sci-Plex chemical-perturbation
convention: per (well, cell line) pseudobulk, `log1p(CPM)` over all measured
genes, z-scored across the frozen genes, two-block signed encoding, NNLS on
the frozen two-block K562 basis, and a 1e-6 composition floor.

Rows are (well, cell line) groups with at least 50 cells (controls at least
10). The DMSO reference composition is estimated once per cell line from
**every control well of every plate** (12 wells), then used as `x` for all
rows of that line.

| quantity | value |
|---|---|
| plates | 5 (plate4 - plate8) |
| wells | 480 (12 DMSO) |
| cell lines | 50 |
| rows | 22,895 |
| cells used | 33,567,802 |
| cells per row, min / median / max | 11 / 1,260 / 14,941 |
| cells per well, min / median / max | 11,652 / 66,090 / 192,420 |
| control rows / wells | 598 / 12 |
| cell lines without a control | none |
| active programmes (max share > 1e-3) | 10 of 12 (0 and 5 at the floor) |

Per-plate cells range over the plates because a few (well, line) groups fall
below the 50-cell threshold in every plate; the pseudobulk of a row does not
depend on the other plates.

## 3. Power assessment

### 3.1 Design (all 14 plates' metadata)

| quantity | value |
|---|---|
| wells | 1,344 (14 plates x 96) |
| DMSO control wells | 31 |
| compounds | 378, each at all 3 doses |
| (compound, dose) conditions | 1,134 |
| wells per condition, median / mean / max | 1 / 1.16 / 16 |
| conditions with one well | 972 |
| conditions with two wells | 158 |

A well is one compound at one dose, so a compound's main effect is fully
confounded with its well: 972 of 1,134 conditions have a single well and no
independent replicate. Within-well contrasts remove additive well effects but
not cell-line-specific well variation; only replicated conditions can
separate the two.

### 3.2 Detection edge and between-well replicate sd

The per-entry interaction noise is the MAD residual sd of the additive
(cell line + condition) model on the prepared rows; the Marchenko-Pastur edge
for a rank-1 signal is `sd (sqrt(50) + sqrt(n_conditions))`. The between-well
replicate sd is the pooled within-(cell line, condition) sd of wells that
share a condition. The scaling table re-estimates both on the rows of the
first N plates:

| plates | conditions | rows | interaction sd | MP edge | singular values above edge | top singular | replicate df | replicate sd | replicate-implied edge |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 95 | 4,596 | 2.95e-3 | 4.97e-2 | 43 | 0.305 | 50 | 5.41e-3 | 0.091 |
| 2 | 188 | 9,191 | 3.87e-3 | 8.04e-2 | 52 | 0.500 | 197 | 5.75e-3 | 0.119 |
| 3 | 281 | 13,783 | 3.83e-3 | 9.13e-2 | 72 | 0.652 | 344 | 6.37e-3 | 0.152 |
| 4 | 373 | 18,318 | 4.92e-3 | 1.30e-1 | 49 | 1.191 | 539 | 1.02e-2 | 0.270 |
| 5 | 466 | 22,895 | 5.78e-3 | 1.66e-1 | 47 | 1.491 | 687 | 1.06e-2 | 0.305 |

The sd and edge are medians over the active programmes; the top singular is
the largest over all programmes; the replicate-implied edge is
`replicate sd x (sqrt(50) + sqrt(n_conditions))`. The one-plate row
reproduces the earlier one-plate assessment exactly (edge 4.966e-2, 43 above
edge), because both statistics depend on `y` only.

In the five-plate subset only two conditions are replicated: DMSO (10 wells)
and Adagrasib at 0.05 uM (6 wells, one per plate). The 98 replicated
(line, condition) groups are 50 DMSO groups (448 df) and 48 Adagrasib
groups (239 df), 687 pooled df. The replicate sd therefore measures line x well variation
from DMSO and from one compound; it is a lower bound for compound wells that
are not replicated.

### 3.3 What the scale-up changes

- **Conditions grow 4.9x** (95 -> 466) and replicate df 13.7x (50 -> 687).
- **The edge grows, the signal grows faster.** The MP edge grows 3.3x
  (0.050 -> 0.166, driven by `sqrt(n_conditions)`), while the strongest
  singular value grows 4.9x (0.305 -> 1.49): the strongest component is now
  9.0 median edges (it was 6.1), and every active programme keeps 4-8
  singular values above its edge.
- **The technical scale is now measured, not assumed.** The between-well
  replicate sd doubles from 5.4e-3 (one DMSO pair per line) to 1.06e-2, and
  its implied edge (0.305) is 1.8x the interaction-MP edge (0.166): components
  between the two are equally consistent with line x well technical
  variation. The replicate sd is itself a lower bound (few replicated
  compounds), so the MP edge remains an optimistic threshold and the
  technical edge a pessimistic one.
- **The above-edge count does not keep growing** (43, 52, 72, 49, 47): the
  spectrum gains magnitude faster than it gains above-edge components, which
  is what a low-rank signal in growing noise looks like.

## 4. Shared-interaction model

The shared low-rank interaction adds `Delta_p = Q L C_p Q^T` to the shared
level-1 response of condition `p` (Helmert basis `Q`, shared loadings `L`,
per-condition horseshoe scores `C_p`; code from the LPPR shared-interaction
work, readout ported to `lppr_dag.shared_interactions`). The sampler is the
LPPR `Level1Model` extension (LPPR main, read-only).

Protocol: 12 conditions chosen evenly from the label-sorted condition list,
572 rows (47-48 rows per condition), 4 folds stratified within condition,
exact leave-one-fold-out elpd (refit per fold, held-out density from the fold
posterior), draws 100 / warmup 200 / target acceptance 0.99, seed 0. Rows are
(well, cell line); `target` is the compound of each condition.

| model | elpd | per-fold | seconds | peak RSS (MB) |
|---|---|---|---|---|
| diag (M2) | 41,813.71 | 10,376.6, 10,583.6, 10,306.8, 10,546.7 | 269 | 72 |
| full (M3) | 41,788.28 | 10,374.2, 10,581.8, 10,301.0, 10,531.3 | 166 | 72 |
| shared:1 | 42,147.29 | 10,374.5, 10,784.4, 10,463.7, 10,524.7 | 536 | 74 |
| shared:2 | 42,423.74 | 10,531.9, 10,821.3, 10,302.1, 10,768.4 | 563 | 75 |
| shared:3 | 42,559.63 | 10,597.7, 10,847.3, 10,303.3, 10,811.4 | 603 | 76 |

Paired exact-elpd differences (fold-level standard error). Higher elpd is
better and a difference is written `first - second`, so a positive value
favours the first model:

| comparison | difference | se | verdict |
|---|---|---|---|
| full - diag | -25.4 | 12.5 | diag (M2) better by 25.4 at 2 se - weak evidence |
| shared:1 - full | +359.0 | 217.1 | no evidence |
| shared:2 - full | +635.5 | 223.7 | shared:2 better at 2 se |
| shared:3 - full | +771.4 | 258.6 | shared:3 better at 2 se |
| shared:1 - diag | +333.6 | 224.0 | no evidence |
| shared:2 - diag | +610.0 | 221.4 | shared:2 better at 2 se |
| shared:3 - diag | +745.9 | 256.5 | shared:3 better at 2 se |

The rank grid over r = 1-3 selects **r = 3** by total elpd. The diagonal
response (M2) is nominally better than the full response (M3) by 25.4
(se 12.5); the shared ranks beat both.

### Interaction readout

The readout is prior-conditional: at r = 3 the interaction magnitude is set
by the horseshoe global scale `tau`, so it was run with three chains at the
estimated scale and at two fixed scales (0.1 and 0.03), 200 draws after 400
warmup each, target acceptance 0.99. `interaction[p, j, l]` is the extra
change of programme `j` caused by the state along programme `l` in condition
`p` that the shared response does not explain; the score is the Frobenius
norm of condition `p`'s interaction matrix.

| scale | tau median [95%] | R-hat | bulk ESS | max \|interaction\| pooled | per-chain max | top entries excluding 0 | divergences |
|---|---|---|---|---|---|---|---|
| estimated | 1.91e-21 [9.8e-135, 5.9e-2] | 2.95 | 3 | 0.084 | 4.8e-48, 0.251, 1.1e-6 | 0/10 | 58 |
| 0.1 | fixed | - | - | 0.197 | 0.572, 0.131, 0.205 | 6/10 | 61 |
| 0.03 | fixed | - | - | 0.084 | 0.200, 0.115, 3.5e-5 | 0/10 | 263 |

R-hat and bulk ESS are rank-normalised split diagnostics on `log tau` across
the chains (not applicable when the scale is fixed).

The estimated-scale `tau` posterior is not converged (R-hat 2.95, bulk ESS 3):
the chains disagree and the per-chain interaction maxima span 4.8e-48 to
0.251. At fixed scales the interaction is non-zero but likewise chain-unstable
(0.131-0.572 at scale 0.1, with 61 divergences). No scale gives a converged,
chain-stable readout, so no entry-level claim is made; the readout illustrates
that cross-talk entries can be large (up to ~0.6) when `tau` is fixed, not that
a particular entry is non-zero.

**Reconciliation with the LOO gain.** The exact-LOO gain of shared:3 over M3
(+771.4, se 258.6) measures the predictive value of the shared low-rank
parameterisation of the response, which regularises the per-condition
response matrix; it does not require the interaction scores `C_p` to be
non-zero. The `tau` posterior sits near zero with a long upper tail (the
funnel), so the interaction is shrunk away in the full-data posterior while
the parameterisation still predicts held-out rows better: the LOO comparison
is the evidence for the parameterisation, the readout is not evidence for a
non-zero interaction.

## 5. Reproduce

```bash
scripts/fetch_tahoe.sh --start-shard 0 --end-shard 1205   # 113 GB, git-ignored
uv run python scripts/prepare_tahoe.py --exclude-plates plate9
uv run pytest tests/test_tahoe.py tests/test_shared_interactions.py
PYTHONPATH=src LPPR_SRC=/path/to/LPPR/main/src \
  uv run python scripts/run_tahoe_shared_interactions.py \
  --n-conditions 12 --n-folds 4 --draws 100 --warmup 200 --target-accept 0.99 \
  --readout-scales estimated,0.1,0.03 --readout-chains 3
```

Runtime and memory: the 1,204-shard aggregation and projection took 3,064 s
on one core (the dense running total is bounded by
`n_groups x 8,248` float64, ~1.6 GB for ~24k groups, plus row-group sparse
chunks; the machine has 121 GB). The interaction LOO took 166-603 s per model
kind (parallel workers); the nine readout chains took 237-387 s each in
parallel, and each worker used under 80 MB RSS.

## 6. Limits

- Five of fourteen plates are prepared. plate9 is incomplete and excluded;
  shard 236 (mixed plates) is skipped. The full-atlas design counts use the
  metadata of all 14 plates.
- A compound's main effect is confounded with its well, and a cell-line
  specific well effect is confounded with the interaction for single-well
  conditions. Within the five-plate subset only DMSO and Adagrasib@0.05 are
  replicated, so the replicate sd is estimated from two conditions across
  plates and is a lower bound for unreplicated compound wells.
- The interaction residual used for the noise estimate contains the signal,
  so the MP edge is conservative, while the MAD can be deflated when most
  entries of a programme sit at the composition floor (programmes 9 and 4
  have tiny sds and tiny edges); the technical edge from replicate wells is
  the pessimistic counterpart.
- The interaction readout uses 12 of 466 conditions and is not converged at
  any horseshoe scale (estimated-scale tau R-hat 2.95, bulk ESS 3; 2-125
  divergences per chain); it is a prior-conditional illustration, not a
  condition-level screen. The LOO comparison, not the readout, is the
  evidence for the shared parameterisation. The exact-LOO standard errors
  are computed from four folds.
- The projection transfers a CRISPRi K562 basis onto a chemical screen of 50
  other lines; programme usage is a projection, not a validated biological
  state (the same caveat as sci-Plex).
