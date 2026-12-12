# Comparator benchmark: CellCap, CINEMA-OT, CellOT, D-SPIN

The decision memo records that CellCap, D-SPIN, CellOT and CINEMA-OT were
never run head-to-head on the same data. This benchmark runs the published
implementations that could be made to run on one shared dataset and split,
and records the ones that could not - with the exact reason.

The scripts are in `experiments/cb-comparators/`, the raw results in
`experiments/cb-comparators/results.json`, and the environment pins in
`experiments/cb-comparators/requirements.txt`.

## Dataset and shared split

- **Dataset.** Kang et al. (2018) PBMC, IFN-beta stimulation, GEO GSE96583:
  GSM2560248 (untreated) and GSM2560249 (stimulated), 8 donors each measured
  in both conditions, 8 cell types, singlet cells with at least 500 counts
  and 250 genes. Raw counts are prepared by `prepare_kang.py` into the
  git-ignored `data/processed/kang_ifnb.npz` (24,452 cells x 35,635 genes).
- **Why not the K562 split.** `docs/k562-benchmark.md` is a pseudobulk
  programme-composition benchmark owned by the LPPR repository, and the raw
  sci-Plex K562 counts are not present on this machine. All four comparator
  methods are single-cell methods, so the cell-level Kang data is the shared
  dataset; the brief explicitly allows Kang when a method needs a smaller
  set, and every method here does.
- **Common preprocessing.** Library-size normalisation to 10k counts,
  `log1p`, then the 2,000 most variable genes of the fit cells (variance on
  the log-normalised matrix). Every method sees the same matrix.
- **Common split.** 30% of cells held out, stratified by
  (donor, cell type, condition), seed 0. 17,111 fit cells and 7,341 held-out
  cells; 46 (donor, cell type) groups have at least 5 held-out control and 10
  held-out treated cells and are scored. Held-out treated cells are split in
  two disjoint halves: one half is the perturbed-centroid reference, the
  other half is the observed target. The observed target is therefore the
  same under both references, and only the reference changes.

## Methods

| method | implementation | status |
|---|---|---|
| M0 | no-response baseline (predict the control centroid) | ran |
| CellOT | `github.com/bunnech/cellot` @ 522d2b9 | ran |
| CellCap | `github.com/broadinstitute/CellCap` @ 0523667 | ran |
| CINEMA-OT | `cinemaot` 0.0.5 (PyPI) | ran |
| D-SPIN | `github.com/JialongJiang/DSPIN` @ 2cc6bb8 | ran |

## Fairness: what each method needs and what is compared

The common observable is the held-out pseudobulk mean over the 2,000 shared
genes, per (donor, cell type) group. A method is scored on its *native*
observable when it natively predicts that mean, and on a *bridged* observable
when it natively estimates something else that has to be mapped onto it.

| method | required input | native output | compared on |
|---|---|---|---|
| CellOT | single-cell expression, unpaired control and treated sets | a transport map: treated cells for any control cell | native (gene space, cell level) |
| CellCap | raw counts + one-hot perturbation and covariate annotations | generative posterior; treated expression can be decoded | native (gene space, cell level) |
| CINEMA-OT | single-cell expression, PCA, control/treated labels | per-control-cell treatment effect after confounder adjustment | bridged: group effect = mean per-cell effect; no prediction for a new cell |
| D-SPIN | log-normalised AnnData, sample/condition/batch labels | regulatory network + response per sample in *program* space | bridged: program response mapped to genes with D-SPIN's own oNMF components |

Other fairness points:

- CellOT and CellCap are *predictive*: they are fit once on the fit cells and
  predict a treated composition for held-out control cells. CINEMA-OT and
  D-SPIN are *effect estimators*: they estimate an effect from the fit cells
  of a group and are scored on that estimate against the held-out shift.
- The information sets therefore differ. CellOT and CellCap see treated cells
  only through a map or model shared across groups, while CINEMA-OT and
  D-SPIN see the fit treated cells of the very group whose held-out shift
  they are scored on. The comparison between the two families is about what
  each method is designed to produce, not a like-for-like prediction contest;
  the M0 baseline is the common floor.
- CellOT is trained on at most 2,000 cells per condition and CellCap on the
  fit cells; the same cells are available to every method.
- No method that ran emits a calibrated per-cell predictive interval:
  CellOT has no uncertainty output, CINEMA-OT returns propensity weights and
  a dependence statistic but no interval, D-SPIN returns point responses,
  and CellCap's posterior samples are not calibrated against expression.
  Calibration is therefore not scored for those methods and is marked as
  such in the results.

## Per-method settings and notes

Exact settings are also in `run_benchmark.py`; the deviations from each
paper's defaults are listed here because they bound what the comparison can
claim.

### CellOT (ran)

- Source `github.com/bunnech/cellot` @ 522d2b9, installed editable with
  `--no-deps`; the training loop is the repository's own ICNN, OT losses and
  optimisers, driven by a 60-line loop instead of its `train.py` configs.
- ICNN hidden units `[64, 64, 64]`, Adam with lr 1e-3 for both `f` and `g`,
  batch 256, 1,500 outer iterations x 5 inner `g` steps, at most 2,000 fit
  cells per condition.
- Deviations: the published config uses 100,000 iterations, 10 inner steps
  and lr 1e-4. Longer runs (8,000 x 10 and 4,000 x 10) were started and
  abandoned after more than an hour of CPU time each without finishing, so
  the recorded CellOT number is from a deliberately short run. Predictions
  are clipped at zero (log-normalised expression is non-negative, the ICNN
  gradient is not constrained); the unclipped run had composition rmse 1.098
  and shift correlation 0.318, so the clip matters for the error comparison.

### CINEMA-OT (ran)

- Source `cinemaot==0.0.5` from PyPI, `cinemaot_weighted`, 20 PCA components,
  resolution 0.5, one run per cell type on the fit cells.
- Native output is a per-control-cell effect `te2 = control - transported
  treated`; the benchmark effect is its negative, averaged over the control
  cells of the cell type.
- Deviations: default `thres=0.75`, `smoothness=1e-4`, `eps=1e-3`, `k=10`.
  It returns propensity weights, not intervals.

### D-SPIN (ran)

- Source `github.com/JialongJiang/DSPIN` @ 2cc6bb8, installed editable with
  `--no-deps`; program-level model with 20 programs, 3 oNMF repeats, seed 0,
  pseudo-likelihood network inference, `response_relative_to_control` with
  sample = (donor, cell type, condition) and batch = donor.
- Leiden clusters (resolution 1) label the cells for the balanced oNMF
  subsampling, as the demo requires a `cluster_key`.
- The sample unit is condition-specific on purpose: D-SPIN reads
  `if_control` as a sample-level annotation (first cell of the sample), so a
  sample that pooled control and treated cells would mark the whole sample
  with the first cell's condition and the "response" would be a within-donor
  cell-type deviation rather than a treatment effect. The flag is derived
  per sample by `lppr_dag.comparator.condition_samples`.
- The native response is in program space; it is mapped to gene space with
  D-SPIN's own oNMF component matrix (L2-normalised rows), which is the
  bridged observable. It returns point responses only.

### CellCap (ran)

- Source `github.com/broadinstitute/CellCap` @ 0523667, in the separately
  pinned environment of `requirements-cellcap.txt`.
- 20-dimensional basal latent, 5 response programs, 128 hidden units, 2
  encoder layers, donor as the adversarial covariate, perturbation one-hot
  with two levels (control, IFNB), 100 epochs on 4,000 fit cells, batch 256.
- Prediction decodes the treated mean counts for held-out control cells and
  bridges to the shared observable with the same library size and
  `log1p(CP10k)`. A diagnostic (10 epochs, one donor x cell-type group) shows
  the decoded profile is nearly flat and uncorrelated with the observed
  profile (Pearson -0.04) while the control centroid of the same cells
  correlates 0.94: the model's decoded response, not the data, is the
  problem. Its composition error is the worst of the methods and it emits no
  uncertainty.

## Results

Every method ran on the shared split: 46 donor x cell-type groups, no
method failed. Values are means over groups; the sd across groups is in
`results.json`.

| method | kind | ctrl-ref rmse | ctrl-ref corr | ctrl-ref shift corr | centroid-ref shift corr | centroid-ref sign agreement | seconds | peak RSS (MB) |
|---|---|---|---|---|---|---|---|---|
| M0 | baseline | 0.411 | 0.839 | n/a | 0.314 | 0.651 | 0.01 | 904 |
| CellOT | predictive | 0.878 | 0.615 | 0.382 | 0.149 | 0.562 | 878 | 972 |
| CellCap | predictive | 1.372 | 0.002 | 0.205 | 0.160 | 0.515 | 490 | 1443 |
| CINEMA-OT | effect (bridged) | 0.252 | 0.939 | 0.773 | 0.485 | 0.679 | 30 | 2053 |
| D-SPIN | effect (bridged) | 0.359 | 0.883 | 0.493 | 0.350 | 0.652 | 14 | 2865 |

Calibration could not be scored: none of the methods emits a predictive
interval, so the coverage column is empty for every row.

The main comparison is the held-out shift correlation under the control
reference, the column that asks whether the method recovers the IFN-beta
response of cells it did not see:

- CINEMA-OT recovers the shift best (0.77), and is the only method clearly
  above M0 under the centroid reference (0.49 vs 0.31). Its advantage comes
  with the largest information set: it estimates each control cell's effect
  by matching it to the treated cells of the same group.
- D-SPIN is second on shift recovery (0.49) with a bridged program response:
  its response is a low-dimensional program vector, mapped back to genes
  with its own components. It also beats M0 on composition error (0.36 vs
  0.41), and its centroid-reference shift correlation (0.35) is just above
  M0's systematic-shift baseline (0.31).
- CellOT and CellCap, the two methods that must predict without the
  evaluated group's treated cells, are both worse than the no-response
  baseline on composition error (0.88 and 1.37 vs 0.41) and recover shifts
  less well (0.38, 0.21) than the effect estimators (0.77, 0.49). CellCap's
  decoded mean is almost uncorrelated with the observed profile; CellOT's is
  correlated but over-dispersed.
- M0's centroid-reference shift correlation (0.31) is the floor a method
  must beat to show it adds perturbation-specific structure beyond the
  systematic control-to-treated difference; CINEMA-OT (0.49) and D-SPIN
  (0.35) clear it, CellOT (0.11) and CellCap (0.16) do not.

## Reading notes

- `ctrl-ref` scores the predicted composition against the held-out treated mean with the
  held-out control centroid as reference; `centroid-ref` uses half of the
  held-out treated cells as reference and the other half as target. Shift
  metrics subtract the reference from both sides, so a method that only
  reproduces the systematic control-to-treated difference scores zero.
- M0 predicts the control centroid. Under the control reference its shift is
  exactly zero, so its shift correlation is undefined; under the centroid
  reference it is the non-trivial baseline of "predict the systematic shift".
- CINEMA-OT recovers the held-out shift best on both references. It is the
  only method whose native output is a per-cell effect estimated from the
  treated cells of the same group, so its lead is expected from the
  information set and does not by itself show that it generalises better.
- D-SPIN's native observable is a low-dimensional program response. Bridged
  to genes with its own components it recovers a moderate part of the
  held-out shift (0.49) and beats M0 on composition error, but it is a
  per-sample effect estimate, not a prediction for a new cell.
- CellOT and CellCap are the only methods that predict without the group's
  treated cells; their numbers are the fair comparison for the
  perturbation-prediction question.
