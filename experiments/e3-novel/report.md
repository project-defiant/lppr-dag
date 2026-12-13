# E3 - novel programmes: comparison and real-data behaviour

Worktree `feat/exp-novel`, branch `feat/exp-novel` (from `main` `c511484`).
Design authority: `docs/dag.md`; model: `crates/lppr-core/src/novel.rs`,
`src/lppr_dag/{model,sequential,residual,identifiability}.py`.

Every number below is in `results.json`, written by the scripts in
`scripts/` (one key per hypothesis; `common.write_results` merges).  All
experiments are recorded, including the negative ones.

## Reproduction

```bash
cargo test --workspace --exclude lppr-py
cargo clippy --workspace --exclude lppr-py --all-targets -- -D warnings
cargo fmt --check
uv run pytest
uv run python experiments/e3-novel/scripts/h1_comparison.py --seeds 0 1 2 3 4
uv run python experiments/e3-novel/scripts/h2_multiprogramme.py --seeds 0 1 2
uv run python experiments/e3-novel/scripts/h3_kang_isg.py
uv run python experiments/e3-novel/scripts/h4_robustness.py
```

The scripts build the PyO3 extension on demand the same way
`tests/conftest.py` does.  Data is never copied into the repository:
Kang raw files are read read-only from the baseline-programmes worktree and
the annotation matrix from the annotation-priors worktree (both arguments of
`h3_kang_isg.py`, defaults documented in its docstring).

## Code changes on the branch

| Commit | Change |
| --- | --- |
| `ad81fe6` | `identifiability`: `principal_angles`, `match_programmes`, `pivot_genes`, `triangular_pin` with tests |
| `3012127` | `pivot_genes` pivoted the programme axis; now pivots genes (caught by the new block-structured test) |
| `63311ab` | `fit_map` now uses L-BFGS-B (as the docstring claimed) with a finite infeasibility penalty and a final profile of `log(phi)`; empty baseline blocks accepted (`n_baseline = 0`) |
| `73188fc` | rustfmt on the PyO3 bindings (the workspace-wide fmt gate failed before this branch) |

The L-BFGS change was driven by a failing dispersion-recovery test: the old
shared-step ascent stopped on the negative-binomial feasibility boundary
with a large gradient left (`phi ~ 2` at a truth of `10`).

## H1 - orthogonality + novelty vs sequential NMF vs unconstrained

**Configuration.** 40 genes, 90 cells (66 treated), 3 cell types, `phi = 10`,
`K = 3` baseline programmes on genes 0-15 (overlapping), one positive novel
programme on genes 16-30, 5 seeds, 3 restarts per kernel estimator.
The residual is simulated directly (the L = 1 feasibility limitation below).
Estimators:

- **joint**: orthogonality + novelty prior, indicators updated by hard EM;
- **orthogonality only**: same kernel, no novelty update, all entries included;
- **unconstrained**: the same kernel with `H0` empty (no orthogonality) and no
  novelty update, on the residual;
- **sequential**: `fit_sequential` (NNLS projection + Lee-Seung NMF).

| Metric | joint | orth only | unconstrained | sequential |
| --- | --- | --- | --- | --- |
| loading angle (deg, mean +- sd) | 4.13 +- 1.15 | 4.03 +- 0.93 | 4.03 +- 0.93 | 3.88 +- 1.30 |
| abs loading correlation | 0.997 | 0.997 | 0.997 | 0.998 |
| usage correlation | 1.000 | 1.000 | 1.000 | 0.927 +- 0.010 |

- **Credible set** (hard-EM mask, threshold 0.6 across restarts): sensitivity,
  specificity and precision all `1.0` on every seed (14 of 14 true entries
  included, 0 false inclusions).  This is a MAP/EM approximate set, not a
  posterior credible set - the stage has no sampler.
- **Profiled predictive LOO** (joint vs sequential, all 66 treated cells per seed): joint wins 323 of 330 folds; mean total difference `+563 +- 84` nats (range 436-648). The joint folds are warm-started from the full-data fit and profile the held-out usage by maximum likelihood, while the sequential baseline is refitted from scratch; this is not a Bayesian LOO.
- **Rotation**: a combined `H0`/`dH` rotation changes the likelihood by at
  most `9.1e-13` (invariance confirmed) but the novelty prior prefers the
  fitted split in only 2 of 5 seeds.

**Verdict.** The profiled predictive LOO favours the joint model over
sequential NMF (+563 nats, 98% of folds), with the warm-start asymmetry in
the joint model's favour, and the hard-EM mask is exactly the true support in
this fixture.  The constraint itself is untested here: with
`dH` supported outside `H0`, the projector is the identity, so the
orthogonality-only and unconstrained fits coincide to machine precision.
The novelty prior does *not* reliably break the combined H0/dH rotation
(2/5), contrary to what the design hoped; the constraint is what excludes
that rotation, the prior is not.

## H2 - multi-programme recovery (L > 1) and the triangular pin

**Configuration.** 48 genes, `K = 2`, `L = 3`, `phi = 10`, 5 restarts, 3 seeds.
Two truths: **hard** (120 cells: strong isolated programme, a 0.6-scale one
overlapping it, a 0.25-scale weak one) and **clean** (240 cells: equal-scale
programmes on disjoint blocks).

Angles to the truth, per recovered component (sorted, mean +- sd over runs):

| Configuration | component 1 | component 2 | component 3 |
| --- | --- | --- | --- |
| hard | 6.1 +- 1.5 | 18.0 +- 3.5 | 87.2 +- 1.6 |
| clean | 5.4 +- 1.1 | 10.2 +- 1.0 | 60.8 +- 35.4 |

**Which signals recover.** The first (and in the clean case the second)
direction recovers; the weakest programme does not: its direction is
essentially orthogonal to the truth (87 deg hard, 61 deg clean).  This is
not a rotation artefact - the subspace angle is computed after SVD.

**Triangular pin.** `triangular_pin` rotates `(dH, V)` so that `dH` is lower
triangular on pivot genes with a positive diagonal (`V dH` unchanged).

| Check | hard | clean |
| --- | --- | --- |
| cross-restart min row correlation, before pin | 0.90 | 0.99 |
| cross-restart min row correlation, after pin | 0.57 | 0.43 |
| pinned negative usage fraction | 0.28 | 0.42 |
| row correlation with truth after pin (data-driven pivots) | 0.55 / 0.54 / 0.68 | 0.42 / 0.45 / 0.76 |
| row correlation with truth after pin (oracle pivots) | 0.37 / 0.30 / 0.76 | 0.51 / 0.35 / 0.69 |
| rotation-orbit likelihood difference | 2.3e-13 | 9.1e-13 |
| rotation-orbit row correlation before / after pin | 0.961 / 0.967 | 0.976 / 0.986 |

**Verdict.** Only the dominant directions are recoverable; the weakest
programme is not, in either configuration.  The post-hoc triangular pin is
**not a canonical gauge**: it makes cross-restart agreement worse
(0.90 -> 0.57, 0.99 -> 0.43), leaves 28-42% of the pinned usage negative
(not admissible for the Dirichlet model), and with oracle pivots still does
not recover the individual rows.  A triangular constraint has to be imposed
*during* estimation to identify the rows; rotating afterwards just picks a
representative that depends on the starting solution.  This is the honest
negative answer to the "triangular rotation pinning" hypothesis.

## H3 - Kang IFN-beta: are the novel programmes ISGs?

**Configuration.** Kang 2018 PBMC, 200 IFN-beta treated + 200 untreated
cells (8 cell types), 1500 most variable genes on the frozen 8,248-gene
order, `K = 4` NMF of the untreated cells as `H0`, `L = 2` novel programmes.
ISG set: Reactome `R-HSA-913531` Interferon Signaling (205 genes, primary)
and GO:0034340 response to type I interferon (39 genes, secondary).

Positive control: the ISG set does respond to treatment, but weakly in this
panel - AUROC of |log2 fold change| for ISG membership is 0.61; ISG15 rises
3.92 log2, STAT1 only 0.48 (many ISGs are not strongly induced in PBMC
subsets or are below the HVG cut).

| Arm | ISG AUROC (primary) | precision@20 | mean score ISG / other |
| --- | --- | --- | --- |
| H0-only projection residual | 0.753 | 0.40 | 1.81 / 0.38 |
| sequential NMF on residual | 0.753 | 0.40 | 0.55 / 0.12 |
| unconstrained kernel (spike-and-slab, hard EM) | 0.753 | 0.40 | 1.42 / 0.30 |

- The three rankings are effectively the same (AUROC 0.753 for all): the
  kernel's novel programme is the residual mean, so it adds nothing over the
  H0-only projection for ISG discovery.
- The ISG set is nonetheless enriched in the residual: 0.40 precision@20
  against a 205/1500 = 0.137 base rate (2.9x).
- The **constrained** arm is **infeasible** on this dense real `H0`:
  `initial state is not feasible: the log density is -inf`.  H3 uses
  `L = 2`, so this is *not* the L = 1 sign argument of H1: at L > 1 the mean
  can be positive even when single `dH` rows are signed.  H4's feasibility
  check also refuses at `L = 2`, so the only recorded fact is the refusal of
  the current initialisation; its root cause is the mean-positivity
  requirement, not the number of programmes.
- The unconstrained fit estimates `phi = 0.029` (heavy overfitting) and
  includes 2948 of 3000 entries despite the novelty prior.

**Verdict.** On real data the discovered novel programme does not correspond
to more ISGs than the plain H0 projection does - all three arms are
identical at AUROC 0.753.  The ISG response itself is weak in this panel, so
the comparison is underpowered; and the constrained model cannot be fitted
at all on this dense H0 at `L = 2` (the mean-positivity refusal is recorded
at `L = 1` and `L = 2` in H4).  The real-data evidence for the novel
component is therefore inconclusive, leaning negative.

## H4 - robustness: masked projector, spike, gradient, noise

- **Masked projector** (dense overlapping `H0`, random masks at 100%, 60%,
  30% inclusion, 6 seeds, rank-deficient `H0` in a third of the runs):
  maximum orthogonality violation `1.1e-14`; excluded entries exactly `0.0`.
  The pseudo-inverse path (masked genes that `H0` needs) and rank-deficient
  `H0` are both covered.
- **Spike enforcement**: moving 5 excluded raw coordinates to `1e3` changes
  `dH` by exactly `0.0`.
- **Gradient under a mask**: on a feasible state built from `simulate_novel`
  (`logp = -157.8`), finite differences of `logp` for `A` and `V`
  coordinates agree with `logp_grad` with maximum relative error `1.5e-8` at
  `eps = 1e-6` (10 checks).  The check now raises on a non-finite finite
  difference instead of silently returning zero; the previous version ran on
  an infeasible state (`logp = -inf`), where every gradient entry is zero and
  every finite difference is NaN, and reported a false pass.
- **Noise levels** (L = 1, 2 seeds x 3 size-factor scales): loading angle
  (deg, mean +- sd) at `phi = 1`: 9.4 +- 7.0; `phi = 5`: 6.7 +- 2.8;
  `phi = 20`: 4.2 +- 1.0; `phi = 100`: 6.3 +- 3.8.  No infeasible fits.
  Recovery degrades at low dispersion, where the counts are noisiest.
- **Mask feasibility on a dense `H0`**: the initial state is infeasible for
  every mask fraction tested (1.0, 0.8, 0.6, 0.4, 0.2), at **both** `L = 1`
  and `L = 2`.  At `L = 1` the reason is explicit: `V > 0` forces
  `dH >= 0`, and no non-zero non-negative vector is orthogonal to a dense
  positive `H0`.  That sign argument does not apply at `L = 2`; the recorded
  fact there is the refusal itself, caused by the mean-positivity
  requirement on the projected initial state.

**Verdict.** The masked projector and the spike are numerically exact and the
masked gradient is correct.  Noise hurts at low dispersion as expected.  The
kernel's feasibility requirement, not the projector, is the real limit on
dense `H0`.

## Limitations and open questions

1. `L = 1` on a dense `H0` has (essentially) an empty feasible set because
   `V > 0` makes `sign(mu) = sign(dH)`.  At `L = 2` the initial state is
   still refused (H3 and H4), so raising `L` alone does not rescue real-data
   fits: the model needs a parameterisation whose mean is positive by
   construction.
2. MAP fitting is still fragile: even after the L-BFGS change, on the hard H2
   problem the truth state has a log density about 200 nats above the fitted
   one; the optimiser stops at the feasibility boundary.  A sampler or a
   by-construction positive mean is the real fix.
3. The triangular pin must be imposed during estimation to be a gauge;
   post-hoc it is representation dependent.  This is the main H2 finding.
4. The novelty prior does not reliably break the combined `H0`/`dH` rotation
   in the H1 fixture.
5. The ISG comparison is underpowered: the ISG set itself is only weakly
   differential in the selected Kang panel.
