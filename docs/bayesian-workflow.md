# Bayesian workflow gate - structural effects (stage 3)

Every model change is recorded against the seven-step Bayesian workflow
protocol (Gelman et al., *Bayesian Data Analysis* 3rd ed. and the 2020
*Bayesian Workflow* paper). The gate definition is owned by the LPPR
documentation; this file records the outcome for the structural-effects stage.
A step that cannot be run in this environment is marked **NOT RUN** with the
reason, never silently skipped.

The component under test: the compositional usage regression

```text
U[c, :] ~ Dirichlet(alpha0 * softmax(
    mu0 + gamma[:, t[c]] + delta[d[c], p[c], :] + b[c] . zeta))
delta[group, k] ~ Normal(0, tau_d^2),  tau_d ~ HalfNormal(0.5)
gamma[k, t] free only on marker pairs
```

over the design of `StructuralData`. Evidence is the Rust suite
(`cargo test --workspace --exclude lppr-py`) and the Python suite
(`uv run pytest`).

| step | verdict | numbers |
| --- | --- | --- |
| 1 prior predictive | PASS | `prior_predictive_max_share_is_plausible`: 2,000 draws from the model's own prior scales give a 97.5% quantile of the maximum programme share of 0.860 < 0.95. The softmax keeps every draw on the simplex, so the check is about degenerate usage, not validity. |
| 2 fake data | PASS | `planted_effects_are_recovered_from_simulated_usage` and `test_map_fit_recovers_planted_effects`: 60 cells, 3 programmes, 2 donors, 2 perturbations, 3 cell types, Dirichlet noise at `alpha0 = 25`. MAP recovery correlation 0.929 for `delta` and 0.968 for the marker `gamma`; `alpha0` 28.0 against 25.0 planted; `tau_d` 0.241 against 0.35 planted (shrunken, as partial pooling predicts). |
| 3 SBC | NOT RUN | SBC needs many NUTS fits with the generating prior equal to the inference prior. The budget covered the fake-data recovery and one sampler run; NUTS itself is exercised by step 5. |
| 4 PPC | NOT RUN | There is no observed data set in this stage (data stays out of git), and a plug-in PPC on data simulated from the model would only restate step 2. |
| 5 diagnostics | PARTIAL | `nuts_returns_finite_draws_with_diagnostics`: one chain, 30 kept draws (30 warmup), seed 1, initialised at the MAP: 0 divergences, step size 0.297. R-hat and ESS need independent chains and are not reported. |
| 6 exact LOO / LODO | NOT RUN | This stage adds no competing model and the validation design has no held-out group; there is nothing to compare by elpd. |
| 7 prior sensitivity | PASS | `marker_effect_signs_survive_a_prior_scale_grid`: with `tau_gamma` at 0.25 and 1.0, at least three quarters of the planted marker effects keep their sign and match the truth. The posterior-level sweep of `tau_delta` is in `docs/prior-sensitivity.json` (last section). |

Outcome: **accepted with concerns** - steps 1, 2 and 7 pass, step 5 is partial
(single chain), and steps 3, 4 and 6 are NOT RUN with their reasons. The
concerns are the unrun SBC and the single-chain diagnostics, both of which
need a larger sampling budget, not a model change.
# Bayesian workflow

The seven-step gate of `docs/dag.md` section 5, recorded for the baseline
programme stage. The canonical step list and the table live in
`lppr_dag.workflow`; the numbers are in `docs/bayesian-workflow.json`
(diagnostics, PPC, recovery), `docs/loo.json` (held-out predictive checks),
`docs/calibration.json` (the calibration round) and
`docs/bayesian-workflow-before.json` (the pre-fix diagnostic run).

| Step | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Prior predictive | done | `crates/dag-core/tests/simulate.rs`, `docs/bayesian-workflow.json` | Prior draws are valid simplices (U from its Dirichlet) and the implied counts are finite. |
| Fake data | done | `crates/dag-core/tests/sampler.rs`, `tests/test_reference.py`, `docs/bayesian-workflow.json` | Planted H0 recovered by NUTS and by the NumPyro reference; gamma is recovered when the usage prior is tight and is weakly identified otherwise. |
| SBC | done | `scripts/run_calibration.py`, `docs/calibration.json` | Powered run: 400 simulations. H0, eps0, gamma, phi0 and u_free are miscalibrated; mu0 and log_phi are not - see the calibration round below. |
| PPC | done | `docs/calibration.json` | Per-block composition ILR mean / dispersion, zero fraction and activity on the Kang panel: all four blocks reject at p < 0.05. |
| Diagnostics | done | `docs/calibration.json` | 4 chains x 600 draws after 1,000 warm-up on the Kang panel: 469 divergences. Rank-normalised R-hat < 1.01 and bulk/tail ESS > 400 fail for U, u_free, gamma, mu0 and phi0. |
| Exact LOO | partial | `scripts/run_loo.py`, `docs/loo.json` | Exact leave-one-cell-out on the synthetic panel (one refit per cell, latent U integrated by Monte Carlo) and PSIS-LOO with Pareto-k on the Kang panel; exact LOO on the real panel is deferred because it needs one refit per held-out cell. |
| Prior sensitivity | done | `docs/prior-sensitivity.json` | Posterior-level sweep of `alpha0`, `tau_a`, the `eps0` slab and `tau_delta`: one hyperprior at a time, the same data refitted under every value, in a fixed-truth and a matched-SBC mode - see "Posterior-level prior sensitivity" below. |

## Geometry fixes

Three exact gauge directions were removed from the NUTS target (each with a
finite-difference-checked gradient):

1. `eps0` columns sum to zero - a constant added to a column shifts all H0
   logits of that gene and leaves H0 unchanged;
2. `gamma` is double-centred - a constant added to a column is absorbed by
   the softmax, a constant added to a row by `mu0`;
3. `mu0` and `phi0` sum to zero - the programme shift of the softmax
   argument.

Before the fixes the chains wandered along those near-flat ridges (`gamma`
ESS 18 / 600 in a diagnostic run); after them the remaining difficulty is the
genuine weak identifiability of `gamma`, not a missing constraint.

## Diagnostics before and after

Settings differ between the first record and the final run because the first
run was deliberately short; the table states them so the numbers are not
compared out of context.

| Run | Model | Chains x draws | R-hat median / max | ESS median | Divergences |
| --- | --- | --- | --- | --- | --- |
| before (`docs/bayesian-workflow-before.json`) | unconstrained gauges | 2 x 200 | 1.087 / 1.55 | 43 (old ESS estimator) | 1 |
| after (`docs/bayesian-workflow.json`) | gauge-fixed | 4 x 800 | 1.010 / 1.55 | 532 | 15 / 65 / 136 / 85 |

Per block of the final run (`target_accept = 0.95`, 1,200 warm-up):

| Block | R-hat median / max | Coordinates above 1.01 | ESS median / min | Coordinates below 400 |
| --- | --- | --- | --- | --- |
| H0 | 1.007 / 1.106 | 34 / 96 | 717 / 29 | 26 / 96 |
| U | 1.002 / 1.106 | 33 / 384 | 2,007 / 51 | 26 / 384 |
| gamma | 1.057 / 1.231 | 24 / 24 | 68 / 18 | 24 / 24 |
| phi | 1.000 / 1.000 | 0 / 1 | 2,952 / 2,952 | 0 / 1 |

The R-hat < 1.01 / ESS > 400 target is met for `phi` and for the median H0 and
U coordinate, but **not for every coordinate**, and `gamma` fails it
throughout. Divergences remain (15, 65, 136 and 85 in the four chains), so
the posterior summaries of the blocks that fail are not presented as
results.

### ESS estimator

The first ESS implementation truncated the autocorrelation sum at the first
negative lag pair and fell back to lag 1 when none was found; for a slowly
mixing chain that overestimates the ESS by an order of magnitude. It is
replaced by Geyer's initial-positive-sequence estimator, validated on an exact
AR(1) autocorrelation:

| Case | Analytic tau | Old estimator | New estimator |
| --- | --- | --- | --- |
| AR(1), rho = 0.9 | 19.0 | 2.80 | 19.0 |
| AR(1), rho = 0.99 | 199.0 | 2.98 | 199.0 |

On finite noisy chains both estimators often truncate at the same pair, so
the recorded ESS values move less than the exact-sequence case suggests; the
`before` JSON is annotated as using the old estimator and is not directly
comparable.

## Held-out predictive check (`docs/loo.json`)

| Data | Method | ELPD | Pareto-k |
| --- | --- | --- | --- |
| synthetic (12 cells, 8 genes) | exact LOO (12 refits) | -95.12 | - |
| synthetic | PSIS-LOO | -95.24 | max 0.56, none above 0.7 |
| Kang panel (128 cells, 32 genes) | PSIS-LOO | -8012.8 (SE 312) | 29 of 128 above 0.7, max 1.12 |

On the synthetic data PSIS-LOO agrees with the exact value to 0.12 (well
inside the 5.7 SE), which validates the proxy. On the Kang panel the Pareto-k
diagnostics flag 29 cells where the proxy is unreliable, and the single chain
had 42 divergences: the panel PSIS value is reported as a diagnostic, not as a
trustworthy model comparison.

## SBC

*Superseded by the powered calibration round below.* The earlier recorded run
uses the corrected prior draw (U from its Dirichlet). With 3
simulations the ranks of the planted `phi` among 100 posterior draws are
[90, 97, 100]: all near the upper edge, which is exactly the kind of signal
that needs hundreds of simulations before it means anything. No calibration
claim is made from it.

## Posterior predictive checks

The rejected checks of the recorded run (p < 0.05) are: cell type 2 zero
fraction (0.04), cell type 3 variance (0.01), cell type 4 mean (0.02),
variance (0.02) and zero fraction (0.00), cell type 6 zero fraction (0.00),
donor 1 zero fraction (0.02), donor 3 zero fraction (0.03) and donor 7 zero
fraction (0.00); the median p is 0.24 per cell type and 0.68 per donor. The
mean/variance rejections are what the scalar negative-binomial concentration
cannot represent (gene-specific overdispersion); the zero-fraction
rejections say the count model puts the wrong mass at zero. `docs/decisions.md` section 11 records what a
per-programme or per-gene dispersion would cost.

## Reading the numbers

- **H0 recovery is strong** on planted data and the loading matrix is exactly
  column-normalised by construction.
- **Programme labels are exchangeable.** Every R-hat is computed after sorting
  programmes by a label-invariant summary; the raw R-hat is meaningless
  because of label switching alone.
- **`gamma` is weakly identified** in the baseline model: U is free per cell,
  so the cell-type effect only enters through the Dirichlet mean. It is
  recovered when the usage prior is tight (`alpha0 = 20`, Rust test) and
  shrinks towards zero otherwise.
- **Divergences remain** in the real-data chains; their count is reported per
  chain, and posterior summaries that fail the diagnostics are not presented
  as results.

## Novel-stage usage regression (remediation)

Component: the regression inside the Dirichlet mean of the novel stage,
`eta = nu0 + gamma1[t] + U Beta`, with `nu0` split into a sum-zero contrast
and a shift coordinate, `gamma1 | tau_g ~ Normal(0, tau_g^2)` and
`beta | tau_b ~ Normal(0, tau_b^2)`, `tau^2 ~ InverseGamma(3, 0.5)`. Evidence
is the Rust suite (`cargo test --workspace --exclude lppr-py`), the Python
suite (`uv run pytest`) and the re-run E3 experiments.

| step | verdict | numbers |
| --- | --- | --- |
| 1 prior predictive | PASS | `regression_prior_draws_keep_usage_plausible`: 2,000 draws from the model's own priors give a 90% quantile of the maximum programme share of 0.939 < 0.95. With `L = 2` the maximum share concentrates quickly, so the bulk of the distribution is checked. |
| 2 fake data | PASS | `test_fit_improves_the_logp_and_recovers_the_loading_subspace` and `test_fit_recovers_the_dispersion_with_a_tight_prior`; E3 re-run: H1 subspace angles move by < 0.02 deg, H1 profiled-LOO difference mean 563.28 nats (was 563.32), H2 recovery angles move by < 0.01 deg. |
| 3 SBC | NOT RUN | the stage has no posterior sampler (MAP/EM only, `docs/workflow.md`), so SBC cannot be run. |
| 4 PPC | NOT RUN | no posterior draws, and the real data stays out of git; a plug-in PPC would only restate step 2. |
| 5 diagnostics | PARTIAL | `gradient_matches_finite_differences` checks every block, including `log_tau_gamma1` and `log_tau_beta`; `the_gauge_direction_has_a_finite_normaliser` shows the gauge integral converges (60 vs 120 before the priors, finite and equal after); `logp_is_the_sum_of_its_parts`. No MCMC diagnostics because there is no sampler. |
| 6 exact LOO | PARTIAL | `test_joint_model_beats_the_sequential_baseline_on_joint_data` is brute-force refit LOO with profiled held-out usage, not Bayesian LOO; on its fixture the joint model wins 10 of 12 folds. E3 H1: joint wins 323 of 330 folds. |
| 7 prior sensitivity | PARTIAL | on the LOO fixture the joint-sequential difference is 31.9 (default), 40.0 (`tau_rate = 5`) and 33.9 (`tau_rate = 0.05`), and widening `nu0`'s prior changes it by < 1e-9 - the sign of the verdict is stable, but the regression is prior-broken along the gauge by design. |

Outcome: **accepted with concerns** - steps 1 and 2 pass, steps 5-7 are
partial, steps 3-4 are NOT RUN with their reasons. The concern is the one the
review raised: the stage is MAP/EM, so the priors make the density proper
but do not turn novel-stage intervals into posterior credible sets.
## Calibration round (2026-12-13)

The ML/Bayes review (`reviews/2026-12-13/r3-ml-bayes.md`) found the inference
uncalibrated: SBC had three simulations and no power, no interval coverage was
reported, the PPCs rejected the count model and gamma/H0 did not reach
R-hat < 1.01. This round runs the four checks on the level-1 baseline model
and records them in `docs/calibration.json`:

```text
uv run python scripts/run_calibration.py --only all \
    --sbc-sims 400 --coverage-sims 100 --chains 4 --draws 600 --warmup 1000
```

The SBC and coverage fits use the Rust NUTS sampler across 20 worker
processes. This worktree has no `gpu` extra and its `jaxlib` is CPU-only, so
CUDA JAX was not used; for a model of this size the GPU would not help, and
the 400 SBC fits complete in about 1.5 minutes on the CPU pool.

### Powered SBC

400 simulations, truth from the model's own prior (`sample_prior`), NUTS
posterior with 4 chains x 300 draws (1,200 draws per simulation) after 500
warm-up: 12 cells, 8 genes, 2 programmes, 2 cell types, `target_accept = 0.9`,
`maxdepth = 8`. Programme labels are matched to the truth before ranking
(oriented SBC), and ranks are recorded for the 24 unconstrained coordinates
and the 16 entries of H0. Each rank histogram has 10 bins (40 expected counts
per bin) and is tested with a chi-square. The edge fraction is the share of
ranks in the first and last bin (0.2 is uniform).

| Block | Parameters | Rejected p<0.01 | Expected | Median p | Edge fraction | Shape |
| --- | --- | --- | --- | --- | --- | --- |
| H0 | 16 | 11 | 0.16 | 0.0066 | 0.126 | dome - too wide |
| u_free | 12 | 9 | 0.12 | 0.0043 | 0.125 | dome - too wide |
| gamma | 1 | 1 | 0.01 | 0.0019 | 0.122 | dome - too wide |
| phi0 | 1 | 1 | 0.01 | 5.2e-5 | 0.107 | dome - too wide |
| mu0 | 1 | 0 | 0.01 | 0.106 | 0.153 | flat |
| eps0 | 8 | 8 | 0.08 | 7.5e-8 | 0.330 | U - too narrow |
| log_phi | 1 | 0 | 0.01 | 0.830 | 0.205 | flat |

The miscalibration is structured, not noise. `mu0` and `log_phi` are
consistent with uniform ranks; `H0`, `u_free`, `gamma` and `phi0` have
dome-shaped histograms (credible intervals too wide); every `eps0`
coordinate has a U-shaped histogram (intervals too narrow). Ties are broken
uniformly at random with a seeded generator, as SBC requires: a mid-rank is
not uniform for a discrete posterior. The record shows that no coordinate had
a single tied draw (0 ties across 400 simulations x 1,200 draws in every
block), so the `eps0` U-shape is not a tie-handling artefact. This is the
signature of the U-H0 ridge: U and H0 enter the likelihood only through the
product U H0, so a cell whose usage concentrates on one programme leaves that
programme's loadings poorly informed and posterior mass is traded between the
blocks instead of being pinned. The marginals on the usage side (U, gamma) and
on H0 are inflated, while the H0-logit coordinates `eps0` are squeezed. The
`eps0` U-shape is also consistent with a multimodality failure: its
spike-and-slab prior has a point mass at zero, so the posterior has spike and
slab modes which NUTS cannot cross reliably; when the truth is in the mode the
chains did not visit, its rank is extreme.

The Dirichlet concentration is a joint change, not an isolated fix. The
sensitivity runs 400 simulations per cell (same design and seeds as SBC,
40 ranked parameters):

| alpha0 | Truth prior | Rejected (400 sims) | Rejected (first 200) | H0 / u_free / eps0 rejected |
| --- | --- | --- | --- | --- |
| 1 | alpha0 = 1 | 30 | 24 | 11 / 9 / 8 |
| 4 | alpha0 = 4 | 23 | 13 | 10 / 3 / 8 |
| 10 | alpha0 = 10 | 10 | 6 | 0 / 1 / 8 |
| 4 | fixed at 1 | 38 | 35 | 16 / 12 / 8 |
| 10 | fixed at 1 | 38 | 37 | 16 / 12 / 8 |

The matched rows tighten the truth prior along with the inference prior, so
their improvement is not evidence that `alpha0` fixes the ridge. When the
truth stays at the model of record (`alpha0 = 1`) and only the inference
prior is tightened, rejections rise from 30 to 38: the earlier claim that
`alpha0` "controls the usage ridge" is withdrawn. The `alpha0 = 1` matched
cell also reconciles the previous sensitivity's 24 with the main run's 30 -
they are the same run counted over 200 and 400 simulations, and the
first-half count of the 400-simulation row is exactly 24. The `eps0`
rejections stay at 8 of 8 in every cell.

### Interval coverage

Held-out design: 15 cells, 10 genes, 3 programmes, 3 cell types, 2 batch
covariates, 3 chains x 300 draws after 500 warm-up, 100 simulations from the
prior (a different design and seed stream from SBC). Mean empirical coverage
of central equal-tailed intervals:

| Block | n | 50% | 80% | 95% |
| --- | --- | --- | --- | --- |
| H0 | 30 | 0.571 | 0.820 | 0.956 |
| u_free | 30 | 0.603 | 0.918 | 1.000 |
| gamma | 4 | 0.568 | 0.870 | 0.980 |
| phi0 | 2 | 0.610 | 0.850 | 0.970 |
| mu0 | 2 | 0.550 | 0.840 | 0.950 |
| eps0 | 20 | 0.376 | 0.623 | 0.760 |
| zeta | 6 | 0.530 | 0.833 | 0.965 |
| log_phi | 1 | 0.440 | 0.840 | 0.930 |
| mean | | 0.536 | 0.814 | 0.930 |

The average 95% coverage (0.930) hides both directions: `eps0` covers only
0.760 and `u_free` covers 1.000. This agrees with the SBC ranks and shows the
nominal average is not evidence of calibration.

### Per-parameter diagnostics

Four independent chains on the prepared Kang control panel (128 cells,
32 genes, 3 programmes, 8 cell types, 8 donors), 600 draws each after 1,000
warm-up, `target_accept = 0.95`, `maxdepth = 8`. The panel is
`data/processed/kang_controls.npz` (SHA-256 `a03b7892...74147`); data stays
out of git. Rank-normalised split R-hat
is the maximum of the bulk and folded versions; bulk ESS is on the
rank-normalised draws and tail ESS is the minimum of the lower and upper 5%
indicator ESS. Every block is canonicalised inside each draw by a
label-invariant ordering (H0 rows by mean, usage rows sorted, effect rows by
norm), so label switching alone cannot inflate R-hat. Counts are restricted to
the algebraically free entries of each block (H0 columns and U rows are on
simplexes, gamma is double-centred, mu0/phi0 sum to zero, eps0 columns sum to
zero), so the expanded parameterisation cannot inflate them either; the full
per-parameter values (863 entries, 659 free) are in `docs/calibration.json`.

| Block | Free / expanded | R-hat median / max | > 1.01 | Bulk ESS median / min | < 400 | Tail ESS median / min | < 400 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H0 | 64 / 96 | 1.007 / 1.292 | 23 | 809 / 123 | 8 | 1,063 / 203 | 5 |
| U | 256 / 384 | 1.023 / 1.249 | 187 | 377 / 136 | 140 | 748 / 218 | 39 |
| u_free | 256 / 256 | 1.126 / 1.707 | 256 | 107 / 48 | 256 | 326 / 191 | 197 |
| gamma | 14 / 24 | 1.166 / 1.542 | 14 | 123 / 76 | 14 | 524 / 317 | 2 |
| mu0 | 2 / 3 | 1.484 / 1.634 | 2 | 78 / 59 | 2 | 497 / 383 | 1 |
| phi0 | 2 / 3 | 1.041 / 1.041 | 2 | 222 / 218 | 2 | 645 / 569 | 0 |
| eps0 | 64 / 96 | 1.009 / 1.180 | 28 | 925 / 320 | 1 | 1,111 / 227 | 3 |
| log_phi | 1 / 1 | 1.006 / 1.006 | 0 | 1,916 / 1,916 | 0 | 1,452 / 1,452 | 0 |

There are 469 divergent transitions in 2,400 draws (78 / 100 / 62 / 229 in the
four chains), with step sizes 0.017-0.021. The R-hat < 1.01 and ESS > 400
target is met by `log_phi`, is borderline for H0 and eps0 (median near 1, but
23 of 64 and 28 of 64 free coordinates above 1.01), and fails throughout for
`U`, `u_free`, `gamma`, `mu0` and `phi0` - the ridge blocks. Convergence and
calibration are different failures and both are present: `mu0` has calibrated
SBC ranks but R-hat 1.48, while `H0` mixes acceptably but has miscalibrated
SBC ranks.

### PPC per data block

Posterior predictive replicates from the same 2,400 draws. Statistics: the
per-cell count composition is closed and ILR-transformed, and the mean and
variance across cells of each ILR coordinate are compared with the observed
values; the zero fraction is per gene; activity is the mean number of detected
genes per cell. Two-sided Bayesian p-values.

| Block | Statistics | Rejected at 0.05 | Median p | Min p |
| --- | --- | --- | --- | --- |
| Composition ILR mean | 31 | 3 | 0.565 | 0.0042 |
| Composition ILR dispersion | 31 | 8 | 0.182 | 0.0050 |
| Zero fraction | 32 | 6 | 0.332 | 0.0 |
| Activity | 1 | 1 | 0.0 | 0.0 |

All four blocks fail. The zero-fraction and activity rejections say the count
model puts the wrong mass at zero; the dispersion rejections are gene-specific
overdispersion that the scalar negative-binomial concentration cannot
represent; the mean rejections are fewer but present. These are model
misspecifications, not sampler failures, and they survive the ridge.

### Fixes and documented failures

No model fix is applied in this round, because the calibration does not reveal
a small one:

- `alpha0` is not a fix for the current model: matched sensitivity cells
  improve only because the truth prior is tightened with the inference prior,
  and against the model-of-record truths a tighter inference prior makes
  calibration worse (38 of 40 rejected at alpha0 = 4 or 10, against 30 at
  alpha0 = 1). Changing it is a modelling decision, not a remediation.
- The `eps0` spike-and-slab needs a continuous or better-explored slab (or a
  non-centred parameterisation) before its ranks can be trusted; randomised
  tie-breaking leaves it unchanged (no ties) and no one-line change does that.
- The count-model PPC rejections call for per-gene dispersion or a
  zero-inflated likelihood, which `docs/decisions.md` section 11 already
  costed.
- The divergences are only partly a tuning problem: rerunning the same four
  chains at `target_accept = 0.99` halves them (469 -> 257) but leaves the
  ridge blocks failing R-hat/ESS, so the rest are geometric.

The recorded verdict is therefore: the calibration round is complete and the
baseline model does not pass it. The affected blocks are not presented as
calibrated results.


## Posterior-level prior sensitivity (2026-12-14)

Every hyperprior of the two NUTS targets is a runtime value (the PyO3 surface
documents each with its meaning and default; `docs/decisions.md` records the
design), so step 7 now runs at the posterior level instead of on a MAP or
slab-scale proxy: one hyperprior at a time is moved over a documented grid
and the same simulated data are refitted under every value. The record is
`docs/prior-sensitivity.json`, written by

```bash
uv run python scripts/run_prior_sensitivity.py --sims 100 --chains 2 \
    --draws 300 --warmup 500 --jobs 16
```

- baseline model: 12 cells, 8 genes, 2 programmes, 2 cell types,
  2 annotation terms; 100 simulations, 2 chains x 300 draws after 500
  warm-up, `maxdepth = 8`, `target_accept = 0.9`;
- structural model: 40 cells, 3 programmes, 3 cell types, 2 donors,
  2 perturbations, 1 batch covariate; same budget.

`fixed` draws every truth from the model of record, so every cell of a
hyperprior sees the same simulated data and only the inference prior moves; it
is a robustness comparison, not a proper SBC. `matched` moves the truth prior
with the inference prior, so each cell is a proper SBC at that value.
*Rejected* is the number of coordinates whose 10-bin rank histogram fails the
chi-square at `p < 0.01`; *median p* is the median over the same coordinates,
reported next to the count because 100 simulations have less power than the
400-simulation main run (the `eps0` U-shape has `p ~ 1e-8` at 400 and
`p ~ 0.08` at 100, so a zero count does not mean calibrated); *coverage* is
the mean central 95% interval; the last column is the median of the
hyperprior's key posterior summary.

| Hyperprior | Value | Model | Mode | Rejected / params | Median p | 95% coverage | Posterior median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| alpha0 | 1 | baseline | fixed | 0 / 44 | 0.283 | 0.921 | u_max_median = 0.881 |
| alpha0 | 4 | baseline | fixed | 19 / 44 | 0.0188 | 0.879 | u_max_median = 0.803 |
| alpha0 | 10 | baseline | fixed | 16 / 44 | 0.0401 | 0.842 | u_max_median = 0.776 |
| alpha0 | 1 | baseline | matched | 0 / 44 | 0.283 | 0.921 | u_max_median = 0.881 |
| alpha0 | 4 | baseline | matched | 4 / 44 | 0.327 | 0.915 | u_max_median = 0.808 |
| alpha0 | 10 | baseline | matched | 2 / 44 | 0.494 | 0.920 | u_max_median = 0.779 |
| tau_a | 0.5 | baseline | fixed | 9 / 44 | 0.25 | 0.873 | psi0_abs_median = 0.389 |
| tau_a | 1 | baseline | fixed | 0 / 44 | 0.283 | 0.921 | psi0_abs_median = 0.763 |
| tau_a | 2 | baseline | fixed | 8 / 44 | 0.32 | 0.933 | psi0_abs_median = 1.49 |
| tau_a | 0.5 | baseline | matched | 2 / 44 | 0.496 | 0.915 | psi0_abs_median = 0.384 |
| tau_a | 1 | baseline | matched | 0 / 44 | 0.283 | 0.921 | psi0_abs_median = 0.763 |
| tau_a | 2 | baseline | matched | 3 / 44 | 0.42 | 0.922 | psi0_abs_median = 1.53 |
| eps0_slab | 0.25 | baseline | fixed | 1 / 44 | 0.237 | 0.920 | eps0_abs_median = 0.0285 |
| eps0_slab | 0.5 | baseline | fixed | 0 / 44 | 0.283 | 0.921 | eps0_abs_median = 0.0281 |
| eps0_slab | 1 | baseline | fixed | 3 / 44 | 0.29 | 0.916 | eps0_abs_median = 0.0279 |
| eps0_slab | 0.25 | baseline | matched | 4 / 44 | 0.312 | 0.930 | eps0_abs_median = 0.0284 |
| eps0_slab | 0.5 | baseline | matched | 0 / 44 | 0.283 | 0.921 | eps0_abs_median = 0.0281 |
| eps0_slab | 1 | baseline | matched | 3 / 44 | 0.225 | 0.909 | eps0_abs_median = 0.0278 |
| tau_delta | 0.25 | structural | fixed | 3 / 24 | 0.283 | 0.920 | tau_d_median = 0.334 |
| tau_delta | 0.5 | structural | fixed | 0 / 24 | 0.321 | 0.953 | tau_d_median = 0.41 |
| tau_delta | 1 | structural | fixed | 0 / 24 | 0.319 | 0.957 | tau_d_median = 0.449 |
| tau_delta | 0.25 | structural | matched | 0 / 24 | 0.237 | 0.949 | tau_d_median = 0.173 |
| tau_delta | 0.5 | structural | matched | 0 / 24 | 0.321 | 0.953 | tau_d_median = 0.41 |
| tau_delta | 1 | structural | matched | 1 / 24 | 0.443 | 0.942 | tau_d_median = 0.723 |

Reading (block median p-values are in the JSON):

- **`alpha0` materially changes the calibration verdict, for the worse.**
  Against model-of-record truths, rejections go 0 -> 19 -> 16 and 95%
  coverage 0.921 -> 0.879 -> 0.842 as it is tightened to 4 and 10; the
  `u_free` block's median p falls 0.31 -> 4e-5 -> 3e-16 and the posterior
  maximum usage 0.881 -> 0.776. The matched cells stay near nominal (4 and
  2 rejections), so the improvement there comes from tightening the truth
  prior with the inference prior, exactly as the 400-simulation record
  concluded (30 -> 38 -> 38). `alpha0` is not a fix.
- **`tau_a` moves only `psi0`.** With the truth slab at 1.0, the `psi0`
  block's median p is 1.2e-9 at 0.5 and 3.3e-8 at 2, while the matched cells
  keep it uniform (0.63 / 0.47 / 0.57); the other blocks do not move (H0
  0.33-0.52, eps0 0.02-0.09 over the whole grid). The posterior `|psi0|`
  median moves 0.389 -> 0.763 -> 1.49, which shows the slab reaches the
  target - it is simply not a lever on the observed miscalibration.
- **The `eps0` slab is not the cause of the `eps0` miscalibration.** Its
  block median p stays low in the same direction at every value
  (0.038 / 0.022 / 0.079), and the posterior `|eps0|` median is flat
  (0.0285 / 0.0281 / 0.0279): the slab scale barely moves the posterior, so
  the U-shaped ranks come from the geometry or the spike, which is what the
  `eps0` reparameterisation addresses.
- **`tau_delta` trades a funnel for prior bias.** The structural model is
  near-nominal at the default (0 rejections, 0.953 coverage). At 0.25,
  `log_tau_d` is grossly miscalibrated (block median p 1.2e-10) and the
  divergence count is 300 instead of 52 (0.5) and 6 (1.0): the tight prior
  creates the funnel. The wider prior improves coverage only by widening
  intervals, and pulls the `tau_d` posterior median from 0.334 to 0.449 when
  the truth's is near 0.34.
- Two of the 600 structural simulations (both in the `tau_delta = 1`
  matched cell) were discarded: an extreme prior draw underflowed a
  Dirichlet component to zero, which the data validation rejects. They are
  listed in the JSON's `failures`, not hidden.

Verdict: **step 7 is done at the posterior level and no hyperprior in the
grid turns the baseline model into a calibrated one.** `alpha0` is the only
hyperprior that materially changes the calibration verdict and it changes it
for the worse; `tau_a` and the `eps0` slab reach the target but leave the
miscalibration in place, and `tau_delta` shows the structural model is
already near-nominal at its default. The miscalibration is therefore not a
prior-scale artefact, which is consistent with the calibration round's
conclusion that the model, not the harness, is the problem.
### `eps0` prior variants (2026-12-14)

Issue 16 asks whether the `eps0` U-shape is a prior problem. The three
families of `BaselineOptions::eps0_prior` are calibrated on the same SBC and
coverage design, seeds and sampler settings as the round above:

```text
uv run python scripts/run_calibration.py --only sbc,coverage \
    --sbc-sims 400 --coverage-sims 100 --sensitivity-sims 0 \
    --eps0-prior <variant> --out docs/calibration-eps0-<variant>.json
```

| Variant | Rejected (of 40) | eps0 rejected | eps0 median p | eps0 95% coverage | Divergences |
| --- | --- | --- | --- | --- | --- |
| spike-and-slab (default) | 30 | 8 / 8 | 7.5e-08 | 0.760 | 229 |
| marginalised indicator | 14 | 7 / 8 | 8.4e-08 | 0.767 | 229 |
| regularised horseshoe (non-centred) | 16 | 0 / 8 | 0.393 | 0.966 | 208 |

Each `docs/calibration-eps0-<variant>.json` keeps the ten-bin rank histogram
of every coordinate, which is the committed histogram record. The `eps0` edge
fraction (share of ranks in the first and last bin, 0.2 is uniform) is 0.329
for the spike-and-slab, 0.321 for the marginalised indicator and 0.167 for the
horseshoe.

The marginalised indicator is the best on the total count (14 against 30) but
leaves `eps0` essentially unchanged (7/8, coverage 0.767): learning the slab
scale helps `H0`, `u_free` and `phi0`, not the loading residuals. The
horseshoe is the only variant that fixes `eps0`: no free coordinate is
rejected, its 95% coverage is 0.966 and its divergences stay at the baseline
level. Its overall 95% coverage is 0.977, i.e. it over-covers (driven by
`u_free` at 0.999), so the `eps0` prior does not remove the `U`-`H0` ridge -
it removes the `eps0` part of the miscalibration while leaving the ridge
blocks where they were.

Verdict: the regularised horseshoe is the chosen `eps0` prior. It is
recommended for promotion at the final gate (issue 20), which must also add it
to the NumPyro reference and re-run the seven-step record; the default stays
the spike-and-slab until then.
