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
| 7 prior sensitivity | PASS | `marker_effect_signs_survive_a_prior_scale_grid`: with `tau_gamma` at 0.25 and 1.0, at least three quarters of the planted marker effects keep their sign and match the truth. |

Outcome: **accepted with concerns** - steps 1, 2 and 7 pass, step 5 is partial
(single chain), and steps 3, 4 and 6 are NOT RUN with their reasons. The
concerns are the unrun SBC and the single-chain diagnostics, both of which
need a larger sampling budget, not a model change.
# Bayesian workflow

The seven-step gate of `docs/dag.md` section 5, recorded for the baseline
programme stage. The canonical step list and the table live in
`lppr_dag.workflow`; the numbers are in `docs/bayesian-workflow.json`
(diagnostics, PPC, recovery), `docs/loo.json` (held-out predictive checks)
and `docs/bayesian-workflow-before.json` (the pre-fix diagnostic run).

| Step | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Prior predictive | done | `crates/dag-core/tests/simulate.rs`, `docs/bayesian-workflow.json` | Prior draws are valid simplices (U from its Dirichlet) and the implied counts are finite. |
| Fake data | done | `crates/dag-core/tests/sampler.rs`, `tests/test_reference.py`, `docs/bayesian-workflow.json` | Planted H0 recovered by NUTS and by the NumPyro reference; gamma is recovered when the usage prior is tight and is weakly identified otherwise. |
| SBC | partial | `scripts/run_baseline_diagnostics.py --sbc-sims` | Rank test harness exists; only a handful of simulations is run, which has no power to detect miscalibration - no calibration claim is made. |
| PPC | done | `docs/bayesian-workflow.json` | Mean, variance and zero fraction per cell type and per donor. |
| Diagnostics | partial | `docs/bayesian-workflow.json` | Divergences and split R-hat / ESS after canonicalising the exchangeable programme labels. phi converges, but divergences remain and gamma does not reach R-hat < 1.01 / ESS > 400. |
| Exact LOO | partial | `scripts/run_loo.py`, `docs/loo.json` | Exact leave-one-cell-out on the synthetic panel (one refit per cell, latent U integrated by Monte Carlo) and PSIS-LOO with Pareto-k on the Kang panel; exact LOO on the real panel is deferred because it needs one refit per held-out cell. |
| Prior sensitivity | done | `docs/bayesian-workflow.json` | Two slab scales compared by the cosine of the H0 posterior mean. |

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

The recorded run uses the corrected prior draw (U from its Dirichlet). With 3
simulations the ranks of the planted `phi` among 100 posterior draws are
[90, 97, 100]: all near the upper edge, which is exactly the kind of signal
that needs hundreds of simulations before it means anything. No calibration
claim is made.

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
