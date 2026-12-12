# E1 - Geometry, priors and convergence of the baseline model

Worktree `feat/exp-geometry` (branch `feat/exp-geometry`, from `main` c511484).
Design authority `docs/dag.md`; model `crates/dag-core`; binding
`crates/lppr-py`; reference `src/lppr_dag/reference.py`.

## Question

The recorded baseline state (`docs/bayesian-workflow.md`) is: `gamma` weakly
identified (ESS 18-91), 15-136 NUTS divergences per 800 draws, one scalar
dispersion leaving PPC checks rejected, R-hat up to 1.55. Which of the
proposed geometry / prior changes materially improve NUTS - fewer
divergences, better R-hat and ESS for `gamma` and `H0` - without breaking
posterior predictive calibration?

## Data and sampler

- **Data**: Kang 2018 untreated PBMC controls, prepared by
  `scripts/prepare_controls.py` (`data/processed/kang_controls.npz`, SHA-256
  `a03b7892...4147`, git-ignored; the file was copied read-only from the
  prepared artifact of the baseline-programmes worktree). Dense panel: the 32
  most variable genes, up to 2 cells per (donor, cell type) group, 128 cells,
  8 donors, 8 cell types, `k = 3`, no batch contrasts (one 10x library).
- **Sampler**: Rust NUTS (`nuts-rs`) in `crates/dag-core` through the PyO3
  binding. 4 chains x 400 kept draws, 800 warm-up draws, `maxdepth = 8`,
  `target_accept = 0.95`, seeds 0-3. The H1 pair is replicated with seeds
  10-13 (`baseline-rep`, `h1-softplus-rep`). Warm-up is 800 rather than the
  1,200 of the recorded run, and there are 400 rather than 800 kept draws, so
  the numbers below are compared within this experiment, not against the
  recorded JSON.
- **Recovery**: one planted data set (`fake_seed = 123`) generated from the
  baseline model exactly as in `scripts/run_baseline_diagnostics.py` (U drawn
  from its Dirichlet given the planted effects, `phi = 8`, block shifts of +2
  on the loading residuals), then 2 chains x 400 draws per configuration.

## Metrics

- **Divergences** per chain: NUTS divergent transitions in the kept draws.
- **Split R-hat** and **ESS** (Geyer initial-positive-sequence) per parameter
  block. Programme labels are exchangeable, so H0 rows, U rows and `gamma`
  rows are sorted within each draw before the summary (the canonicalisation of
  `scripts/run_baseline_diagnostics.py`).
- **PPC**: two-sided posterior predictive p-values for the mean, variance and
  zero fraction, per cell type and per donor (48 checks). A check is rejected
  at p < 0.05.
- **Recovery**: best-permutation cosine of the posterior-mean H0 rows and of
  the double-centred `gamma` contrast against the planted truth.

## Summary of verdicts

| Hypothesis | Change | Verdict |
| --- | --- | --- |
| H1 | softplus-normalised mean vs softmax | **Supported on mixing** - divergences down 67-77%, H0 and gamma ESS up, PPC unchanged; gamma still not converged |
| H2 | per-programme `phi_k` vs scalar `phi` | **Not supported** - the dispersion contrasts themselves do not converge (R-hat 1.69, ESS 8), and the dominant PPC failures remain |
| H3a | `alpha0 = 20` | **Rejected** - gamma ESS only 33, U mixing and planted recovery degrade |
| H3b | `gamma_sd = 0.25` | **Supported for convergence only** - R-hat/ESS improve by shrinkage, recovery does not improve |
| H4 | U fixed at the NNLS projection | **Rejected as inference** - zero divergences and fully converged gamma, but 25/48 PPC checks rejected and `phi` collapses |
| H4b | U fixed at the posterior mean | **Rejected** - same convergence, 42/48 PPC rejected: worse than the projection |

## Convergence on the Kang panel

Settings: 4 chains x 400 draws, 800 warm-up, `target_accept = 0.95`.

| config | divergences (4 chains) | H0 R-hat med/max | H0 ESS med/min | gamma R-hat med/max | gamma ESS med/min | phi/prog R-hat max | phi/prog ESS min | PPC rejected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 43, 28, 64, 39 | 1.017/1.706 | 321/7 | 1.157/1.843 | 21/9 | 1.002 | 762 | 9/48 |
| baseline-rep | 42, 54, 59, 94 | 1.006/1.277 | 469/24 | 1.393/1.691 | 18/11 | 1.001 | 998 | 9/48 |
| h1-softplus | 11, 1, 6, 22 | 1.009/1.282 | 471/22 | 1.211/1.691 | 30/10 | 1.004 | 1600 | 9/48 |
| h1-softplus-rep | 9, 31, 8, 35 | 1.003/1.090 | 708/50 | 1.047/1.436 | 68/11 | 1.000 | 1600 | 9/48 |
| h2-phi-per-programme | 60, 1, 12, 56 | 1.009/1.371 | 357/19 | 1.096/1.565 | 50/10 | 1.689 | 8 | 6/48 |
| h3-alpha20 | 5, 63, 5, 29 | 1.021/1.214 | 198/11 | 1.144/1.643 | 33/5 | 1.002 | 686 | 6/48 |
| h3-gamma-sd025 | 0, 0, 22, 61 | 1.005/1.356 | 587/13 | 1.043/1.307 | 82/16 | 1.001 | 1502 | 9/48 |
| h4-fixed-u | 0, 0, 0, 0 | 1.030/1.117 | 89/44 | 1.000/1.005 | 1586/1219 | 1.000 | 1600 | 25/48 |
| h4b-fixed-u-posterior | 0, 0, 0, 0 | 1.372/1.833 | 17/10 | 0.999/1.001 | 1448/1188 | 0.999 | 1600 | 42/48 |

The baseline row is the reference of this experiment. It reproduces the
recorded qualitative state: the same 9 rejected PPC checks as
`docs/bayesian-workflow.json`, comparable divergence rate per draw, and gamma
ESS of the same order after accounting for the shorter chains.

## Recovery of the planted truth

| config | H0 cosine | gamma contrast cosine | divergences (2 chains) |
| --- | --- | --- | --- |
| baseline | 0.864 | 0.664 | 0, 0 |
| h1-softplus | 0.890 | 0.694 | 0, 0 |
| h2-phi-per-programme | 0.890 | 0.719 | 0, 0 |
| h3-alpha20 | 0.860 | 0.352 | 0, 0 |
| h3-gamma-sd025 | 0.863 | 0.629 | 0, 0 |
| h4-fixed-u | 0.977 | 0.828 | 0, 0 |
| h4b-fixed-u-posterior | 0.886 | 0.625 | 0, 0 |

## H1 - softplus link vs softmax

**Statement.** The softplus-normalised Dirichlet mean
(`m0 = softplus(v) / sum softplus(v)`) improves gamma ESS and reduces
divergences relative to the softmax link.

**Why this and not the literal linear normalisation.** `m0 = v_+ / sum v_+`
is not differentiable at zero, and whenever a component reaches zero the
Dirichlet concentration is zero and the usage density is exactly `-inf`: the
posterior is singular and NUTS cannot validate an initial position. Softplus
keeps the "normalise a positive transform" character while staying smooth and
strictly positive. The geometric difference that remains is the tail:
softmax saturates, softplus stays linear.

**Configuration.** `link = "softplus"`, every prior at its default, versus the
baseline (`link = "softmax"`).

**Diagnostics.** Divergences 174 -> 40 in the first seed set and 249 -> 83 in
the replication; H0 ESS median 321 -> 471 and 469 -> 708; gamma ESS median
21 -> 30 and 18 -> 68; gamma R-hat max 1.843 -> 1.691 and 1.691 -> 1.436;
`phi` ESS 762 -> 1600 (the cap at 4 x 400). H0 ESS minimum is still low
(22-50) and gamma still has every one of its 24 coordinates above R-hat 1.01
and below ESS 400.

**PPC.** Identical rejection set in both seed sets (9/48: type2 zero
fraction, type3 variance, type4 mean/variance/zero fraction, type6 zero
fraction, donor1/3/7 zero fraction). The softplus link neither fixes nor
worsens the calibration.

**Recovery.** H0 cosine 0.864 -> 0.890, gamma contrast 0.664 -> 0.694.

**Verdict: supported on mixing and divergences at no PPC cost.** It is the
only change in this experiment that improves convergence without damaging
calibration, and the direction replicates. It is not a cure: gamma is still
not converged.

## H2 - per-programme dispersion vs one scalar

**Statement.** One concentration per programme, mixed by usage
(`phi_eff[c] = sum_k U[c,k] phi_k`), fixes the rejected PPC variance checks
and keeps convergence, relative to one scalar `phi`.

**Configuration.** `dispersion = "per-programme"`, `phi_k = exp(log_phi + z_k)`,
`sum z_k = 0`, `z_free ~ Normal(0, 0.5^2)` (2 extra coordinates).
`phi_programme` posterior means are 1.39 / 2.12 / 2.44 against the scalar
posterior mean 1.93: the model does use the heterogeneity.

**Diagnostics.** Divergences 129 vs 174. Gamma ESS median 50 vs 21, R-hat max
1.565 vs 1.843. But the dispersion contrasts themselves are far from
converged: `phi_programme` R-hat max 1.689, ESS 8-83, all 3 coordinates
failing. H0 ESS median 357.

**PPC.** 6/48 rejected vs 9/48: variance rejections 2 -> 1 and zero-fraction
rejections 6 -> 4. The remaining failures are type4 mean/variance/zero
fraction, type6 zero fraction and donor1/7 zero fraction.

**Recovery.** H0 0.890, gamma 0.719 (the best recovery of the configurations
that sample U).

**Verdict: not supported as stated.** The PPC improves slightly and gamma ESS
doubles, but the extra dispersion is itself unidentified on this panel, and
the dominant zero-fraction failures remain. The PPC improvement cannot be
attributed to a converged `phi_k` estimate.

## H3 - tighter regularising priors

**Statement.** Tighter priors (`alpha0 = 20`, or `gamma_sd = 0.25`) identify
gamma and improve its ESS at acceptable cost in fit.

Two configurations were run separately so the two knobs are not confounded.

### H3a - `alpha0 = 20`

**Diagnostics.** Divergences 102. Gamma ESS median 33, R-hat max 1.643 (still
24/24 failing). U ESS median collapses 1159 -> 593 with 133/384 coordinates
below 400 (vs 46); H0 ESS median falls to 198.

**PPC.** 6/48. **Recovery.** H0 0.860, gamma contrast 0.352 (vs baseline
0.664).

**Verdict: rejected.** The tighter usage prior does not identify gamma in any
useful sense, degrades U mixing, and the planted gamma recovery more than
halves. Caveat: the planted U was drawn with `alpha0 = 1`, so the recovery
comparison is structurally unfavourable to `alpha0 = 20`; the U ESS
degradation is not affected by that caveat.

### H3b - `gamma_sd = 0.25`

**Diagnostics.** Divergences 83. Gamma R-hat max 1.307 (the best of the
configurations that sample U), gamma ESS median 82, H0 ESS median 587, U ESS
median 1095. PPC unchanged at 9/48.

**Recovery.** H0 0.863, gamma 0.629 (no better than baseline 0.664).

**Verdict: supported for convergence only.** R-hat and ESS improve because
the prior shrinks gamma towards zero, i.e. the posterior is narrower, not
because the data identify gamma better. Recovery does not improve, and 16 of
24 gamma coordinates still have ESS below 400. It is a stabiliser, not
evidence that the effect is identified.

## H4 - fixing U instead of sampling it

**Statement.** Fixing U removes 384 coordinates and improves H0 / gamma
mixing, at a cost in calibration.

Two fixed values were compared: the per-cell NNLS projection of the counts
onto the baseline posterior-mean H0 (`h4-fixed-u`), and the baseline
posterior-mean U itself (`h4b-fixed-u-posterior`). The Dirichlet usage prior
stays in the target, so each variant is the baseline posterior conditioned on
U = u_hat.

**Diagnostics (`h4-fixed-u`).** Zero divergences in all four chains (from
174), and gamma is the only block that fully converges: R-hat 1.000/1.005, ESS
1,586/1,219. H0 R-hat max 1.117 with ESS median 89/min 44 - H0 mixing actually
worsens in ESS even though its R-hat improves. `phi` posterior mean 0.744 vs
1.93.

**PPC.** 25/48 rejected (mean 9, variance 5, zero fraction 11), median p 0.05.

**Recovery.** H0 0.977, gamma 0.828 - the best of every configuration.

**`h4b` (posterior-mean U).** Same zero divergences, gamma converged, but H0
R-hat max 1.833 / ESS 17, `phi` 0.177 and 42/48 PPC checks rejected; recovery
0.886 / 0.625. Fixing at the posterior mean is strictly worse than fixing at
the NNLS projection.

**Verdict: rejected as an inference model, informative as a diagnostic.**
Zero divergences and a converged gamma are bought by conditioning on a point
estimate: the likelihood is then over-confident, `phi` collapses to
compensate, and most PPC checks reject. The near-perfect recovery on planted
data shows the same over-confidence (it recovers the truth by ignoring the
uncertainty). Fixing U is useful for initialisation and for diagnosing which
coordinates cause the divergences; it is not a posterior.

## What the numbers say together

1. **Divergences and calibration are anti-correlated across these variants.**
   The configuration with the fewest divergences (H4) has the worst PPC, and
   the one with unchanged PPC (H1) has the second-fewest. Divergence counts
   alone are not a quality metric: they measure the sampler, and a narrower
   target is easier to sample.
2. **Gamma's failure is structural, not a missing gauge.** It is only "fixed"
   when gamma is effectively removed from the sampling problem (fixed U) or
   shrunk (gamma_sd). This matches `docs/decisions.md` §1: U is free per cell,
   so gamma enters only through the Dirichlet mean, and with `alpha0 = 1` that
   mean is weak.
3. **The one actionable improvement is the mean link (H1).** It reduces
   divergences by two thirds in both seed sets and improves H0 and gamma ESS
   without changing any PPC outcome. Promoting it to the model of record
   would require adding it to the NumPyro transcription and re-running the
   full workflow gate.
4. **Per-programme dispersion does not fix the PPC.** The zero-fraction
   rejections dominate and are a count-model feature (mass at zero), not a
   dispersion-scale feature.

## What was not run, and why

- **Literal `relu` link.** Singular at the simplex boundary (see H1); the
  posterior is not proper in practice and NUTS cannot initialise.
- **Per-gene `phi_g`.** The statistically natural dispersion extension
  (`docs/decisions.md` §11), but it adds 32 coordinates here (8,248 on the
  full data) with funnel geometry; a separate hypothesis with its own
  non-centred parameterisation.
- **NNLS-initialised U.** Initialisation only affects warm-up, which already
  adapts; the fixed-U experiment covers the more extreme version.
- **Non-centred U parameterisation.** A pure translation of the usage logits
  does not change curvature (the density is the same function in shifted
  coordinates), so the meaningful scaled version *is* the `alpha0`
  experiment (H3a).
- **SBC.** Needs many NUTS fits with the generating prior equal to the
  inference prior; the budget covered six configurations x 4-6 chains.

## Reproducing

```bash
uv sync
uv run maturin develop --release
uv run python experiments/e1-geometry/run_experiments.py   # ~20 min, 8 chain workers
uv run python experiments/e1-geometry/summarise.py         # tables above
```

`results.json` holds every configuration, including the negatives, with the
full PPC table, block diagnostics and recovery scores.

## Code changes

- `crates/dag-core`: `BaselineOptions` (`MeanLink`, `Dispersion`, `fixed_u`,
  `phi_programme_sd`), layout refactor, link and dispersion gradients, sampler
  `phi_programme` output, and `tests/geometry.rs` finite-difference tests.
- `crates/lppr-py`: constructor keywords and `phi_programme` in the sample
  output (plus the rustfmt pass the repository needed at `main`).
- `src/lppr_dag/reference.py`: the same variants for the independent
  cross-check; `src/lppr_dag/diagnostics.py`: per-observation concentration in
  the PPC. `tests/test_geometry.py` covers both.
- `docs/decisions.md` §12-16 records the design choices.
