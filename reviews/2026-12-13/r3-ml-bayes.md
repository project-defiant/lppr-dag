# R3 — ML / Bayesian statistics review of LPPR-DAG

Reviewer role: independent ML/Bayesian statistics specialist.
Repository reviewed: `/home/misio-pysio/projects/LPPR-DAG/main`.
Date: 2026-12-13. Read-only review.

## Scope and method

Material read: the manuscript (`manuscript/manuscript.tex`, `manuscript/sections/`,
`manuscript/tables/`, `manuscript/reports/`), the method documents (`docs/dag.md`,
`docs/identifiability-theory.md`, `docs/decisions.md`, `docs/bayesian-workflow.md`,
`docs/workflow.md`, `docs/comparator-benchmark.md`, `docs/tahoe-scaleup.md`,
`docs/annotation.md`), the machine-readable records (`manuscript/results/*.json`,
`docs/loo.json`), and the code of the density, gradient, sampler, projection,
identifiability-theory, LOO and diagnostics modules
(`crates/dag-core/src`, `crates/lppr-core/src`, `src/lppr_dag`, `experiments`).
Numerical spot-checks were done with the repository's own `.venv` interpreter in
`/tmp` with bytecode writing disabled; `tests/test_identifiability_theory.py`
was run read-only (11 passed). No repository file was modified.

I checked the negative-binomial pmf and both of its derivatives by hand against the
closed form, the Dirichlet density + softmax-Jacobian chain in
`crates/dag-core/src/model.rs`, the structural-model prior/Jacobian terms, the
projector algebra in `linalg.rs`, the reported ranks/null counts of the
softmax-shift experiment, the algebra of P5, and the claim counts in the
manuscript against the committed records. Where a claim is cited below, the
value is either in the record or is a direct consequence of the code.

## Verdicts

**Method (statistical soundness): sound kernels, uncalibrated inference, and a
novel-programme stage that is not a Bayesian posterior.** The count likelihood,
its derivatives, the Dirichlet chain, the masked projector and the NUTS plumbing
are carefully written and finite-difference tested (one generic point per
configuration). The identifiability document is unusually honest and mostly
correct (P4's `r + k(1+c)` count is reproduced exactly by the numerical module:
rank 6 / null 9 connected, 4 / 11 disconnected; P5's variance decomposition is
algebraically right). But no credible interval or credible set in the paper has
an empirical coverage check, SBC has three simulations and no power, the PPCs
reject the count model, γ and several H0/U coordinates fail R-hat/ESS, and
divergences persist. The novel-programme stage is a MAP fit with hard-EM
indicators, no sampler and a joint density that is not normalisable
(missing priors on its regression block). Several gauges are documented as
"fixed" when they are only prior-broken.

**Manuscript (accuracy): the individual numbers are faithful to the committed
records; the headline framing is not.** "Fully Bayesian", "exact
leave-one-out", "every model change passes the seven-step gate", "the number of
programmes is selected cleanly" and "the planted terms are recovered" are
stronger than the evidence. Most limitations are stated in the reports and the
Discussion, but not in the abstract, and some (warm-start leakage in the novel
LOO, missing priors, the residual doubly stochastic rotation gauge) are stated
nowhere.

## Findings (severity-ranked)

### Critical

#### C1. The paper's central claim, "a fully Bayesian generative model", is not the object that was fitted; the novel-programme posterior is improper

Locations: `manuscript/sections/titleblock.tex:29-37`,
`manuscript/sections/discussion.tex:5-10`,
`manuscript/sections/methods.tex:43-66,116-125`,
`crates/lppr-core/src/novel.rs:477-516,686-713`,
`src/lppr_dag/model.py:490-550`, `docs/workflow.md:8-16`,
`docs/decisions.md:352-374`.

What is claimed: the title block and Discussion describe one fully Bayesian
generative model for baseline programmes, novel programmes, structured effects
and annotation weights, "rather than a chain of post-hoc analyses".

What the code does:

- The novel stage is fitted by `fit_map` (L-BFGS on unconstrained coordinates);
  the spike-and-slab indicators are updated by hard EM between gradient runs
  (`docs/decisions.md:352-374`), and `docs/workflow.md:12-14` states there is no
  posterior sampler in this stage. There are therefore no posterior draws for
  `dH` or `V`, and the reported "credible set" of E3 is a hard-EM mask.
- `NovelModel::logp` (`novel.rs:477-516`) contains the NB likelihood, the
  Dirichlet prior on `V`, the novelty prior on `dH`, and the prior on `phi`.
  It contains **no prior on `nu0`, `gamma1` or `beta`**, although these are
  sampled parameters of the Dirichlet mean
  `m = softmax(nu0 + gamma1[t] + U Beta)`. `check_hyperparameters`
  (`novel.rs:686-713`) checks only their lengths. The softmax has an exact
  additive-shift gauge (`eta -> eta + c`), so the joint density is flat along at
  least one direction for every programme: the posterior is improper. For
  `L = 1`, `m ≡ 1` and the entire regression block is a pure gauge.
- The annotation layer is fitted in two different models: the NUTS baseline uses
  an independent Normal prior on `ψ` (`crates/dag-core/src/annotation.rs:97-105,178-192`),
  while the Bernoulli–Gaussian spike-and-slab lives in a separate Gibbs readout
  (`src/lppr_dag/prior.py`) that no experiment uses (only `tests/test_prior.py`
  imports it). The stages are fitted sequentially with plug-in estimates
  (baseline posterior mean `H0`, NNLS usage, residual, novel MAP), not jointly.

Why it matters: the central novelty claim is a joint posterior over the DAG.
What exists is three separately fitted models, one of which is a MAP/EM working
model. Intervals reported for novel parameters are conditional on a hard mask and
a point estimate and are not posterior credible intervals. The missing priors are
a one-line fix now but a real specification error the moment a sampler is added.

Recommendation: either (a) add proper priors to `nu0/gamma1/beta`, marginalise the
indicators and sample the novel stage, or (b) describe the framework as a staged
Bayesian model with MAP/EM components, remove "fully Bayesian" from the title
block/Discussion, and label every novel-stage interval as conditional.

#### C2. The decisive E3 "exact LOO" evidence is neither exact Bayesian LOO nor a test of the constraint; it is biased in favour of the joint model

Locations: `src/lppr_dag/loo.py:1-8,82-134,137-215,218-249`;
`manuscript/sections/findings/04_e3-novel.tex:18-32`;
`manuscript/sections/titleblock.tex:44-45`;
`manuscript/sections/discussion.tex:23-24`;
`experiments/e3-novel/scripts/h1_comparison.py:32-46`;
`src/lppr_dag/simulate.py:110-128`.

Three separate problems compound:

1. **Not exact.** `_profile_usage` (`loo.py:82-134`) maximises the held-out
   cell's NB likelihood over its factor scores instead of integrating them, and
   the fold's loadings and `φ` are plug-in MAP values. The predictive is a
   profile likelihood, not `p(y_i | y_{-i}) = ∫ p(y_i | θ) p(θ | y_{-i}) dθ`. On
   the synthetic baseline panel the exact LOO in `scripts/run_loo.py` really does
   integrate `U_c` by Monte Carlo; the novel LOO does not.
2. **Warm-start leakage.** In `exact_loo_joint` the full-data fit is computed
   first, and each fold is initialised from `full.state` (`loo.py:180-210`).
   The full fit has seen the held-out cell. `fit_map` is a local optimiser with no
   convergence certificate, so the fold estimate can retain that information.
   The sequential baseline is refitted from scratch (`loo.py:218-249`). The
   comparison is therefore asymmetric in the joint model's favour.
3. **The constraint is inactive and the data come from the joint model.** The
   fixture places `dH` outside the support of `H0`, so the orthogonality
   projector is the identity (the report admits this,
   `04_e3-novel.tex:29-32`), and `simulate_novel` draws `V` from the joint
   model's Dirichlet prior and `R` from its NB likelihood. The +563 nats therefore
   measure "true model beats NMF", not "orthogonality + novelty prior beats
   sequential NMF".

Why it matters: "323 of 330 folds" and "+563 nats" appear in the abstract and the
Discussion as the E3 headline. As executed they do not support the claimed
advantage of the constrained novel-programme component.

Recommendation: call it a profile predictive comparison; remove the warm start
(or demonstrate fold-fit convergence from fold-only initialisations); rerun on
data with `dH` overlapping `H0` so the constraint is active; report the number
with its caveat in the abstract, or drop it from the abstract.

### Important

#### I1. Identifiability theory and the implemented model disagree, and one continuous gauge is missing

Locations: `docs/identifiability-theory.md:157-163,186-202`;
`manuscript/sections/methods.tex:38,104-114`;
`docs/decisions.md:531-543`; `crates/dag-core/src/model.rs:414-447`;
`src/lppr_dag/identifiability_theory.py:271-344`.

- **Column-L1 conflict.** P3 (`identifiability-theory.md:186-202`) proves that
  the simplex on `U` and `V` already fixes the diagonal scale and concludes
  "No scale constraint is therefore needed in the model of record". The
  implementation imposes `∑_k H0[k,g] = 1` per gene (`methods.tex:38`,
  `decisions.md:531-543`, `model.rs:414-447`). Both constraints are present. The
  theory analyses a different model from the one that is sampled.
- **Missing doubly stochastic gauge.** With `U` rows and `H0` columns on their
  simplices, the likelihood `M = U H0` is invariant under
  `(U, H0) → (U R⁻¹, R H0)` for every doubly stochastic `R` (`R1 = 1`,
  `1ᵀR = 1ᵀ`): both constraints are preserved. This group has dimension
  `(k−1)²` (4 at `k = 3`). I verified numerically that a non-permutation `R`
  leaves both constraints and `M` invariant to 1e-16. The Dirichlet and softmax
  priors are not invariant, so the posterior is proper, but the likelihood has
  this continuous gauge and only the priors break it. P1 discusses the full
  `GL(m)` gauge and P3 only the diagonal subgroup; this residual gauge is not
  stated anywhere. The numerical simplex check
  (`identifiability_theory.py:306-318`) tests only `S1 = 0` (row sums of `W`), so
  it cannot see it.
- **Manuscript gauge claim.** `methods.tex:104-114` says the DAG implies three
  exact gauge directions (the additive `eps0`, `gamma`, `mu0/phi0` shifts), that
  they are removed, and that "what remains ... is the genuine weak
  identifiability of γ". What remains also includes the loading/usage rotation,
  which the theory document itself says is broken only by the prior (P1), and
  the doubly stochastic gauge. The sentence understates the non-identifiability.
- **P1's rank-deficiency remark is mis-derived** (`identifiability-theory.md:157-163`).
  It writes `dW = z qᵀ` with `dH = 0`; `dW` must be `C × m` while `z qᵀ` is
  `m × G` unless `C = m`, and `dM = z(qᵀH)` is not well-typed. The correct
  first-order direction is `dH = z qᵀ` with `dW = 0`, `z ∈ ker W`,
  `q ∈ ker Hᵀ`, giving `dM = W dH = 0`. The count `G − m` happens to be right
  because `ker W` is one-dimensional (`W = [U V]` with both blocks row-stochastic),
  so the construction is wrong but the conclusion survives.

Recommendation: state the doubly stochastic residual explicitly as a likelihood
gauge (and give the pin or the prior that fixes it), reconcile P3 with the
column-L1 constraint, and correct the P1 remark.

#### I2. The sparse annotation/SuSiE layer is described as the model but is neither sampled nor evaluated; there are no credible sets, coverage or FDR evidence

Locations: `manuscript/sections/methods.tex:83-102`;
`src/lppr_dag/prior.py:1-29,147-164,236-312`;
`crates/dag-core/src/annotation.rs:97-105,178-192`;
`manuscript/sections/findings/03_e2-structure.tex:64-76`;
`manuscript/reports/e3-novel.tex:72-75`.

- The manuscript says each programme's weights use a Bernoulli inclusion
  indicator with a Gaussian slab, that a term can be excluded exactly, that
  guards are always included and residualised, and that exact sampling is done
  on a screened subset. This is the Python Gibbs readout (`prior.py`). It is not
  in the NUTS target (which uses a Normal prior on `ψ`), and no experiment uses
  the readout.
- The readout's intervals are ordinary mixture quantiles including the zeros
  (`prior.py:289-312`), not intervals conditional on inclusion as
  `docs/decisions.md:21-22` states. Its "enriched" rule (`pip ≥ 0.5` and the CI
  away from zero, `prior.py:70-73`) in practice requires `pip > 0.975` because
  the 2.5% quantile is exactly 0 whenever the point mass at zero exceeds 0.025.
- The screen (`prior.py:147-164`) selects the 300 columns with the largest
  marginal association with the same `y` that is then used for inference, so the
  reported PIPs are conditional on a data-chosen event and are optimistically
  biased. This is documented, but it means the readout has no nominal
  calibration to begin with.
- There is no SuSiE implementation in this worktree: no sum-of-single-effects
  prior, no credible sets, no purity filtering, no coverage target, no FDR
  control. The only credible-set-like object is the E3 hard-EM mask, which the
  report itself calls "a MAP/EM approximate set, not a posterior credible set -
  the stage has no sampler" (`reports/e3-novel.tex:72-75`). The manuscript's
  SuSiE sentence (`methods.tex:91-93`) is an analogy only.
- E2 H3's "the planted terms were recovered" rests on `ψ` cosine 0.27–0.29 and
  term Jaccard 0.28–0.44 on a single 30-gene × 10-term panel with two seeds,
  using the Normal-prior model. One shuffled control is one draw from the
  permutation null, not a null distribution.

Recommendation: do not call the output a credible set unless a posterior over
the support exists; report expected FDR (`mean(1 − PIP)` over discoveries) and a
coverage simulation for the readout, or label it a heuristic enrichment score.

#### I3. "Every model change passes the seven-step gate" is contradicted by the recorded gates

Locations: `manuscript/sections/methods.tex:127-136`;
`manuscript/sections/titleblock.tex:36-37`;
`docs/bayesian-workflow.md:23-36,77-96,129-147`; `docs/workflow.md:8-16`.

The recorded baseline gate says SBC, PPC and exact LOO are **NOT RUN**, the
diagnostics are **PARTIAL** (four chains, R-hat max 1.55, γ failing throughout,
15/65/136/85 divergences), and the outcome is "accepted with concerns"
(`bayesian-workflow.md:33-36`). The structural gate is one chain of 30 kept draws
and marks SBC/PPC/LOO NOT RUN. The novel-programme gate marks SBC deferred
because there is no sampler and describes its PPC as smoke-tested for range only
(`workflow.md:10-16`). The SBC that exists is three simulations, with `φ` ranks
`[90, 97, 100]` near the upper edge; the document correctly says it cannot
establish calibration. The abstract's "passes a seven-step gate" is therefore
false as stated: the gate is *recorded*, with several steps not run.

In addition, the PPC rejections are not incidental: the rejected mean/variance
checks are what a single scalar dispersion cannot represent, and the zero
fraction rejections say the count model has the wrong mass at zero
(`bayesian-workflow.md:137-147`). The posterior summaries are therefore
conditional on a misspecified count model, which the paper acknowledges but the
abstract does not.

Recommendation: say "the gate is recorded, with steps marked NOT RUN", and move
the misspecification sentence into the abstract or drop the word "passes".

#### I4. Programme-number selection rests on a PSIS-LOO whose Pareto-k is invalid at the selected value

Locations: `manuscript/sections/findings/03_e2-structure.tex:41-52`;
`manuscript/reports/e2-structure.tex:48-58`;
`manuscript/sections/titleblock.tex:41-43`;
`manuscript/sections/discussion.tex:16-18`;
`manuscript/results/e2-structure.json`.

Max Pareto-k is 2.02, **3.71**, 1.93 and 1.34 at `k = 4, 6, 8, 10`; the selected
`k = 6` has the worst value. A Pareto-k above 1 means the PSIS importance
weights have infinite variance, so the ELPD at that `k` is not merely noisy, it
is unreliable. The claimed "three standard errors of the difference" uses the
per-run SE (~70) as the SE of the difference; the per-run SE is not the paired
difference SE, and with the PSIS failure the SE itself is suspect. The findings
paragraph says "suggestive, not certified", but the abstract says the number of
programmes "is selected at the planted value" and the Discussion says "selected
cleanly".

Recommendation: either report the ranking as exploratory only, or redo the grid
with a LOO that is stable at these weights (more draws, better warm-up,
`k`-fold or exact LOO on the small panel) before using it as a headline.

#### I5. The novel-programme likelihood is a quasi-likelihood on a clipped residual with the wrong offset and no propagated baseline uncertainty

Locations: `src/lppr_dag/residual.py:1-34,73-191`;
`docs/decisions.md:334-350`; `manuscript/sections/methods.tex:63-66`;
`crates/lppr-core/src/novel.rs:550-684`.

`R = max(0, Y − s û H0)` is a mixed discrete/continuous variable with a point
mass at zero; it is then fed to a NB density with non-integer `R` and with the
**original library size** `s` as offset. `E[R]` is not `s V dH` and the residual's
own count scale is much smaller than `s`, so the `dH` scale is pulled by the
prior/`φ` rather than by the data. On the real ISG panel the unconstrained fit
has `φ = 0.029` and 2,948/3,000 entries included, consistent with this mismatch.
`propagate_error` (`residual.py:140-191`) computes the NNLS projection
uncertainty, but it is a diagnostic: the likelihood never uses it, so `dH`
intervals are conditional on `H0` and `û` with no propagated uncertainty. The
manuscript sentence "The residual itself is the NNLS projection of treated cells
on H0, with error propagation from the projection" (`methods.tex:63-66`) reads as
if the propagation were part of the model.

Recommendation: use the residual's own offset (or model `Y` directly with the
baseline term as a known offset), state the quasi-likelihood explicitly, and keep
`propagate_error` out of the model description or actually propagate it.

### Minor

1. **Permutation-matching bug.** `best_match_cosine`
   (`src/lppr_dag/diagnostics.py:163-188`) truncates `itertools.permutations` to
   the first 5,040, which for `k = 10` are exactly the permutations fixing the
   first three labels (I verified: one distinct prefix among the first 5,040).
   The "best" H0 cosine at `k = 8, 10` in E2 is therefore computed over a
   label-biased subset, contradicting the docstring's "greedy beyond it".
2. **Missing softmax Jacobian in the `V` MAP.**
   `src/lppr_dag/model.py:321-337,350-372` optimises `V = softmax(Z)` but scores
   `log p(V, ...)`, not `log p(V(Z)) + Σ log V`. The mode of the target in `Z`
   differs from the mode in `V`; `_softmax`'s 1e-12 floor is also not
   differentiated. Fine for a point estimate, wrong as "the MAP".
3. **Numerical error in the concentration/dispersion confirmation.**
   `identifiability_theory.py:702-708` differentiates the variance with respect
   to `log α` but omits the factor `α/(α+1)`; the singular-value ratio 0.13 at
   `α = 2` is therefore not the derivative of the stated variance. The
   `mean_rank = 0` check is tautological (`mean_of` ignores its argument), and
   `donor_scale`'s `compute` omits `log_tau_d` by construction
   (`identifiability_theory.py:745-747`), so both confirm the definitions rather
   than the model.
4. **Mixed diagnostic standards.** `diagnostics.py:97-110,134-150` computes
   non-rank-normalised split R-hat and per-chain ESS, while the Tahoe readout
   uses rank-normalised split R-hat and multi-chain bulk ESS
   (`shared_interactions.py:245-329`). The manuscript's R-hat/ESS numbers come
   from the weaker implementation.
5. **The machine-readable verdict vocabulary is unused.** Every record in
   `manuscript/results/*.json` has `"verdict": "recorded"`, while the schema and
   the Supplementary table document `supported / refuted / inconclusive / mixed`
   (`manuscript/scripts/results.schema.json:66-70`;
   `manuscript/sections/supplementary.tex:26`). The tables therefore carry a
   verdict column with no verdict in it.
6. **Guard residualisation is not exact for a proper subset.**
   `docs/decisions.md:90-94` and `docs/annotation.md:69-73` say a term that is a
   subset of a guard has "no variation left". With a binary guard and an
   intercept, a proper subset indicator is not collinear with the guard; only a
   programme whose log loading is exactly additive in the guard is fully
   removed. The test uses `y = 3·mito + noise` (`tests/test_prior.py:55-87`), the
   easy case.
7. **Tahoe shared-interaction evidence is four-fold LOO with rank selection on
   the same folds.** `docs/tahoe-scaleup.md:171-201`; the paired SE
   (`shared_interactions.py:161-189`) has 3 degrees of freedom, so "better at
   2 se" is at best `p ≈ 0.1` (two-sided t), not a calibrated comparison, and
   `r = 3` was selected on the same folds. The interaction readout is correctly
   declared unconverged (τ R-hat 2.95, bulk ESS 3) and no entry claim is made.
8. **Single permutation null and missing uncertainty on some metrics.** E2 H3
   uses one shuffled annotation matrix; E3 H3 reports precision@20 = 0.40 with no
   interval; divergence counts are reported without replication error. Most of
   these are acknowledged as one-panel/two-chain studies in the Discussion.
9. **"Posterior conditioned on U" is a slice, not a conditional.** With `U`
   fixed, keeping the Dirichlet factor (`decisions.md:690-706`;
   `model.rs:454-456,582-605`) targets `p(Y, θ, U = û)`, not
   `p(θ | Y, U = û) ∝ p(Y | θ, û) p(θ)`. The claim of decision #15 that this is
   "exactly the baseline posterior conditioned on U" is incorrect; it is the
   joint density restricted to a slice, and it is deliberately why γ remains
   prior-informed.
10. **Priors on expanded gauge vectors.** `model.rs:560-562,608-618` applies
    i.i.d. Normal priors to the *expanded* sum-zero / double-centred vectors, not
    to the free coordinates. This is a legitimate prior on the subspace, but the
    nominal `gamma_sd`/`mu0_sd` is not the marginal sd of the reported contrasts,
    so prior-scale statements in the text are approximate.
11. **Composite equations.** `methods.tex` Eq. (2) and (4) contain terms that no
    single fitted stage has: `δ` and batch `b` together in the baseline mean
    (the baseline model has no `δ`; the structural model has `δ` but no count
    likelihood), and `δ1` in the `V` mean (the novel model has
    `nu0 + γ1 + Uβ`, no `δ1`; the `V` regression is formally deferred,
    `decisions.md:270-292`). This is acceptable for a DAG overview but should be
    labelled as the full DAG, not as the fitted model.
12. **Latent-vs-observed cell type is a point-estimate comparison, not a
    posterior one.** E2 H4 uses an EM mixture with fixed uniform weights and
    selects the number of types by retrospective ARI while the ELBO increases
    with components (`03_e2-structure.tex:78-88`). The "as good as observed"
    claim holds only for clean usage; with the NUTS posterior `U`, γ cosine drops
    to 0.27–0.36. The text says this, but the summary sentence could be read as a
    general claim.

## What holds up

- The NB log pmf and both derivatives match the closed form exactly; the
  Dirichlet kernel + softmax Jacobian chain (`model.rs:581-605`) is correct,
  including the digamma terms from the normalising constant.
- The structural prior in log coordinates includes the `log τ` Jacobian
  (`structural.rs:433-461,526-527`), and the `log α0` chain is correct.
- `MaskedProjector` implements `P = Z − ZQᵀ(QZQᵀ)⁺QZ` correctly, and
  `P` symmetric idempotent makes the gradient transform the same as the forward
  projection (`linalg.rs:198-310`); the recorded orthogonality violation
  (1.1e-14) is consistent with that.
- P4's softmax-shift count is right: `rank(A) = G + T − c`, null dimension
  `r + k(1 + c)`, and I reproduced the reported 6/9 and 4/11 numerically.
- P5's law-of-total-variance decomposition is correct as written.
- The paper is to be credited for reporting many negative results (triangular
  pin, per-programme dispersion, fixed U, novelty prior failing to break the
  rotation, infeasible constrained kernel on dense H0) and for not presenting
  unconverged blocks as results.

## Recommendations (concrete)

1. **Make the Bayesian claims true or drop them.** Add priors on
   `nu0/gamma1/beta`, marginalise the novel indicators (or sample them), and
   either sample the novel stage or remove "fully Bayesian" and relabel every
   novel interval as conditional on a hard mask and a MAP fit.
2. **Re-do the E3 LOO comparison without leakage and with the constraint
   active.** Fold fits must start from fold-only information, the held-out usage
   must be integrated (or the metric renamed a profile predictive), and the
   simulation must have `dH` overlapping `H0`; otherwise the 323/330 claim should
   leave the abstract.
3. **Add calibration evidence before any credible-set or interval claim.**
   Hundreds of SBC simulations with all parameters ranked, empirical coverage of
   `ψ` and `dH` intervals, and expected-FDR summaries. Until then, mark the
   annotation and novel-programme inference as exploratory, and reconcile the
   identifiability document with the implemented double-simplex parameterisation
   by stating the `(k−1)²` doubly stochastic gauge.
