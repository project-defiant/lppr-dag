# Decisions

Non-obvious choices in the annotation-prior layer, recorded with the reason
and the consequence. The design authority is `docs/dag.md`.

## 1. Spike-and-slab rather than horseshoe

**Context.** `psi` must be sparse: most terms should not load on a programme.

**Decision.** Use a Bernoulli inclusion indicator with a Gaussian slab
(`psi_a | z_a = 1 ~ N(0, tau^2)`, `psi_a | z_a = 0 = 0`). The Rust kernel
exposes the log density and gradient for `psi`; the Python readout samples
the indicators.

**Why.** The point mass at zero gives exact sparsity and an interpretable
posterior inclusion probability per term, and the conjugate slab makes the
single-site Gibbs update closed-form. A horseshoe would shrink small weights
but never report "this term is excluded", which is what the enrichment
table needs.

**Consequence.** Reported intervals are conditional on inclusion; a term
with low inclusion is summarised by draws that are mostly zero.

## 2. All GO aspects, propagated to `is_a` ancestors

**Context.** GO offers three aspects and both direct and propagated
annotations.

**Decision.** Use all three aspects and propagate annotations to ancestors
by default (`--no-propagate` disables it).

**Why.** The prior is about gene-set membership, not only biological
process; cellular-component terms are needed for the confounding guard, and
propagation is the standard GO gene-set convention. Keeping the namespace on
each term lets the readout report the aspect.

**Consequence.** `A` is larger, but the 5-500 size filter removes the
unspecific propagated terms while specific child terms remain.

## 3. Symbol mapping via gene order and HGNC; drop ambiguity

**Context.** GOA annotates UniProt entries by gene symbol, while `A` is
indexed by Ensembl id.

**Decision.** Map symbols through the frozen gene order's `gene_name`
column and the HGNC approved `symbol` column. A symbol that maps to zero or
several Ensembl ids is dropped.

**Why.** Guessing among several ids would silently move an annotation to the
wrong gene. HGNC resolves symbols that the frozen file's names no longer
carry.

**Consequence.** A small number of annotations are lost; the build summary
records the number of mapped symbols.

## 4. Term-size filter after alignment; guards bypass it

**Context.** Raw term sizes are genome-wide, but `A` covers only 8,248
genes.

**Decision.** Apply `5 <= n_genes <= 500` after mapping to the frozen order.
Terms listed as guards bypass the upper bound.

**Why.** Filtering before alignment would keep terms that are tiny in the
target gene set; the guard needs the broad mitochondrion/ribosome sets even
though they exceed 500 genes.

## 5. Deduplicate identical columns

**Context.** Reactome and GO often describe the same gene set.

**Decision.** Merge columns with identical aligned gene sets, keep one
canonical term, and record the others as aliases.

**Why.** Identical columns are perfectly collinear; keeping both makes the
inclusion probabilities arbitrary between them.

**Consequence.** 688 columns were merged in the K562 build. Aliases preserve
the provenance.

## 6. Confounder guard by residualisation

**Context.** A programme dominated by mitochondrial genes would load on
every oxidative term, because those terms are subsets of the mitochondrion
set. This is the confounding failure mode named in `docs/dag.md` §4.

**Decision.** Guard columns (mitochondrion, ribosome) are always included
and are never reported. Before sampling, every candidate column is
residualised against the intercept and the guard columns.

**Why.** After residualisation a term that is a subset of a guard has no
variation left, so its Bayes factor is one and it cannot be reported as
enriched. Partially overlapping terms are judged on the part the guards do
not explain, which is the enrichment question of interest.

**Consequence.** The guard test in `tests/test_prior.py` shows the oxidative
terms stay at zero with the guard while at least one of them is strongly
included without it. Guard weights are reported separately for diagnostics.

## 7. Screen large annotation matrices

**Context.** `A` has ~8,000 columns; a full Gibbs sweep at thousands of
iterations per programme is avoidable.

**Decision.** If `p > max_terms` (default 300), keep the columns with the
largest marginal association plus all guards, then sample exactly on that
subset. The number screened out is recorded in the result.

**Why.** Marginal screening is deterministic and cheap, and the guard
columns are never screened out.

**Consequence.** Credible intervals are conditional on the screen; this is
documented in `EnrichmentResult` and the module docstring.

## 8. Pin releases and checksums

**Context.** "Current" download URLs change silently.

**Decision.** Pin Reactome release 98, GO 2026-08-05 and record the GOA and
HGNC dates in `config/annotation-sources.json`; commit
`config/annotation-checksums.sha256`. Downloads go to `.part` files and are
verified before being renamed.

**Why.** The annotation matrix must be reproducible from the repository
alone (plus the raw downloads).

**Consequence.** Re-pinning a source is an explicit `--update-checksums`
commit.

## 9. Gene order stays in the LPPR repository

**Context.** The frozen 8,248-gene order is owned by the LPPR repo.

**Decision.** Read it read-only through `--gene-order`; do not vendor a copy.

**Why.** Duplicating a frozen file invites drift, and the brief forbids
modifying the LPPR worktree.

**Consequence.** Every build command needs the gene-order path; tests use a
small fixture instead.

## 10. Rust gradient, Python Gibbs readout

**Context.** The brief requires `logp`/`grad` for `psi` in Rust and a Python
readout with intervals.

**Decision.** Implement the prior density and gradient in `lppr-core` and an
independent single-site Gibbs sampler in `prior.py`.

**Why.** The Python package must stay importable without building a native
extension (`uv run pytest` must pass on its own), so the readout cannot call
the Rust kernel. The Rust tests pin the density and gradient; the Python
tests pin the sampler.

**Consequence.** The prior formula exists in two languages, so changes must
update both and the finite-difference test in
`crates/lppr-core/tests/annotation_prior.rs` protects the Rust side.
Non-obvious choices in the structural-effects stage (stage 3 of `docs/dag.md`),
recorded with the reason and the consequence.

## 1. Port the level-1 composition kernel from LPPR, with attribution

**Context.** The LPPR repository already contains a validated level-1 model
(Dirichlet composition, NUTS plumbing) in `crates/lppr-core`.

**Decision.** Port the relevant pieces - the Dirichlet density, the
`nuts-rs` posterior wrapper and the sampler settings - into this worktree's
`lppr-core`, with a header naming the source in every adapted file. Do not
rewrite them from scratch and do not depend on the read-only LPPR worktree.

**Why.** The brief requires reuse with attribution, and a path dependency on a
sibling worktree would make the build unreproducible.

**Consequence.** The two copies can drift; the finite-difference gradient test
and the closed-form density test protect this side.

## 2. Marker anchoring is a structural zero, not shrinkage

**Context.** `gamma[k, t]` competes with `delta[d, p, k]`: when a donor does
not contain a cell type, only the sum is identified (`docs/dag.md` §4).

**Decision.** `gamma[k, t]` is a free parameter only where programme `k` is a
marker of cell type `t`. Outside the mask it is not sampled at all
(`StructuralModel::param_dim` counts the marker pairs) and `unconstrain`
rejects a non-zero value there.

**Why.** A prior could shrink a non-marker effect but would still let it absorb
donor signal. A structural zero makes the remedy exact and the remaining
model strictly smaller than the confounding one.

**Consequence.** `identifiability` reports both null-space dimensions: with
anchoring a component that contains one non-marker cell type loses its
`delta`/`gamma` split. If every cell type of a component is a marker, the
split survives and the report says so.

## 3. Hierarchical donor effects with an estimated scale

**Decision.** `delta[group, k] ~ Normal(0, tau_d^2)` and
`tau_d ~ HalfNormal(0.5)`, sampled through `log_tau_d`.

**Why.** Partial pooling is the point of the hierarchical stage: a donor x
perturbation effect with few cells is shrunk towards zero, and `tau_d`
measures how heterogeneous the donors are instead of being fixed.

**Consequence.** `delta` is flattened group-major,
`group = donor * n_pert + pert`; the gradient of `log_tau_d` includes the
`-n_delta` term of the normal and the half-normal tail.

## 4. Log-scale hyper-priors carry their Jacobian

**Context.** NUTS samples `log_tau_d` and `log_alpha0`, not `tau_d` and
`alpha0`.

**Decision.** `log_prior` is the density in the sampled coordinates: the
half-normal on `tau_d` is evaluated on the log scale with its `+log tau_d`
Jacobian, while `log_alpha0 ~ Normal(log 20, 1)` is a prior on the log
concentration directly (no Jacobian). Documented in the method docs.

**Why.** Mixing conventions is a classic silent error: a prior written for
`tau` but sampled as `log tau` is off by the Jacobian.

**Consequence.** `logp` is exactly the NUTS target and the finite-difference
test differentiates it in the sampled coordinates.

## 5. The intercept gauge is left to the prior

**Context.** `mu0`, `delta` and `gamma` share an additive shift; even a fully
balanced design has one null direction (`mu0 += c`, `delta -= c`).

**Decision.** Do not project the parameters onto a gauge. The zero-centred
priors make the posterior proper and pick the split; predictions are
unaffected.

**Why.** The gauge is not needed for inference, and projecting would
complicate the hierarchical prior (the shift would change `tau_d`).

**Consequence.** Individual `mu0` and `delta` values are reported relative to
this prior-chosen split; contrasts (`delta` differences, `gamma` differences)
are the interpretable quantities. `identifiability` reports the gauge
explicitly so it is not mistaken for data information.

## 6. Identifiability as connected components

**Decision.** Build the bipartite graph of observed donor x perturbation
groups and cell types; the null-space dimension per programme is
`n_components + 1` without anchoring and
`1 + #components whose cell types are all markers` with it.

**Why.** This is the exact rank of the cell-level design matrix (intercept,
group and cell-type columns), so it states precisely which effects the data
can separate - not a heuristic condition number.

**Consequence.** The tests demonstrate both halves: shifting `delta` by
`+eps` and `gamma` by `-eps` inside a component leaves the likelihood exactly
unchanged, and the same shift without the `gamma` half (its entry is a
structural zero) moves it.

## 7. Adam MAP for validation, NUTS for inference

**Decision.** Ship both: `map_fit` (Adam on the unconstrained coordinates) is
the fast point estimate used for recovery tests and NUTS initialisation;
`sample` runs NUTS and is the inference engine.

**Why.** A full NUTS fit per simulated data set is too slow for the recovery
grid, while MAP alone would not exercise the posterior.

**Consequence.** Recovery is checked at the MAP; the sampler has its own
diagnostic test. The workflow record marks the steps that only MAP can reach.

## 8. The V regression is deferred to the integration task

**Context.** The brief asks for the U (and V) regression, and `docs/dag.md`
§5 defines stage 3 as regressing both `U` and `V` on `p`, `d`, `t`, with
`V[c, :] ~ Dirichlet(alpha1 * softmax(nu0 + gamma1[l, t] + delta1[d, p, l] +
U[c, :] . Beta[:, l]))` and `V = 0` when `p = 0`. This worktree implements
only the U side.

**Decision.** Do not implement V here. V's generative model is owned by the
parallel novel-programmes workstream (`feat/novel-programmes`, task N1); the
V regression is wired in by the integration task after N1 merges. The
controller ruled this explicitly for round 1.

**Why.** A second, independently written definition of V would duplicate the
model and could diverge from N1's; a single owner of V's definition keeps the
DAG consistent. Re-deriving V here would also mean guessing the novel
programme count `l` and the `U -> V` edge `Beta` before N1 fixes them.

**Consequence.** This stage covers the structured effects on baseline
programmes only. The integration task must reuse N1's V definition, extend
the parameter vector with `nu0`, `gamma1`, `delta1` and `Beta`, and re-run the
workflow gate; until then the V path is a known scope gap, recorded in the
task report.

Non-obvious choices in the novel-programme stage, with the reason and the
consequence. The design authority is `docs/dag.md`.

## 1. Orthogonality by projection, not by penalty

**Context.** `dH` must satisfy `dH H0^T = 0`.

**Decision.** Parameterise `dH = A P_z` with `P_z = Z - Z Q^T (Q Z Q^T)^+ Q Z`,
where `Q` is an orthonormal basis of the row space of `H0` and `Z` is the
diagonal spike-and-slab mask. With all entries included `P_z` is the plain
projector `I - Q Q^T`. The gradient is `dL/dA = (dL/ddH) P_z` because `P_z`
is symmetric and idempotent.

**Why.** A penalty would leave the constraint approximately satisfied and
add a weight to tune. The projection makes it exact for every `A`, and the
chain rule costs one extra projection.

**Consequence.** The loadings live in a linear space that contains signed
vectors, the mask changes the subspace, and the pseudo-inverse is needed when
the included genes do not cover the row space of `H0`.

## 2. Signed novel loadings

**Context.** `dag.md` writes `log dH` (positive), and `H0` from NMF is
non-negative. But a non-negative `dH` orthogonal to a non-negative `H0`
must have disjoint support from every baseline programme, which is
impossible when `H0` covers all genes.

**Decision.** Keep `dH` signed in the orthogonal complement and require the
implied negative-binomial mean `s V dH` to be non-negative. Where the mean
is not positive at an observed count the density is zero; the gradient there
is reported as zero because the boundary is not differentiable.

**Why.** It is the only way to have exact orthogonality and a usable
likelihood on dense `H0`.

**Consequence.** Sign flips of a programme are absorbed by the usage, and
`V` can concentrate on the programme that makes the mean positive. The
novelty prior still favours genes with no baseline loading.

## 3. Residual = positive part of the NNLS residual

**Context.** The novel stage needs non-negative residual counts.

**Decision.** `R = max(0, Y - s u_hat H0)` with `u_hat` from per-cell NNLS,
and the NB density is evaluated as its continuous extension at fractional
`R`.

**Why.** NNLS is the natural projection and its KKT conditions give a
computable diagnostic. The negative binomial is the count model specified
for the residual, and its density is defined for real counts through
`lgamma`.

**Consequence.** Clipping biases the residual upward near zero and the
fractional NB value is a quasi-likelihood. Both are reported
(`clipped_fraction`, `kkt_violation`, `propagate_error`) and documented in
`docs/novel-programmes.md`.

## 4. Gene-level novelty prior, shared across programmes

**Context.** The spike-and-slab should favour genes that do not load on
`H0`.

**Decision.** `pi_g = sigmoid(logit(pi0) + kappa * novelty_g)` depends on
the gene only, and the inclusion indicators are an input to the kernel. The
spike is enforced structurally (`P_z` zeroes excluded entries exactly), and
`fit_map` can update the indicators by hard EM from their posterior odds
under a narrow spike.

**Why.** The prior expresses a property of the gene relative to `H0`, not of
a particular programme, and keeping the indicators explicit lets the kernel
expose an exact gradient for fixed indicators. Hard EM is the honest update
when the spike is a point mass: the posterior of an entry with non-zero
loading is degenerate, so a narrow-spike approximation is used only to
decide inclusion.

**Consequence.** Indicator updates need a feasible repair: a mask that
zeroes every loading at a gene with counts makes the density identically
zero, so entries are re-included until the mean is valid. With all
indicators fixed to one, `pi_g` still only contributes a constant.

## 5. Optimisation in unconstrained coordinates

**Context.** `V` rows live on the simplex and `phi > 0`.

**Decision.** `V = softmax(Z)`, `phi = exp(log_phi)`, all other parameters
free, optimised by backtracking gradient ascent with per-block step
normalisation. Held-out usage in LOO is profiled unconstrained.

**Why.** It removes bound constraints from the optimiser, and the chain rule
is local to the wrapper. The simplex normalisation is what makes the `V`
scale identifiable relative to `dH`.

**Consequence.** The softmax is floored at `1e-12` to keep the Dirichlet
density finite. A step that leaves the feasible mean region is rejected.

## 6. Exact LOO means refit, not PSIS

**Context.** The brief asks for exact LOO on held-out cells.

**Decision.** Refit the model without each held-out treated cell and evaluate
its predictive likelihood with a profiled factor score. Warm starts come
from the full fit.

**Why.** It is exact by definition and does not rely on an importance-sampling
approximation that is fragile with a Dirichlet prior and a spike-and-slab.

**Consequence.** It costs one refit per cell. Both the joint model and the
sequential baseline get the same held-out profiling rule.

## 7. Sequential baseline: NNLS projection + Lee-Seung NMF

**Decision.** Freeze `H0`, project, factorise the residual with
multiplicative updates, refit usage by NNLS, and estimate `phi` by moments.

**Why.** It is the fast baseline named in `dag.md` section 4, and the
multiplicative updates need no tuning.

**Consequence.** Its loadings are non-negative and its scale is normalised
into `dH`; the LOO profile absorbs the remaining scale freedom.

## 8. PyO3 bindings built by cargo in tests

**Context.** The Rust core must be usable from Python without making the
Python test suite depend on a maturin build in this stage.

**Decision.** `crates/lppr-py` is a `cdylib` extension; `tests/conftest.py`
runs `cargo build -p lppr-py` and imports `liblppr_py.so` as `lppr_py`. The
workspace excludes it from `cargo test`.

**Why.** It keeps one source of truth for the kernel and still lets pytest
exercise the real Rust code.

**Consequence.** `uv run pytest` needs a Rust toolchain. Packaging the
extension as a wheel is left for a later stage.

## 9. Simulations use sparse `H0`

**Context.** A positive orthogonal `dH` exists only where `H0` is zero.

**Decision.** Simulation fixtures put `H0` on a small block of genes so a
positive `dH` and a feasible MAP start exist.

**Why.** It isolates the estimator from the sign/feasibility problem while
the dense-`H0` behaviour remains documented.

**Consequence.** The simulations are optimistic about identifiability; the
rotation tests cover the part that does not depend on the simulation.

## 10. Proper priors on the usage regression (the softmax shift gauge)

**Context.** `V[c, :] ~ Dirichlet(alpha1 * softmax(nu0 + gamma1[t[c], :] +
U[c, :] Beta))` has an exact additive-shift gauge `eta -> eta + c`: adding
`c` to `nu0` and `-c` to every `gamma1` row leaves the mean - and therefore
the likelihood and the Dirichlet term - unchanged. The kernel carried no
prior on `nu0`, `gamma1` or `beta`, so the density was flat along that
direction and the posterior improper. `docs/identifiability-theory.md` (P4)
gives the shift-gauge dimension as `r + k(1 + c)`.

**Decision.** Add proper priors to the regression block:

```text
nu0 = contrast + mean * 1,
contrast ~ Normal(0, nu0_sd^2),  mean ~ Normal(0, nu0_shift_sd^2)
gamma1 | tau_g ~ Normal(0, tau_g^2),  tau_g^2 ~ InverseGamma(tau_shape, tau_rate)
beta   | tau_b ~ Normal(0, tau_b^2),  tau_b^2 ~ InverseGamma(tau_shape, tau_rate)
```

with `tau_g` and `tau_b` sampled through `log tau` (Jacobian included).
The contrast prior is the sum-zero Normal of the shift-free part; the shift
coordinate gets a broad proper prior instead of a hard constraint, so the
optimiser stays unconstrained and the density is normalisable on all of
`R^L`. Defaults: `nu0_sd = 1`, `nu0_shift_sd = 5`, `tau_shape = 3`,
`tau_rate = 0.5` (prior mean of `tau^2` is 0.25, i.e. coefficients of scale
0.5, matching the structural stage's `tau_gamma`).

**Why.** The prior is proper and the negative-binomial likelihood grows at
most polynomially in the parameters, so the posterior is proper **for the
identified loading `dH = A P_z`** and for every reported quantity. The raw
optimiser state `A` is a redundant coordinate: the density is flat over
`ker P_z`, so the posterior over `A` itself keeps an improper flat direction
there. MAP estimates and reported summaries are unaffected because they
depend on `A` only through `dH`. The conjugate inverse-gamma on `tau^2`,
rather than the half-Normal used in the
structural stage, keeps the joint MAP finite: with a half-Normal the density
behaves as `tau^{1-n}` as `tau -> 0` when all `n` coefficients vanish, so the
MAP does not exist (the funnel). The priors *break* the gauge by shrinkage
rather than removing it; summaries of `nu0`, `gamma1` and `beta` are
therefore prior-dependent along the gauge and are reported as such.

**Consequence.** `logp` is finite and integrable along the gauge
(`the_gauge_direction_has_a_finite_normaliser`), the new blocks have
finite-difference-checked gradients, and the E3 experiments were re-run with
the priors in place: the aggregate metrics move in the third to sixth
decimal and no verdict changes (the H1 profiled-LOO difference mean goes
from 563.32 to 563.28 nats, H2/H4 recovery angles move by < 0.1 degrees).
The seven-step record is in `docs/bayesian-workflow.md`.

Non-obvious choices of the baseline-programme stage, each with the reason and
the consequence. The design authority is `docs/dag.md`.

## 1. Unconstrained parameterisation for NUTS

**Context.** NUTS needs an unconstrained real vector; the model has two
simplices (`U` rows and `H0` columns).

**Decision.** `U[c,:] = softmax(u[c,1..k-1], 0)` with the last logit fixed at
zero, and `H0[:,g] = softmax_k(phi0 + psi0 A[g,:] + eps0[:,g])` gene by gene.
Every remaining additive gauge is removed by construction:

- `eps0` columns sum to zero (the per-gene shift of the H0 logits),
- `gamma` is double-centred, zero row and column sums (the cell-type shift is
  absorbed by the softmax and the programme shift by `mu0`),
- `mu0` and `phi0` sum to zero (the programme shift of the softmax argument).

`phi = exp(log_phi)`.

**Why.** The `k` softmax logits of a row have an exact additive gauge that the
Dirichlet prior on `U` cannot pin, so one coordinate must be fixed or the
posterior is improper. The per-gene softmax of `H0` enforces the column-L1
constraint exactly instead of through a penalty. The other gauges were first
left to the priors; NUTS then wandered along the resulting near-flat ridges
(`gamma` ESS 18/600 in a diagnostic run), so they are now removed exactly.
The gradients are chained through each constraint and checked by finite
differences.

**Consequence.** Contrasts of `gamma` and differences of `H0` rows are
identified; the free `gamma` block has `(k-1)(t-1)` coordinates and is
reported as a double-centred contrast.

## 2. Negative binomial in mean parameterisation

**Decision.** `Y[c,g] ~ NegBinomial(mean = s[c] * mu[c,g], concentration = phi)`
with a single scalar `phi`, log pmf written with `ln_gamma`, and analytic
derivatives with respect to both the mean and `phi`.

**Why.** The mean parameterisation chains directly onto `mu = U H0`, and a
scalar concentration is what the design writes (`phi`). A per-gene dispersion
is a later extension; the gradient code is already per-gene in shape.

**Consequence.** Overdispersion is shared across genes; a gene with a
different dispersion is absorbed into the loading residual.

## 3. Spike-and-slab as a marginalised two-Gaussian mixture

**Decision.** `eps0 ~ (1 - pi) N(0, spike^2) + pi N(0, slab^2)`, marginalised
over the inclusion indicator, with fixed hyper-parameters in
`BaselinePrior`.

**Why.** The point mass at zero has a discontinuous gradient; the narrow
spike is the standard smooth surrogate, and marginalising avoids sampling a
discrete indicator in NUTS. The mixture is computed in log space
(`logsumexp`) for stability.

**Consequence.** This stage does not report exact posterior inclusion
probabilities for `eps0`; the annotation layer (`psi0`) carries the sparse
structure where inclusion matters.

## 4. The annotation term is a trait

**Decision.** `AnnotationTerm` has `n_terms`, `n_genes`, `add_to_logits`,
`accumulate_grad`, `log_prior` and `grad_prior`. `NoAnnotation`,
`DenseAnnotation` and the `AnyAnnotation` enum implement it.

**Why.** The annotation matrix is a separate work package and is not present
in this worktree; the baseline model must be fully testable with a synthetic
`A`. The trait also lets the real sparse Reactome/GO matrix plug in without
touching the model.

**Consequence.** Every annotation test in this worktree uses a synthetic
dense `A`; the prior on `psi0` is an independent Normal with a configurable
scale.

## 5. Size factors are library sizes

**Decision.** `s[c]` is the cell's total UMI count (not a geometric-mean
normalised offset).

**Why.** `U` is a simplex and every `H0` column sums to one, so
`mu = U H0` is a relative mean bounded by one. The count scale must live in
the offset: with `s` the library size, `s * mu` is on the observed count
scale (average `s / n_genes` per gene for a uniform loading).

**Consequence.** `mu` is a relative mean; absolute expression is
`s * mu`. A model that also lets `U` carry magnitude would need the LPPR
row-L1 convention instead.

## 6. Column-L1 on H0, row-simplex on U

**Decision.** For every gene, `sum_k H0[k,g] = 1`; for every cell,
`sum_k U[c,k] = 1`.

**Why.** This is the brief's identifiability constraint: it fixes the
programme scale in `H0` and leaves the programme activity in `U`. It differs
from the LPPR projection convention (rows of `H` sum to one, `U` carries the
magnitude), which is why `H0` here is not comparable entry by entry with a
projected `H` from the LPPR repo.

**Consequence.** `H0[:,g]` is a composition over programmes for each gene,
so a gene can only load on a programme at the expense of the others. The
two simplices fix the diagonal scale but leave the doubly stochastic
rotation `DS(k)` of dimension `(k-1)^2`, which only the priors (or a pivot
pin) break (`docs/identifiability-theory.md` P3).

## 7. Control-cell choices

**Kang.** The untreated 10x pool (`GSM2560248_2.1`) only, singlets, cells with
at least 500 counts and 250 detected genes; donor is the demuxlet `ind`, cell
type is the annotated `cell`. Controls come from one library, so no batch
contrast is stored (a single-level batch is not identifiable).

**K562.** Non-targeting control cells of the sci-Plex h5ad (`cell_line ==
"K562"` and `perturbation == "control"`), same count QC, donor is the cell
line (one level) and batch is the plate (16 levels, stored as 15 centred
contrasts with the last plate dropped).

**Why not the K562 GWPS pseudobulk.** Its `X` is normalised and contains
negative values, so it cannot feed a count likelihood; the sci-Plex h5ad is
the raw-count source. The 2.5 GB h5ad is read column-wise through `h5py`, so
only the selected cells are materialised.

**Consequence.** The batch effect is exercised by K562 plates, not by Kang;
the Kang panel is the one used for the small recovery and PPC runs.

## 8. The PyO3 crate keeps the name `lppr-py`

**Decision.** Workspace member `crates/lppr-py`, Python package `lppr_dag`,
extension module `lppr_dag._core`.

**Why.** The project-wide task command is
`cargo test --workspace --exclude lppr-py`; keeping the package name
`lppr-py` makes that command meaningful while the Python-facing names follow
the LPPR-DAG repository.

**Consequence.** The crate name alone does not describe its contents; the
crate-level doc comment does.

## 9. The Python extension is optional

**Decision.** `pyproject.toml` sets `[tool.uv] package = false`; `uv run pytest`
does not build the Rust extension, and tests that need it use
`pytest.importorskip("lppr_dag._core")`.

**Why.** The Rust workspace is validated separately; the Python suite must
pass on any checkout without a compiled extension. `maturin develop` builds it
when the bindings are wanted.

**Consequence.** A green `uv run pytest` without `maturin develop` covers the
NumPyro reference only. The recorded run built the extension.

## 10. JAX runs in 64-bit mode in the Python tests

**Decision.** `tests/conftest.py` enables `jax_enable_x64`.

**Why.** The NumPyro reference is compared with the Rust kernel and the
NumPy implementation at `1e-10`; JAX defaults to 32-bit floats, which agree
only to about `1e-6`.

**Consequence.** MCMC is somewhat slower, but the validation is meaningful.

## 11. One dispersion parameter, and what a per-programme or per-gene one costs

**Decision.** A single negative-binomial concentration `phi` is shared by all
genes and programmes.

**Why.** The design writes `phi` without an index, and one scalar keeps the
geometry simple: `phi` is a global scale that does not compete with the
loadings.

**Consequence.** A scalar dispersion cannot represent gene-specific
overdispersion. In the recorded PPC runs the mean and variance checks of some
groups are rejected (see `docs/bayesian-workflow.md`), and the rejected checks
are exactly the ones sensitive to the variance-to-mean relation.

**What a wider dispersion would cost.** A per-programme `phi_k` adds `k`
coordinates to the NUTS target (cheap, `k = 3` here) but only separates
programmes, not genes. A per-gene `phi_g` adds `g` coordinates (32 in the panel,
8,248 on the full data) and a digamma term per observation to the gradient;
each `phi_g` is identified only from the within-gene variance, so the posterior
gains `g` funnel-like directions that need non-centred parameterisation to mix.
The statistically natural choice is per-gene; the cheapest useful step is
per-programme. The alternative in `docs/dag.md` section 7 - a Poisson
likelihood with a cell-level random effect - moves the overdispersion into the
latent scale instead and is a larger model change.

## Geometry experiments (E1): options, not forks

The E1 exploration compares geometry and prior variants of the baseline model.
The choices below keep the comparison honest and the model of record intact.
The results are in `experiments/e1-geometry/report.md`.

## 12. One option struct, defaulting to the model of record

**Decision.** `BaselineOptions` carries the experimental switches
(`MeanLink`, `Dispersion`, `fixed_u`, `phi_programme_sd`);
`BaselineModel::new` uses `BaselineOptions::default()` and
`new_with_options` takes them explicitly. The default value is bit-identical
to the previous model (a test pins `new` and `new_with_options(default)` at
the same `logp`).

**Why.** A branch per hypothesis would fork the density and the gradient into
copies that drift; one parameterised implementation keeps every variant on the
same gauge-fixed coordinates and lets the finite-difference test cover all of
them.

**Consequence.** The unconstrained vector changes shape with the options
(`u` disappears when `U` is fixed, `phi_prog` appears for per-programme
dispersion); the layout struct is the single place that knows the offsets, and
`sample_prior` reads them instead of counting blocks by hand.

## 13. Softplus-normalised link as the stand-in for the linear-normalised mean

**Context.** H1 asks for the softmax link against a "linear-normalised mean".

**Decision.** The alternative is `m0 = softplus(v) / sum softplus(v)`, not the
literal `m0 = relu(v) / sum relu(v)`.

**Why.** The literal linear normalisation is not differentiable at zero, and
whenever a component reaches zero the Dirichlet concentration is zero, so the
usage density is exactly `-inf` on the boundary: the posterior is singular and
NUTS cannot even validate an initial position. Softplus has the same "linear
normalisation" character (it normalises a positive transform of `v` rather
than exponentiating) but is smooth and strictly positive, so the hypothesis is
actually testable. Its tail is the real geometric difference: softmax
saturates (the gradient vanishes as `v` grows), softplus stays linear.

**Consequence.** The comparison tests the tail behaviour of the mean link,
not the boundary pathology of the relu version - and the boundary pathology is
recorded in the report as the reason the literal variant was not run.

## 14. Per-programme dispersion is a usage-weighted mixture

**Decision.** With `Dispersion::PerProgramme`,
`phi_k = exp(log_phi + z_k)`, `sum_k z_k = 0`, `z_free ~ Normal(0, 0.5^2)`,
and the concentration of cell `c` is `phi_eff[c] = sum_k U[c,k] phi_k`.

**Why.** A programme is a distribution over genes, so the natural reading of
"a dispersion per programme" is that a cell's dispersion is the mixture of the
programme dispersions with the cell's usage as the weights. It keeps `phi_eff`
a single positive number per cell (the negative binomial takes one
concentration per observation), reduces to the scalar when all `phi_k` are
equal, and costs only `k - 1 = 2` coordinates. Alternatives (per-gene `phi_g`,
or H0-responsibility weights) are recorded in the report.

**Consequence.** `phi_eff` depends on `U`, so the gradient of `phi_k` chains
back into the usage block, and the sampler reports `phi_programme` per draw
(all equal to `phi` for the scalar model) so the PPC can rebuild the
per-observation concentration.

## 15. Fixed U keeps the Dirichlet usage prior

**Decision.** `fixed_u` removes the usage block from the sampled coordinates
but keeps `U[c,:] ~ Dirichlet(alpha0 * m0[c,:])` in the target. The value is
taken from the per-cell NNLS projection of the counts onto the posterior-mean
H0 of a pilot baseline run, floored at `1e-8` and renormalised.

**Why.** Dropping the prior would silently change the model more than "U is
not sampled" (gamma would lose the only path by which it enters, and the
target would no longer be the marginal of the baseline at fixed U). Keeping it
makes the variant exactly "the baseline posterior conditioned on U = u_hat".
The floor is needed because the Dirichlet density is `-inf` on the simplex
boundary and NNLS returns exact zeros.

**Consequence.** Gamma in this variant is informed by the usage prior only,
which is precisely the fit-versus-calibration trade-off the hypothesis asks
about.

## 16. Variants are cross-checked against the NumPy reference, not NumPyro

**Decision.** `reference.reference_logp` gains the same keyword options
(`link`, `dispersion`, `fixed_u`, `phi_programme_sd`) and
`tests/test_geometry.py` compares the Rust density with it at random points;
the NumPyro model in `reference.numpyro_model` stays the model of record.

**Why.** The NumPy implementation is the independent second implementation
that catches a wrong density; mirroring every experimental switch into the
NumPyro transcription as well would double the work for variants that are not
candidates for the model of record. The Rust finite-difference tests cover
the gradients of every variant.

**Consequence.** A variant promoted to the model of record must also be added
to `numpyro_model` and re-pass the workflow gate.

Non-obvious choices in the E3 novel-programme experiments
(`experiments/e3-novel/`), with the reason and the consequence.

## 1. Real data is read read-only from the sibling worktrees

**Context.** The Kang raw files live in `feat/baseline-programmes/data` and
the annotation matrix in `feat/annotation-priors/data`; both directories are
git-ignored and the brief forbids modifying other worktrees.

**Decision.** `h3_kang_isg.py` takes the two paths as arguments and reads
them in place. Nothing is copied and nothing is written outside this
worktree.

**Why.** Copying multi-gigabyte data would duplicate it and could drift from
the worktree that owns it; reading is not modifying.

**Consequence.** H3 is reproducible only where those worktrees exist; the
report records the exact paths and the experiment stays out of the data
dependency of the package.

**Remediation (2026-12-13).** The absolute defaults were removed. Both
scripts resolve their roots through `LPPR_DATA_RAW` / `LPPR_ANNOTATIONS`
(`src/lppr_dag/paths.py`, documented in the README), and the shared
interaction runner takes the LPPR source tree from `LPPR_SRC` instead of a
`PYTHONPATH` into that repository. Reading another worktree is still
possible, but only by explicitly pointing an environment variable at it.

## 2. The triangular pin is a diagnostic, not a gauge

**Context.** H2 asks whether multi-programme recovery improves after a
triangular rotation pinning of `(dH, V)`.

**Decision.** Keep `triangular_pin` as a post-hoc diagnostic that rotates the
pivot block to lower triangular form (positive diagonal) while preserving
`V dH`, and report the negative usage fraction next to the row correlations.

**Why.** A gauge fixing must not depend on the starting representative.
Post-hoc triangularisation does: pinning two rotation-equivalent solutions
gives different rows, and the pinned `V` need not stay on the simplex.

**Consequence.** The recorded result is negative - cross-restart agreement
*falls* after pinning (0.90 -> 0.57 hard, 0.99 -> 0.43 clean) and 28-42% of the
pinned usage is negative. A triangular constraint that actually identifies
the rows has to be part of the parameterisation during estimation.

## 3. H3 records every arm, including the refused one

**Context.** The constrained kernel cannot be initialised on a dense real
`H0` with `L = 2` (the mean-positivity requirement on the projected start).
At `L = 1` the failure has a clean explanation (`V > 0` forces `dH >= 0`,
impossible against a dense positive `H0`), but H3 uses two programmes and
that sign argument does not apply; H4's feasibility check also refuses at
`L = 2`.

**Decision.** Run three feasible arms (H0-only projection, sequential NMF,
unconstrained kernel) and wrap the constrained arm in a `try` that records
`{"status": "infeasible", "error": ...}` in `results.json`.  Record the
feasibility check for both `L = 1` and `L = 2` instead of attributing the
refusal to the single-programme case.

**Why.** The brief requires every experiment including negatives; silently
dropping the arm would hide the central real-data limitation of the model,
and an incorrect causal explanation is worse than no explanation.

**Consequence.** The verdict separates "no added value for ISG discovery"
(all feasible arms tie at AUROC 0.753) from "the constrained model does not
run on dense H0 at the programme counts tested".

## 4. Gradient checks start from a feasible state and fail on NaN

**Context.** The first H4 gradient check built an infeasible state: `logp`
was `-inf`, every gradient entry was zero and every finite difference was
NaN.  `max(worst, nan)` silently returned the previous worst, so the record
claimed an exact gradient.

**Decision.** Build the checked state from a simulated feasible one, require
`logp` to be finite, and raise on any non-finite finite difference before
taking the maximum.

**Why.** A numerical check that cannot fail is worse than no check.

**Consequence.** H4 reports a real maximum relative error (`1.5e-8`) and a
test in `tests/test_model.py` pins the feasible-state finite-difference
agreement at the library level.
## 12. Hard spike-and-slab mask on H0, not a wider smooth prior

**Context.** H1 asks whether sparsity placed directly on the loading matrix
`H0` - rather than only on its residual `eps0` - improves recovery and
interpretability.

**Decision.** A binary mask `z[k,g]` enters the column softmax:
`H0[k,g] = z[k,g] exp(eta[k,g]) / sum_j z[j,g] exp(eta[j,g])`. Excluded entries
are exact zeros, the likelihood gradient of their logits is zero, and the mask
carries a Bernoulli prior. The mask is fixed inside a NUTS run and updated
between runs by hard EM on the posterior odds
`pi/(1-pi) * N(H0; slab) / N(H0; spike)`, with a repair that keeps every
programme and every gene non-empty.

**Why.** A point mass reports "this entry is absent", which is the
interpretability claim under test; a smooth spike only shrinks and never
excludes. Keeping the mask out of the NUTS state avoids a discontinuous target.

**Consequence.** The posterior is conditional on the mask (a hard-EM
approximation, not a full posterior over `z`), so the experiment compares
masked and dense fits as two approximations, and the mask itself is recorded.
The all-included mask reproduces the dense model up to the Bernoulli constant.

## 13. Latent cell type as a finite Dirichlet mixture with a uniform weight

**Context.** H4 asks whether treating the cell type as latent changes the
identifiability of `gamma`.

**Decision.** With an unobserved type the usage prior is
`U[c] ~ sum_t pi_t Dirichlet(alpha0 * softmax(mu0 + gamma[:,t]))` with
`pi_t = 1/t` fixed. Responsibilities are updated in an E-step and `mu0`,
`gamma` in a gradient M-step; `r` one-hot gives the observed-label model
exactly. `gamma` is scored after double-centring and component matching.

**Why.** The uniform weight is symmetric like the observed design, and a
learned `pi` would add another label-switching direction without adding
information. The M-step is the same code for both models, so a difference in
recovery is attributable to the labels, not to the optimiser.

**Consequence.** The mixture is identified only up to a permutation of the
components (a `t!` gauge), and a component with no cells collapses; the
experiment reports ARI and matched `gamma` cosine rather than raw labels.

## Identifiability theory (IT): propositions and numerical confirmation

The theory is in `docs/identifiability-theory.md`; the numerical module is
`src/lppr_dag/identifiability_theory.py` with tests in
`tests/test_identifiability_theory.py`.

## 1. Three identifiability levels, not one verdict

**Context.** "Is this parameter identifiable?" has different answers for
the likelihood, for the prior-fixed model and for the posterior, and the
same parameter can be non-identified at one level and identified at the
next.

**Decision.** Every proposition states one of three levels: likelihood
invariance, prior/constraint breaking, or exact posterior invariance. The
document defines "identifiable up to a group" and the local (Jacobian)
version separately.

**Why.** The structural shift `gamma/mu0/delta` is a flat likelihood
direction but the zero-centred priors make the posterior proper; reporting
only "not identifiable" would wrongly suggest that the fit is meaningless.
Conversely `tau_d` is prior-only, which is a different statement from a
flat direction of the likelihood.

**Consequence.** The practical table reports, for each parameter, the claim
that survives at each level and the minimal constraint.

## 2. Jacobian null space of the expected-data map, with a relative residual

**Decision.** Confirm each invariance numerically by differentiating the
expected-data map at a point, taking the SVD, and measuring
`||J v|| / (||J|| ||v||)`; a direction counts as invariant below `1e-8`
(finite differences give about `1e-11`).

**Why.** The SVD gives the exact null dimension without assuming which
symmetries exist, and the relative residual is scale-free, so it works for
loadings, probabilities and log-scales alike.

**Consequence.** The module reports both the predicted directions (checked
to be null) and the null dimension (checked against the group count), so a
missing or an extra symmetry fails a test.

## 3. Exact gauge versus first-order flat directions

**Context.** The orthogonality section `dH H0^T = 0` has an exact
stabiliser of dimension `k^2 + l^2`, but the tangent of the constrained
manifold meets the gauge orbit in `m^2 - kl` dimensions.

**Decision.** Report both numbers, and distinguish them in the proof
sketch. The extra `kl` directions are called flat directions, not
invariances.

**Why.** A rank-based analysis (and any optimiser) sees the first-order
count, while a claim about the model's symmetry must use the exact count.
Conflating them would overstate what orthogonality removes.

**Consequence.** Orthogonality removes exactly `2kl` exact rotation
directions, leaves `k^2 + l^2`, and leaves `m^2 - kl` first-order flat
directions; the canonical pin fixes all of them.

## 4. Canonical pins as the gauge representative

**Decision.** Fix the rotation gauge by `H[:, :m] = [I_k 0; 0 I_l]` (all
`m^2` entries), and the structural gauge by `mu0 = 0` plus one `gamma` and
one `delta` anchor per programme and component.

**Why.** The pin is compatible with orthogonality (the two blocks occupy
disjoint pivot genes) and turns the orbit into a single representative, so
the constrained rank can be asserted exactly.

**Consequence.** The pinned rank is the full parameter count in the
numerical instances; a redundant anchor set when there is more than one
component is harmless because the rank check is the assertion, not the
number of pin rows.

## 5. `W = [U V]` is rank deficient by construction

**Context.** `U` and `V` are separate compositions, so
`W (1_k, -1_l) = 0` always.

**Decision.** Document this as a remark, use `G = m` in the clean rotation
instance, and check the extra directions in a `G > m` instance: they are
`dH = z q^T` (the differential of the full `H`, whose `H0` part is
`z[:k] q^T` and whose `dH` part is `z[k:] q^T`) with `dW = 0`, `z in ker W`
and `q not in row(H)`.

**Why.** It would otherwise look like a numerical bug (null `26` instead of
`25`) and it is a real point-dependent non-identifiability of the
factorisation.

**Consequence.** The rotation proposition is stated for `W`, `H` of full
rank and the remark covers the compositional case: the null space is
`m^2 + (G - m)` when `G > m`.

## 6. Concentration versus dispersion: weakly identified, pin one

**Decision.** State that `(alpha0, phi)` are completely unidentified from
the mean, generically identified from the second moment, and numerically
collinear in the limit of large `alpha0`; recommend pinning one.

**Why.** Both are variance parameters of different layers, so with only one
overdispersion summary they trade off; the singular-value ratio at
`alpha = 1e8` is `4e-9`, and pinning `alpha` restores rank two.

**Consequence.** Neither is reported as a data-identified quantity without
naming the second-moment statistic that separates them.

## 7. The shift anchor set is a gauge only after a rank check

**Context.** The first version of the structural-shift experiment pinned
`mu0 = 0` plus one `gamma` and one `delta` entry per programme. For the
`k = 3`, `T = 2`, connected instance this is 9 rows against a 9-dimensional
null space, but the augmented rank is 13 of 15: the softmax kernel is shared
across programmes and two of its directions survive. The test could not see
it because the pin set had grown to every coordinate, so `[J; I]` was
trivially full rank.

**Decision.** Pin one programme completely (`d` rows) and require every
other programme's parameter column to be orthogonal to the design null
space (`1 + c` rows each), for `d + (1 + c)(k - 1) = r + k(1 + c)` rows.
Report the naive rank next to the corrected one so the test fails if the
naive set is used.

**Why.** Pinning a programme fully forces the shared softmax kernel to zero
(applying `A` to that zero column returns `a`), and `N^T N` is invertible,
so the set is provably full rank on the null space. Testing only
`rank([J; pin]) == p` is vacuous when `pin` is the identity; asserting the
naive rank is below `p` makes the test falsifiable.

**Consequence.** The corrected set reaches rank 15 for the connected
instance (naive 13) and for the disconnected one (naive 11); the headline
null count `r + k(1 + c)` is unchanged.

## Data provenance (remediation)

## 1. The Kang genes file has a header; dropping line 1 is correct

**Context.** A review suspected that `GSE96583_genes.txt.gz` might have no
header, in which case skipping its first line in `prepare_controls.py`,
`prepare_kang.py` and `h3_kang_isg.py` would shift every gene id by one
matrix row - a silent misalignment of all counts.

**Verified (2026-12-13).** The file starts with a header line `"x"` followed
by 32,738 `"<index>""ENSG..."` lines (SHA-256
`2311e9339507fc4f4cbaef99df62093251e48e1b6980d1860eaafc58591bec81`). The
untreated matrix has 35,635 rows but no nonzero count beyond row 32,695, so
the trailing rows that the parsers pad with empty ids are all zero and
cannot be misaligned. The LPPR parser that reads every line also skips the
header in effect, because `"x"` matches no Ensembl id. All parsers agree.

**Decision.** Keep the header skip. Do not re-investigate this as a
gene-id misalignment; a length mismatch alone is not evidence of one.

## Runtime hyperpriors and posterior-level sensitivity (issue 17)

Non-obvious choices of the hyperprior round, recorded with the reason and
the consequence. The sweep record is `docs/prior-sensitivity.json`.

## 1. Every hyperprior is a runtime value of the target

**Context.** The prior constants are what workflow step 7 has to move, but
the structural NUTS target built its `StructuralPrior` inside
`StructuralModel::new` from Python, so the binding could not change it.

**Decision.** Every hyperprior of both targets is a keyword of the runtime
prior struct and of the PyO3 surface, with its meaning and default
documented in the binding:

| model | name | meaning | default |
| --- | --- | --- | --- |
| baseline | `alpha0` | Dirichlet concentration of `U` | 1.0 |
| baseline | `eps0_pi`, `eps0_spike`, `eps0_slab` | spike-and-slab mixture on `eps0` | 0.1, 0.05, 0.5 |
| baseline | `annotation_sd` (`tau_a`) | slab sd of the annotation weights `psi0` | 1.0 |
| baseline | `mu0_sd`, `gamma_sd`, `zeta_sd`, `phi0_sd` | Normal prior sds of the usage effects | 1.0 |
| baseline | `log_phi_mean`, `log_phi_sd` | Normal prior on `log phi` | ln 2, 1.0 |
| baseline | `h0_pi`, `h0_spike`, `h0_slab` | hard-`H0` mask prior | 0.5, 0.01, 0.25 |
| baseline | `phi_programme_sd` | per-programme dispersion contrasts | 0.5 |
| structural | `tau_mu0` | sd of `mu0` | 1.0 |
| structural | `tau_gamma` | sd of the marker-anchored `gamma` | 0.5 |
| structural | `tau_zeta` | sd of the batch effects `zeta` | 0.5 |
| structural | `tau_d_scale` (`tau_delta`) | half-Normal scale of the donor scale `tau_d` | 0.5 |
| structural | `log_alpha0_mean`, `log_alpha0_sd` | Normal prior on `log alpha0` | ln 20, 1.0 |

The novel-programme model's `NovelPriors` were already constructor
arguments of its PyO3 class and are unchanged.

**Why.** A sensitivity cell is only interpretable if exactly one constant
moves; a typo that silently keeps the default would produce a table row that
measures nothing.

**Consequence.** The structural prior dictionary is strict - an unknown name
raises - and `structural_prior_defaults()` resolves and validates a partial
dictionary, so the Python wrapper validates once at construction and every
native call gets the full prior.

## 2. `tau_a` is the annotation slab, owned by the annotation term

**Context.** The issue names `tau_a` without defining it. In `docs/dag.md`
`psi[k, a]` indexes annotation weights by `a`, so `tau_a` is the slab sd of
`psi0`. That scale already lived on `DenseAnnotation` (it owns the `psi0`
log density), but the prior draw and the NumPy/NumPyro reference hard-coded
1.0.

**Decision.** Keep the scale on the annotation term rather than copying it
into `BaselinePrior`, surface it through `AnnotationTerm::prior_sd`, and add
`annotation_sd` to the Python `Prior`. `tau_a` is the `annotation_sd`
keyword.

**Why.** Moving it into `BaselinePrior` would need every `AnnotationTerm`
call to receive the prior struct; the term is the single owner of both the
density and its scale, and one owner cannot drift from itself.

**Consequence.** A prior draw, the Rust density, the NumPy reference and the
NumPyro transcription now use one `annotation_sd` value; before, three of
the four used 1.0.

## 3. Two truth modes, shared seeds, and what "same data" means

**Context.** A sensitivity cell can either keep the truth prior fixed or
move it with the inference prior. The previous `alpha0` round showed that
matched cells conflate the two and that only fixed-truth cells answer "does
moving the inference prior alone change the calibration".

**Decision.** Run both. `fixed` draws every truth from the model of record,
so all cells of a sweep see the same simulated data (seed
`1000 * seed + simulation` is shared) and a moved metric is attributable to
the inference prior; it is a robustness measure, not a proper SBC. `matched`
moves the truth prior with the inference prior and is a proper SBC at each
value. The grid is `alpha0` 1/4/10, `tau_a` 0.5/1/2, `eps0_slab`
0.25/0.5/1 and `tau_delta` 0.25/0.5/1, each containing the default.

**Why.** Reporting only matched rows would repeat the withdrawn claim that
`alpha0` is a fix; reporting only fixed rows would not be an SBC.

**Consequence.** The structural donor scale has one dataset per cell in
matched mode (the data depend on the truth prior), which the table notes;
the fixed rows are the refits of the same data.

## 4. Metrics and their power

**Decision.** Per cell, record the number of coordinates rejected by the
chi-square rank-uniformity test at `p < 0.01`, the rejections and the median
p-value per block, the mean central-interval coverage at 50/80/95%, and the
medians of the key posterior summaries (maximum usage, `|psi0|`, `|eps0|`,
`tau_d`, `alpha0`).

**Why.** A single number hides which block moved: the calibration round's
miscalibration is block-structured (dome-shaped H0/U/gamma/phi0, U-shaped
eps0). The median p-value is reported next to the count because a count is
power-limited: the eps0 U-shape has p ~ 1e-8 with 400 simulations but p ~ 0.08
with 100, so a zero count at 100 does not mean calibrated, while a tiny
median p still shows the direction.

**Consequence.** The sweep uses 100 simulations per cell: the rank test has
power at `p < 0.01` for large deviations but less than the 400-simulation
main run, so a count is read as a direction and the existing
400-simulation `alpha0` rows in `docs/calibration.json` remain the powered
record for that hyperprior.
Non-obvious choices in the `eps0` re-parameterisation (calibration round),
each with the reason and the consequence.

## 1. The prior family is an option on the same model, not a fork

**Context.** The 2026-12-13 calibration rejected all eight free `eps0`
coordinates (95% coverage 0.760, U-shaped rank histograms) under the
two-Gaussian spike-and-slab. Issue 16 asks for NUTS-friendly equivalents -
regularised horseshoe first, marginalised indicator as the alternative -
while keeping the existing prior selectable.

**Decision.** `BaselineOptions::eps0_prior` selects `SpikeSlab` (the
default and model of record), `RegularisedHorseshoe` or
`MarginalisedIndicator`. The auxiliary shrinkage coordinates of the
hierarchical families are appended to the unconstrained vector between
`eps0` and `log_phi`; the constrained parameters do not depend on them, so
`BaselineParams` and every reported quantity keep their shape.
`sample_prior_theta` returns the full unconstrained draw so a calibration
worker can simulate from it while `sample_prior` keeps returning the
constrained parameters.

**Why.** One implementation on one gauge-fixed state means the comparison
changes the prior family only, and the same sampler, SBC packing and
finite-difference test cover every variant. `docs/decisions.md` section 12
of the geometry experiments already established the options-not-forks
pattern.

**Consequence.** A variant that adds coordinates changes `BaselineModel::dim`
but not the block names of the calibration record; the auxiliary scales are
not part of the constrained draw and are therefore not ranked.

## 2. The horseshoe lives on the free block; the expanded-block placement was rejected

**Context.** `eps0` is gauge-fixed by the zero-sum expansion
`eps0[k-1] = -sum_{j<k-1} eps0[j]`. The spike-and-slab is evaluated on the
expanded `k x g` matrix. The first horseshoe implementation did the same.

**Decision.** The regularised horseshoe
`beta_i | lambda_i, tau ~ N(0, tau^2 lambda_tilde_i^2)`,
`lambda_tilde_i^2 = c^2 lambda_i^2 / (c^2 + tau^2 lambda_i^2)`,
`lambda_i ~ HalfCauchy(0, 1)`, `tau ~ HalfCauchy(0, tau0)`, with `c^2` fixed
(`eps0_slab_cap`), is placed on the identified free block `(k-1) x g` and
sampled **non-centred**: the state carries `z_i ~ N(0, 1)` and
`eps0_i = tau lambda_tilde_i z_i`, while `log lambda_i` and `log tau` are the
auxiliary coordinates (Jacobians included). The spike-and-slab and the
marginalised indicator stay on the expanded matrix, the model of record's
convention.

**Why.** On the expanded zero-sum matrix each gene contrast receives two
independent shrinkage factors (`beta` and `-beta` have separate `lambda`),
so the prior is the square of a horseshoe at zero. The prior-predictive draw
is a *projection* of an unconstrained draw, which is not the prior
restricted to the zero-sum subspace for a non-Gaussian family, so the SBC
truth and the inference prior disagree as well. Measured on the full round,
the expanded-block horseshoe rejected 40/40 coordinates with `eps0` 95%
coverage 0.002. The free-block version still had a funnel: sampled directly
in `eps0`, it produced 41,566 divergences over 400 simulations (every
simulation diverging). The non-centred state removes that funnel - the
prior on `z` is standard normal and the likelihood gradient chains through
`d eps0 / dz = tau lambda_tilde`.

**Consequence.** The horseshoe's `eps0` coordinates are latent `z`, not the
residuals themselves; `BaselineModel::constrain` applies the horseshoe
transform, so every reported `eps0` is the model quantity. The comparison
across families is still on the same likelihood and gauge; the block
placement and parameterisation are part of each family's definition and are
documented.

## 3. The marginalised indicator infers its slab scale

**Decision.** The second variant keeps the two-Gaussian mixture but puts
`log slab ~ Normal(log eps0_slab, eps0_slab_sd)` in the state instead of
fixing the slab, and keeps the indicator marginalised.

**Why.** The recorded `eps0` U-shape says the posterior is narrower than the
truth distribution. A fixed slab can be no wider than 0.5 whatever the data
say; one global coordinate lets the data choose the width without adding a
per-coordinate funnel.

**Consequence.** The variant adds one unconstrained coordinate and its
gradient includes the posterior weight of the slab component times
`d log N(x; 0, slab^2) / d log slab`.

### Calibration outcome

Full round per variant: 400 SBC simulations and 100 coverage simulations on
the same design, seeds and sampler settings as the 2026-12-13 record. The raw
rank histograms are in `docs/calibration-eps0-<variant>.json`.

| Variant | Rejected (of 40) | eps0 rejected | eps0 median p | eps0 95% coverage | Divergences |
| --- | --- | --- | --- | --- | --- |
| `SpikeSlab` (default) | 30 | 8 / 8 | 7.5e-08 | 0.760 | 229 |
| `MarginalisedIndicator` | 14 | 7 / 8 | 8.4e-08 | 0.767 | 229 |
| `RegularisedHorseshoe` | 16 | 0 / 8 | 0.393 | 0.966 | 208 |

**Chosen variant: the regularised horseshoe (non-centred).** It is the only
family that fixes the `eps0` block: no coordinate is rejected, the 95%
coverage is 0.966 (inside the [0.85, 0.99] target) and the divergences stay at
the baseline level. The marginalised indicator lowers the total count the
most but leaves `eps0` at 7/8 with 0.767 coverage, so its gain is in `H0`,
`u_free` and `phi0`, not in the loading residuals. The horseshoe's overall
95% coverage is 0.977 (over-covering, driven by `u_free` at 0.999): the
`eps0` prior does not remove the `U`-`H0` ridge.

The default remains `SpikeSlab` in this branch. Promotion changes the model
of record, which per decision 16 of the geometry experiments also requires
the NumPyro transcription and a re-run of the seven-step gate; that is the
final-gate task (issue 20), and this record recommends the horseshoe for it.
