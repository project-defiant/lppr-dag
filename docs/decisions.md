# Decisions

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
so a gene can only load on a programme at the expense of the others.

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
