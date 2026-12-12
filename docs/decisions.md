# Decisions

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
