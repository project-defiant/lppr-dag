# Decisions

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

