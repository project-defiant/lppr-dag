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
