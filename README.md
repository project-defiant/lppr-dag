# LPPR-DAG

Full Bayesian data analysis of gene expression in terms of gene-expression
programmes (GEPs), with a directed acyclic graph that makes the causal
assumptions explicit.

Models baseline programmes from control cells, novel programmes from
perturbed cells, and the effects of perturbation, donor and cell type, with
Reactome (Open Targets) and GO annotations as structured priors.

Rust core (density/gradient, NUTS via nuts-rs) with Python bindings.
Reuses the data already prepared for the LPPR proof of concept.

Design: `docs/dag.md`.

## Annotation priors

- `docs/annotation.md` - sources, releases, matrix construction and coverage.
- `docs/decisions.md` - why the prior and guard are built the way they are.
- `config/annotation-sources.json` / `config/annotation-checksums.sha256` -
  pinned URLs and checksums.
- `scripts/fetch_annotations.sh` - download and verify the raw files into
  git-ignored `data/annotations/raw/`.
- `scripts/build_annotations.py` - build the sparse gene x term matrix `A`.
- `src/lppr_dag/prior.py` - spike-and-slab enrichment readout with credible
  intervals and the confounding guard.
- `crates/lppr-core` - Rust log density and gradient for `psi`.

## Tests

```bash
cargo test --workspace --exclude lppr-py
cargo clippy --workspace --exclude lppr-py --all-targets -- -D warnings
cargo fmt --all -- --check
## This worktree: novel programmes

Stage 2 models the residual of perturbed cells after the baseline
programmes have been projected out:

```text
R[c, g] ~ NegBinomial(s[c] * sum_l V[c, l] dH[l, g], phi)
dH H0^T = 0,   V[c, :] = 0 for unperturbed cells
```

- `crates/lppr-core/src/novel.rs` - joint density and analytic gradient,
  orthogonal parameterisation and novelty spike-and-slab.
- `crates/lppr-core/src/linalg.rs` - orthogonal complement of `H0`.
- `crates/lppr-py` - PyO3 bindings (built on demand by the tests).
- `src/lppr_dag/h0.py` - `H0.npy` + metadata interface.
- `src/lppr_dag/residual.py` - NNLS projection, residual and error
  propagation.
- `src/lppr_dag/model.py` - numpy wrapper and MAP fitting.
- `src/lppr_dag/sequential.py` - NMF-on-residual baseline.
- `src/lppr_dag/loo.py` - exact leave-one-out comparison.
- `src/lppr_dag/identifiability.py` - rotation symmetries.
- `src/lppr_dag/workflow.py` - prior predictive, PPC, prior sensitivity.

Details: `docs/novel-programmes.md`, decisions: `docs/decisions.md`,
workflow gate: `docs/workflow.md`.

## Checks

```bash
cargo test --workspace --exclude lppr-py
cargo clippy --workspace -- -D warnings
cargo fmt --check
uv run pytest
```
