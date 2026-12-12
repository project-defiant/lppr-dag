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
uv run pytest
```
