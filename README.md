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

## Baseline programmes (`feat/baseline-programmes`)

Stage 1 learns the baseline programme loadings `H0` and their per-cell usage
`U` from control cells:

```
Y[c,g] ~ NegBinomial(s[c] * mu[c,g], phi),   mu[c,g] = sum_k U[c,k] H0[k,g]
U[c,:] ~ Dirichlet(alpha0 * softmax(mu0 + gamma[:,t[c]] + b[c].zeta))
log H0[k,g] = phi0_k + sum_a psi0[k,a] A[g,a] + eps0[k,g],   eps0 ~ spike-and-slab
sum_k H0[k,g] = 1  (column-L1 scale constraint)
```

`crates/dag-core` holds the density, the analytic gradient and the NUTS
sampler; `crates/lppr-py` exposes `BaselineModel` as `lppr_dag._core`;
`src/lppr_dag` holds the NumPyro reference, data loading and diagnostics.

## Layout

```
crates/dag-core     baseline model, likelihood, NUTS sampler
crates/lppr-py      PyO3 bindings, exposed as lppr_dag._core
src/lppr_dag        Python package: NumPyro reference, data, diagnostics, workflow
scripts             control-cell preparation and workflow runs
tests               pytest suite (Rust kernel is validated by cargo test)
config              frozen gene order
docs/decisions.md   non-obvious design decisions
docs/data-controls.md  control-cell sources, filters and hashes
docs/bayesian-workflow.md  the seven-step Bayesian workflow gate
```

## Quickstart

Rust:

```bash
cargo test --workspace --exclude lppr-py
cargo clippy --workspace --all-targets --exclude lppr-py -- -D warnings
cargo fmt --check
```

Python:

```bash
uv sync
uv run pytest                     # NumPyro reference and workflow tests
uv run maturin develop --release   # optional: build the Rust extension
uv run pytest                     # adds the binding cross-checks
```

Control cells (git-ignored inputs and outputs):

```bash
uv run python scripts/prepare_controls.py \
    --k562-h5ad /path/to/SrivatsanTrapnell2020_sciplex3.h5ad
uv run python scripts/run_baseline_diagnostics.py --sbc-sims 3
```

`prepare_controls.py` writes `data/processed/{kang,k562}_controls.npz` and a
hash record; `run_baseline_diagnostics.py` writes
`docs/bayesian-workflow.json`.
