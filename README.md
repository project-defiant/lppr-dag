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

Documentation: <https://project-defiant.github.io/lppr-dag/> (source in
`docs-site/`, built with Zensical).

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
pip install llpr                 # from PyPI
uv sync
uv run pytest                     # NumPyro reference and workflow tests
uv run maturin develop --release   # optional: build the Rust extension
uv run pytest                     # adds the binding cross-checks
```

Control cells (git-ignored inputs and outputs):

```bash
scripts/fetch_controls.sh          # Kang + sci-Plex into $LPPR_DATA_RAW
uv run python scripts/prepare_controls.py
uv run python scripts/run_baseline_diagnostics.py --sbc-sims 3
```

`fetch_controls.sh --skip-sciplex` fetches only the Kang files (the h5ad is
~2.5 GB). `prepare_controls.py` verifies every input against
`config/control-checksums.sha256` before use, writes
`data/processed/{kang,k562}_controls.npz` and a hash record;
`run_baseline_diagnostics.py` writes `docs/bayesian-workflow.json`.

## Data roots

Raw data, the annotation matrix and the LPPR sampler can live outside this
checkout (a shared directory or a sibling worktree). They are resolved by
`src/lppr_dag/paths.py` from the environment instead of hardcoded paths:

| Variable | Meaning | Default |
| --- | --- | --- |
| `LPPR_DATA_RAW` | raw inputs: Kang PBMC, sci-Plex h5ad, Tahoe shards | `data/raw` |
| `LPPR_ANNOTATIONS` | directory holding `annotations.npz` | `data/annotations/processed` |
| `LPPR_SRC` | LPPR source tree that provides the shared-interaction sampler | none |

For example, to reuse the raw control-cell data fetched by another worktree:

```bash
LPPR_DATA_RAW=/path/to/shared/data/raw uv run python scripts/prepare_controls.py
```

## Releasing

`llpr` is published to PyPI by `.github/workflows/release.yml` using
[trusted publishing](https://docs.pypi.org/trusted-publishers/) (OIDC), so no
PyPI API token is stored in the repository.

### One-time PyPI setup

1. On PyPI, add a trusted publisher for `llpr` (a pending publisher is
   enough before the first upload).
2. Use these values:
   - owner: `project-defiant`
   - repository: `lppr-dag`
   - workflow: `release.yml`
   - environment: `pypi`
3. For TestPyPI, add the same publisher with the environment `testpypi`.

### Cutting a release

1. Bump the version in `pyproject.toml` **and** `Cargo.toml`
   (`[workspace.package] version`); `tests/test_version.py` fails when the
   runtime version and `pyproject.toml` disagree.
2. Add the release to `CHANGELOG.md`.
3. Commit, tag and push the tag:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

4. The tag triggers `release.yml`, which builds wheels for Linux, macOS and
   Windows plus the sdist and uploads them with
   `pypa/gh-action-pypi-publish`. Manually dispatching the workflow can publish
   the same artifacts to TestPyPI instead.

### Manual fallback

If the workflow is unavailable, build and check locally, then upload with a
PyPI API token:

```bash
maturin build --release
maturin sdist
uv pip install twine
python -m twine check target/wheels/*
MATURIN_PYPI_TOKEN=pypi-... maturin publish -u __token__
```
