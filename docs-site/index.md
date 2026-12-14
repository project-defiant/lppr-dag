# LLPR

LLPR is the Python package for **LPPR-DAG**, a staged Bayesian model of
gene expression in terms of gene-expression programmes (GEPs) with an
explicit directed acyclic graph of the causal assumptions.

The model is staged so that each stage is a testable unit:

1. **Baseline** - learn baseline programme loadings `H0` and per-cell usage
   `U` from control cells, with a negative-binomial likelihood, a Dirichlet
   usage prior and a spike-and-slab prior on the loadings that can use
   Reactome/GO annotation as a structured prior.
2. **Novel** - model the residual of perturbed cells after projecting them
   onto `H0`, with orthogonal novel programmes `dH` and a novelty
   spike-and-slab.
3. **Structural** - regress programme usage on perturbation, donor, cell type
   and covariates with a hierarchical donor effect.
4. **Annotation** - read out per-programme enrichment of Reactome/GO terms
   with credible intervals and a confounding guard.

The numerical kernels (density, analytic gradient and NUTS) are written in
Rust and exposed through the optional extension `lppr_dag._core`; pure
Python/NumPyro reference implementations remain usable without it.

## Install

```bash
pip install llpr
```

See [Installation](installation.md) for building from source and GPU notes.

## Quickstart

```python
import numpy as np
from lppr_dag import BaselineModel

rng = np.random.default_rng(0)
n, g, k, n_cell_type = 12, 8, 2, 2
h0_true = rng.dirichlet(np.ones(g), size=k)
usage = rng.dirichlet(np.ones(k), size=n)
cell_type = np.array([0] * 6 + [1] * 6)
donor = np.arange(n) % 2
size_factors = np.ones(n)
counts = rng.poisson(size_factors[:, None] * (usage @ h0_true)).astype(float)

model = BaselineModel(counts, size_factors, donor, cell_type, n_cell_type, k)
draws = model.sample(draws=500, warmup=500, seed=0)
nd = draws["h0"].shape[0]
h0 = draws["h0"].reshape(nd, k, g)
u = draws["u"].reshape(nd, n, k)
```

`model.sample` runs NUTS in the Rust core and returns constrained posterior
draws (`h0`, `u`, `gamma`, `zeta`, `mu0`, `phi0`, `psi0`, `eps0`, `phi`,
`phi_programme`, `divergences`). When the extension is not built,
`lppr_dag.BaselineModel` is `None`; use the NumPyro reference model in
`lppr_dag.reference` instead.

## Where to go next

- [Usage](usage.md) - projections, the baseline and novel models, structural
  effects and trait linkage, each with a runnable example.
- [Installation](installation.md) - pip, source builds with `uv` and
  `maturin`, and GPU notes.
