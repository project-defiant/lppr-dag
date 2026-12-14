# Usage

This page walks through the public API stage by stage. Every snippet is
runnable and was checked against the package; the examples share one small
synthetic data set so that the shapes line up between sections.

## A running example

```python
import numpy as np

rng = np.random.default_rng(0)
n, g, k, n_cell_type = 12, 8, 2, 2
h0_true = rng.dirichlet(np.ones(g), size=k)      # K x G loadings
usage = rng.dirichlet(np.ones(k), size=n)        # N x K compositions
cell_type = np.array([0] * 6 + [1] * 6)
donor = np.arange(n) % 2
pert = np.arange(n) % 3
size_factor = np.ones(n)
counts = rng.poisson(size_factor[:, None] * (usage @ h0_true)).astype(float)
```

`counts` is `n x g`, `size_factor` is `n`, `h0_true` is `k x g`, and the
labels are integer arrays of length `n`.

## Projection onto a frozen basis

Given baseline loadings `H0`, `project_onto_h0` solves a non-negative least
squares problem per cell and returns the positive part of the residual:

```python
from lppr_dag.residual import project_onto_h0, propagate_error

fit = project_onto_h0(counts, size_factor, h0_true)
print(fit.usage.shape, fit.residual.shape)        # (12, 2) (12, 8)
print(fit.clipped_fraction, fit.kkt_violation)

error = propagate_error(fit, h0_true, size_factor, noise_variance=1.0)
print(error.usage_se.shape, error.residual_sd.shape)
```

Signatures:

- `project_onto_h0(counts, size_factor, h0) -> ResidualFit`
- `propagate_error(fit, h0, size_factor, noise_variance) -> ErrorPropagation`

`ResidualFit` carries `usage` (`C x K`), `fitted` (`C x G`),
`raw_residual`, the clipped `residual`, `clipped_fraction` and
`kkt_violation`. `ErrorPropagation` carries the `usage_se` and `residual_sd`
of the unclipped residual, so a caller can judge whether the projection is
trustworthy before fitting novel programmes.

## Baseline model

`lppr_dag.BaselineModel` is the Rust core exposed to Python. It takes the
count matrix, size factors, donor and cell-type labels, the number of cell
types and the number of programmes `k`:

```python
from lppr_dag import BaselineModel

model = BaselineModel(counts, size_factor, donor, cell_type, n_cell_type, k)
draws = model.sample(draws=20, warmup=20, seed=0, maxdepth=4)
nd = draws["h0"].shape[0]
h0_post = draws["h0"].reshape(nd, k, g).mean(axis=0)
u_post = draws["u"].reshape(nd, n, k).mean(axis=0)
print(h0_post.shape, u_post.shape)                # (2, 8) (12, 2)
```

`sample(draws=500, warmup=500, seed=0, maxdepth=8, target_accept=0.8)` runs
NUTS and returns a dict of arrays: `h0`, `u`, `gamma`, `zeta`, `mu0`, `phi0`,
`psi0`, `eps0`, `phi`, `phi_programme`, `diverging`, `divergences`,
`step_size`. The first dimension is the draw; the parameter dimensions are
flattened, hence the reshapes.

Optional keyword arguments include `batch` (`n x q`), `annotations`
(`g x a`), `annotation_sd`, the prior scales (`alpha0`, `eps0_pi`,
`eps0_spike`, `eps0_slab`, ...), `link="softmax"` or `"softplus"`,
`dispersion="scalar"` or `"per-programme"`, and `fixed_u`.

### Annotation prior

Passing an annotation matrix `A` (`g x a`) adds the annotation prior on the
programme loadings. The posterior inclusion probability of every loading is
available from `h0_inclusion_probabilities`:

```python
A = np.zeros((g, 2))
A[:4, 0] = 1.0
A[4:, 1] = 1.0
model = BaselineModel(
    counts, size_factor, donor, cell_type, n_cell_type, k,
    annotations=A, annotation_sd=1.0,
)
pip = np.asarray(model.h0_inclusion_probabilities(h0_post)).reshape(k, g)
print(pip.round(2))
```

The per-term enrichment readout is `lppr_dag.prior.enrichment_readout`:

```python
from lppr_dag.prior import TermInfo, enrichment_readout

terms = [
    TermInfo(term_id="R-HSA-0001", name="Example pathway", source="Reactome"),
    TermInfo(term_id="GO:0000001", name="Example term", source="GO"),
]
result = enrichment_readout(
    y=np.log(h0_post[0] + 1e-6), X=A, terms=terms,
    n_iter=500, burn=250, seed=0,
)
print(result.n_draws, result.n_screened)
print([(t.term_id, round(t.pip, 2)) for t in result.terms])
```

`enrichment_readout(y, X, terms, *, guard_mask=None, pi=0.05,
slab_scale=None, n_iter=4000, burn=2000, seed=0, max_terms=300,
sigma2_shape=1.0) -> EnrichmentResult` fits the spike-and-slab prior for one
programme (`y` is its `g` log loadings, `X` the `g x a` annotation matrix).
The result exposes `terms`, `guard_terms`, `n_draws`, `seed`, `n_screened`
and `by_id()`; each `EnrichmentTerm` has `pip`, `median`, `lower`, `upper`
and an `enriched` property.

### NumPyro reference

Without the Rust extension the same baseline model is available as a
NumPyro model. `ControlData` holds the inputs and `run_mcmc` returns the
NumPyro `MCMC` object:

```python
from lppr_dag.reference import ControlData, Prior, run_mcmc

data = ControlData(
    counts=counts, size_factors=size_factor, cell_type=cell_type,
    n_cell_type=n_cell_type, k=k, donor=donor, annotations=A,
)
mcmc = run_mcmc(data, Prior(), num_warmup=50, num_samples=50, seed=0)
print(sorted(mcmc.get_samples()))
```

## Novel programmes

The novel stage works on the residual of perturbed cells. For a controlled
example, start from two loading matrices with disjoint support (so the novel
programmes are orthogonal to the baseline by construction) and simulate:

```python
from lppr_dag.model import NovelPriors
from lppr_dag.simulate import simulate_novel

h0_novel = np.zeros((2, g))
h0_novel[0, :2] = [1.0, 0.8]
h0_novel[1, 2:4] = [0.9, 1.0]
d_h_true = np.zeros((1, g))
d_h_true[0, 4:] = [1.0, 0.6, 0.4, 0.8]          # disjoint support: dH H0^T = 0

rng = np.random.default_rng(2)
simulated = simulate_novel(
    rng, h0=h0_novel, d_h=d_h_true, n_cells=n, n_treated=6, n_types=2,
    phi=10.0, priors=NovelPriors(),
)
print(simulated.residual.shape, simulated.d_h.shape)
```

`simulate_novel(rng, *, h0, d_h, n_cells, n_treated, n_types, phi,
priors=None) -> SimulatedNovel` returns the residual counts, the size
factors, the treated mask, the true loadings and usage, the dispersion and
the design labels.

Build the kernel with `model_from_arrays`, start from a feasible state and
fit by MAP:

```python
from lppr_dag.model import fit_map, initial_state_from_residual, model_from_arrays

n_novel, n_types = 1, simulated.n_types
novel = model_from_arrays(
    residual=simulated.residual, size_factor=simulated.size_factor,
    treated=simulated.treated, h0=simulated.h0, n_novel=n_novel,
    n_types=n_types, priors=simulated.priors,
)
rng = np.random.default_rng(3)
init = initial_state_from_residual(
    simulated.residual, simulated.treated, simulated.h0, n_novel,
    n_types, rng,
)
result = fit_map(
    novel, init, cell_type=simulated.cell_type,
    baseline_usage=simulated.baseline_usage,
    included=np.ones((n_novel, g), dtype=bool),
)
print(result.converged, round(result.logp, 2))
d_h = novel.d_h(result.state.a, result.included)
print(d_h.shape)                                 # (1, 8)
```

- `model_from_arrays(*, residual, size_factor, treated, h0, n_novel,
  n_types, priors) -> NovelModel`
- `initial_state_from_residual(residual, treated, h0, n_novel, n_types,
  rng, *, scale=0.1) -> State`
- `fit_map(model, init, cell_type, baseline_usage, included, config=None,
  *, update_inclusion=False, spike_scale=0.1, n_em=3) -> FitResult`

`NovelModel` also exposes `logp`, `logp_grad`, `d_h`, `inclusion_probabilities`
and `novelty_slab`. `FitResult` carries the fitted `state`, `logp`, `n_iter`,
`converged` and the final `included` mask.

The fast sequential baseline projects first and factorises the residual with
NMF:

```python
from lppr_dag.sequential import fit_sequential

treated = np.zeros(n, dtype=bool)
treated[:6] = True
sequential = fit_sequential(
    counts, size_factor, treated, h0_post, n_novel=2, seed=0
)
print(sequential.d_h.shape, sequential.v.shape, round(sequential.phi, 2))
```

`fit_sequential(counts, size_factor, treated, h0, n_novel, *, n_iter=300,
seed=0) -> SequentialFit` returns `d_h`, `v`, the `residual` and a
moment-based `phi`; `nmf(matrix, n_components, *, n_iter=300, seed=0,
tolerance=1e-9)` is the underlying Lee-Seung factorisation.

## Structural effects

`StructuralModel` regresses programme usage on perturbation, donor, cell
type and covariates, with a hierarchical donor effect and a marker-anchored
cell-type effect:

```python
from lppr_dag.structural import StructuralModel

structural = StructuralModel(
    y=usage, donor=donor, pert=pert, cell_type=cell_type,
    marker_mask=np.ones((k, n_cell_type), dtype=bool),
)
fit_struct = structural.map_fit(steps=200, learning_rate=0.05)
draws_struct = structural.sample(draws=20, warmup=20, seed=0)
report = structural.identifiability()
print(fit_struct["delta"].shape, report["rank"], report["n_components"])
print(draws_struct["delta"].shape)
```

Signatures:

- `StructuralModel(y, donor, pert, cell_type, marker_mask, covariates=None,
  n_donor=None, n_pert=None, n_cell_type=None)`
- `map_fit(init=None, steps=2000, learning_rate=0.05) -> dict`
- `sample(init=None, draws=100, warmup=100, seed=0, target_accept=0.8) -> dict`
- `identifiability() -> dict` with `n_cells`, `n_group_observed`,
  `n_cell_type_observed`, `n_columns`, `rank`, `n_components`,
  `null_dim_unanchored`, `null_dim_anchored` and `components`.

`y` rows must be strictly positive compositions, and `marker_mask[j, t]` is
true when programme `j` is a marker of cell type `t` (otherwise `gamma[j, t]`
is a structural zero). `zeros_params()`, `pack()`, `unpack()` and
`logp_grad()` expose the parameter dictionary and the unconstrained
coordinates.

## Trait linkage

LLPR stops at programme usage and its structural effects: the gene ->
programme -> trait step is not part of this distribution. A trait analysis
consumes the per-cell usage draws (`draws["u"]`) or the per-perturbation
effect matrix below, and links an external trait vector to them in the
analysis code:

```python
delta = fit_struct["delta"].reshape(structural.n_donor, structural.n_pert, k)
print(delta.shape)                               # (2, 3, 2)
```

What the package does provide at the programme level is the shared
low-rank interaction readout, which links the perturbed state along one
programme to the response of every other programme:

```python
from lppr_dag.shared_interactions import synergy_readout

rng = np.random.default_rng(3)
n_draws, r, n_pert = 200, 2, 3
draws_synergy = {
    "shared_lambda": rng.normal(size=(n_draws, k - 1, r)),
    "shared_scores": rng.normal(size=(n_draws, n_pert, r * (k - 1))),
}
readout = synergy_readout(draws_synergy, k=k)
print(readout["score_mean"].shape)                # (3,)
print(readout["top_pairs"][:2])
```

`synergy_readout(draws, k, level=0.95, n_top=10)` returns
`interaction_mean`/`_lo`/`_hi` (`m x k x k`), the Frobenius
`score_mean`/`_lo`/`_hi` per perturbation and the strongest
`top_pairs` as `(perturbation, source programme, outcome programme, mean)`.
`interaction_matrices(shared_lambda, shared_scores, k)` returns the raw
draws, and `paired_elpd(elpd_a, elpd_b)` and `select_rank(fold_elpd)` compare
models across folds.
