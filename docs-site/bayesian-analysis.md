# Bayesian analysis

This page records the Bayesian data analysis of the level-1 baseline
programme model: the model and its priors as implemented, the seven-step
workflow gate, the calibration round we actually ran, and a worked example
that reproduces the analysis with the package.

!!! warning "Verdict"
    The baseline model is **not calibrated**. The powered calibration round
    rejects 30 of the 40 ranked SBC parameters at `p < 0.01`, central-interval
    coverage at the nominal 50/80/95% levels is 0.536/0.814/0.930, four chains
    on the real panel record 469 divergences with R-hat/ESS failures in the
    ridge blocks, and all four posterior predictive blocks reject. The record
    and its numbers are in `docs/calibration.json` and
    `docs/bayesian-workflow.md`; the affected blocks are not presented as
    calibrated results.

## Model specification

The baseline stage (the level-1 model) is

$$
\begin{aligned}
Y_{cg} &\sim \mathrm{NegBinomial}\bigl(s_c\,\mu_{cg},\ \phi\bigr),\\
\mu_{cg} &= \sum_k U_{ck}\, H_{0,kg},\\
U_{c,:} &\sim \mathrm{Dirichlet}\bigl(\alpha_0\, \mathrm{softmax}(m_{c,:})\bigr),\\
m_{cj} &= \mu_{0j} + \gamma_{j,t_c} + b_c \cdot \zeta_{:,j},\\
\log H_{0,kg} &= \phi_{0k} + \sum_a \psi_{0,ka}\, A_{ga} + \epsilon_{0,kg},
\end{aligned}
$$

with `sum_k H0[k,g] = 1` for every gene (the column-L1 scale constraint)
and a spike-and-slab prior on `epsilon0`. The count mean is
`s * (U @ H0)`, the usage prior is a Dirichlet whose mean is a softmax of the
structured effects, and the loadings are sparse around an annotation-driven
mean. The structural stage adds the donor x perturbation effect
`delta_{d,p,j} ~ Normal(0, tau_d^2)` with `tau_d ~ HalfNormal(0.5)` to the
usage mean (see `docs/bayesian-workflow.md`); it is a separate stage and is
not part of the baseline sampler verified below. The calibration run uses
the design recorded in `docs/calibration.json`.

### Priors

The defaults are the ones in the code (`lppr_dag.reference.Prior` and the
`BaselineModel` signature in `crates/lppr-py/src/lib.rs`):

| Parameter | Prior (default) |
| --- | --- |
| `alpha0` | default 1.0 (the calibration run used 1.0) |
| `mu0`, `gamma`, `zeta`, `phi0` | `Normal(0, 1)` on the gauge-fixed (sum-zero / double-centred) coordinates |
| `eps0` | `(1 - pi) Normal(0, 0.05^2) + pi Normal(0, 0.5^2)`, `pi = 0.1` |
| `log_phi` | `Normal(log 2, 1)` |
| `H0` sparse prior (when a mask is used) | `pi = 0.5`, spike `0.01`, slab `0.25` |
| `phi_programme_sd` (per-programme dispersion) | `0.5` |

`alpha0` is a modelling choice, not a tuning knob: the calibration record
shows that tightening it helps only when the truth prior is tightened with
it, and against model-of-record truths a tighter inference prior makes
calibration worse (38 of 40 rejected at `alpha0 = 4` or `10`, against 30 at
`alpha0 = 1`).

## The seven-step gate

The gate is the one of Gelman et al. (*Bayesian Data Analysis*, 3rd ed.) and
the 2020 *Bayesian Workflow* paper, as listed in `lppr_dag.workflow.STEPS`.
A step that cannot be run is recorded as NOT RUN with its reason, never
silently skipped.

| Step | Outcome | Evidence |
| --- | --- | --- |
| Prior predictive | done | prior draws are valid simplices and the implied counts are finite (`crates/dag-core/tests/simulate.rs`, `docs/bayesian-workflow.json`) |
| Fake data | done | planted `H0` recovered by NUTS and by the NumPyro reference; `gamma` is weakly identified unless the usage prior is tight |
| SBC | **fail** | 400 simulations: 30 of 40 ranked parameters rejected at `p < 0.01` |
| PPC | **fail** | all four blocks reject at `p < 0.05` on the Kang panel |
| Diagnostics | **fail** | 4 chains x 600 draws: 469 divergences; R-hat/ESS fail for `U`, `u_free`, `gamma`, `mu0`, `phi0` |
| Exact LOO | partial | exact LOO only on the synthetic panel; PSIS-LOO on the Kang panel is diagnostic because of Pareto-k |
| Prior sensitivity | done | posterior-level sweep of `alpha0`, `tau_a`, the `eps0` slab and `tau_delta` (`docs/prior-sensitivity.json`) |

The calibration round was run with

```bash
uv run python scripts/run_calibration.py --only all \
    --sbc-sims 400 --coverage-sims 100 --chains 4 --draws 600 --warmup 1000
```

The SBC and coverage fits use the Rust NUTS sampler across worker processes;
CUDA JAX was not used (the recorded run had a CPU-only `jaxlib`), and for a
model of this size the GPU would not help. The 400 SBC fits complete in about
1.5 minutes on the CPU pool, and the four panel chains took 213-229 seconds
each (`docs/calibration.json`).

### SBC

400 simulations, truth from the model's own prior (`sample_prior`), NUTS
posterior with 4 chains x 300 draws after 500 warm-up on 12 cells, 8 genes,
2 programmes and 2 cell types. Programme labels are matched to the truth
before ranking (oriented SBC), and ranks are recorded for the 24
unconstrained coordinates and the 16 entries of `H0`. Each rank histogram
has 10 bins and is tested with a chi-square.

| Block | Parameters | Rejected `p < 0.01` | Expected | Median p | Shape |
| --- | --- | --- | --- | --- | --- |
| `H0` | 16 | 11 | 0.16 | 0.0066 | dome - too wide |
| `u_free` | 12 | 9 | 0.12 | 0.0043 | dome - too wide |
| `gamma` | 1 | 1 | 0.01 | 0.0019 | dome - too wide |
| `phi0` | 1 | 1 | 0.01 | 5.2e-5 | dome - too wide |
| `mu0` | 1 | 0 | 0.01 | 0.106 | flat |
| `eps0` | 8 | 8 | 0.08 | 7.5e-8 | U - too narrow |
| `log_phi` | 1 | 0 | 0.01 | 0.830 | flat |

The miscalibration is structured, not noise: `mu0` and `log_phi` are
consistent with uniform ranks, the `H0`/`u_free`/`gamma`/`phi0` histograms are
dome-shaped (credible intervals too wide) and every `eps0` coordinate is
U-shaped (intervals too narrow). The signature is the `U`-`H0` ridge:
because `U` and `H0` enter only through the product `U H0`, usage mass traded
between the blocks leaves the marginals inflated on the usage side and
squeezed on the loading side. Ties are broken uniformly at random with a
seeded generator, and the record shows 0 tied draws in every block, so the
`eps0` U-shape is not a tie-handling artefact.

### Interval coverage

A different held-out design: 15 cells, 10 genes, 3 programmes, 3 cell types,
2 batch covariates, 3 chains x 300 draws after 500 warm-up, 100 simulations
from the prior. Mean empirical coverage of central equal-tailed intervals:

| Block | n | 50% | 80% | 95% |
| --- | --- | --- | --- | --- |
| `H0` | 30 | 0.571 | 0.820 | 0.956 |
| `u_free` | 30 | 0.603 | 0.918 | 1.000 |
| `gamma` | 4 | 0.568 | 0.870 | 0.980 |
| `phi0` | 2 | 0.610 | 0.850 | 0.970 |
| `mu0` | 2 | 0.550 | 0.840 | 0.950 |
| `eps0` | 20 | 0.376 | 0.623 | 0.760 |
| `zeta` | 6 | 0.530 | 0.833 | 0.965 |
| `log_phi` | 1 | 0.440 | 0.840 | 0.930 |
| **mean** | | **0.536** | **0.814** | **0.930** |

The average 95% coverage (0.930) hides both directions: `eps0` covers only
0.760 and `u_free` covers 1.000. The nominal average is not evidence of
calibration.

### Diagnostics

Four independent chains on the prepared Kang control panel (128 cells, 32
genes, 3 programmes, 8 cell types, 8 donors), 600 draws each after 1,000
warm-up, `target_accept = 0.95`. Rank-normalised split R-hat is the maximum
of the bulk and folded versions; bulk ESS is on the rank-normalised draws and
tail ESS is the minimum of the lower and upper 5% indicator ESS. Every block
is canonicalised inside each draw by a label-invariant ordering, so label
switching alone cannot inflate R-hat.

| Block | Free / expanded | R-hat median / max | > 1.01 | Bulk ESS median / min | < 400 | Tail ESS median / min | < 400 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `H0` | 64 / 96 | 1.007 / 1.292 | 23 | 809 / 123 | 8 | 1,063 / 203 | 5 |
| `U` | 256 / 384 | 1.023 / 1.249 | 187 | 377 / 136 | 140 | 748 / 218 | 39 |
| `u_free` | 256 / 256 | 1.126 / 1.707 | 256 | 107 / 48 | 256 | 326 / 191 | 197 |
| `gamma` | 14 / 24 | 1.166 / 1.542 | 14 | 123 / 76 | 14 | 524 / 317 | 2 |
| `mu0` | 2 / 3 | 1.484 / 1.634 | 2 | 78 / 59 | 2 | 497 / 383 | 1 |
| `phi0` | 2 / 3 | 1.041 / 1.041 | 2 | 222 / 218 | 2 | 645 / 569 | 0 |
| `eps0` | 64 / 96 | 1.009 / 1.180 | 28 | 925 / 320 | 1 | 1,111 / 227 | 3 |
| `log_phi` | 1 / 1 | 1.006 / 1.006 | 0 | 1,916 / 1,916 | 0 | 1,452 / 1,452 | 0 |

There are 469 divergent transitions in 2,400 draws (78 / 100 / 62 / 229 in
the four chains), with step sizes 0.017-0.021. The R-hat < 1.01 and
ESS > 400 target is met by `log_phi`, is borderline for `H0` and `eps0`, and
fails throughout for `U`, `u_free`, `gamma`, `mu0` and `phi0` - the ridge
blocks. Convergence and calibration are different failures and both are
present: `mu0` has calibrated SBC ranks but R-hat 1.48, while `H0` mixes
acceptably but has miscalibrated SBC ranks.

### PPC per data block

Posterior predictive replicates from the same 2,400 draws. The per-cell count
composition is closed and ILR-transformed, and the mean and variance across
cells of each ILR coordinate are compared with the observed values; the zero
fraction is per gene and activity is the mean number of detected genes per
cell. Two-sided Bayesian p-values:

| Block | Statistics | Rejected at 0.05 | Median p | Min p |
| --- | --- | --- | --- | --- |
| Composition ILR mean | 31 | 3 | 0.565 | 0.0042 |
| Composition ILR dispersion | 31 | 8 | 0.182 | 0.0050 |
| Zero fraction | 32 | 6 | 0.332 | 0.0 |
| Activity | 1 | 1 | 0.0 | 0.0 |

All four blocks fail. The zero-fraction and activity rejections say the count
model puts the wrong mass at zero; the dispersion rejections are gene-specific
overdispersion that the scalar negative-binomial concentration cannot
represent; the mean rejections are fewer but present. These are model
misspecifications, not sampler failures, and they survive the ridge.

### Exact LOO

| Data | Method | ELPD | Pareto-k |
| --- | --- | --- | --- |
| synthetic (12 cells, 8 genes) | exact LOO (12 refits) | -95.12 | - |
| synthetic | PSIS-LOO | -95.24 | max 0.56, none above 0.7 |
| Kang panel (128 cells, 32 genes) | PSIS-LOO | -8012.8 (SE 312) | 29 of 128 above 0.7, max 1.12 |

On the synthetic data PSIS-LOO agrees with the exact value to 0.12 (well
inside the 5.7 SE), which validates the proxy. On the Kang panel the Pareto-k
diagnostics flag 29 cells where the proxy is unreliable, and the single chain
had 42 divergences: the panel PSIS value is a diagnostic, not a trustworthy
model comparison.

## Worked example

The example uses the packaged Python API and the prepared Kang panel that the
calibration record used. Every import and call below is checked against
`src/lppr_dag/` and `crates/lppr-py/src/lib.rs`.

!!! note "What you need"
    The Kang control panel is not distributed with the package: data stays
    out of git. `scripts/prepare_controls.py` builds
    `data/processed/kang_controls.npz` from GEO GSE96583 (the file used here
    has SHA-256 `a03b7892...74147`, see `docs/data-controls.md`), and
    `scripts/fetch_controls.sh` downloads the inputs. The baseline sampler is
    the Rust extension: run `maturin develop` first, otherwise
    `lppr_dag.BaselineModel` is `None` and you should use the NumPyro
    reference model (`lppr_dag.reference`) instead.

### 1. Load the Kang panel

```python
from lppr_dag.data import load_controls, select_panel

controls = load_controls("data/processed/kang_controls.npz")
panel = select_panel(controls, n_genes=32, max_cells_per_group=2, k=3, seed=0)
print(panel.counts.shape, panel.n_cell_type, panel.k)  # (128, 32) 8 3
```

`load_controls` reads the sparse CSR matrix and the donor, cell-type, batch
and size-factor columns. `select_panel` keeps the 32 most variable genes and
up to 2 cells per (donor, cell type) group, and returns the dense
`ControlData` from which both the Rust model's arrays and the NumPyro
reference take their inputs.

### 2. Fit the baseline model

```python
import numpy as np
from lppr_dag import BaselineModel, HAS_CORE

if not HAS_CORE:
    raise RuntimeError("build the Rust extension with `maturin develop`")

model = BaselineModel(
    np.ascontiguousarray(panel.counts, dtype=np.float64),
    np.ascontiguousarray(panel.size_factors, dtype=np.float64),
    np.ascontiguousarray(panel.donor, dtype=np.int64),
    np.ascontiguousarray(panel.cell_type, dtype=np.int64),
    panel.n_cell_type,
    panel.k,
    batch=np.ascontiguousarray(panel.batch, dtype=np.float64)
    if panel.batch.size
    else None,
)
print(model.dim())  # dimension of the unconstrained parameter vector
```

The positional arguments are `counts` (`n x g`), `size_factors` (`n`),
`donor` and `cell_type` labels, `n_cell_type` and `k`. Optional keywords
include `batch`, `annotations`, `annotation_sd`, the prior scales (`alpha0`,
`eps0_pi`, `eps0_spike`, `eps0_slab`, ...), `link`, `dispersion` and
`fixed_u`.

### 3. Draw samples

```python
runs = [
    model.sample(draws=600, warmup=1000, seed=seed, maxdepth=8, target_accept=0.95)
    for seed in range(4)
]
nd = runs[0]["phi"].size
```

Each `sample` call runs NUTS and returns one chain as a dict of flattened
arrays (`h0`, `u`, `gamma`, `zeta`, `mu0`, `phi0`, `psi0`, `eps0`, `phi`,
`phi_programme`, `diverging`, `divergences`, `step_size`); the first axis is
the draw. The recorded run took 213-229 seconds per chain.

### 4. Compute rank-normalised R-hat and ESS

Labels are exchangeable, so each draw is canonicalised with a
label-invariant ordering before the chains are compared - otherwise
label switching alone inflates R-hat.

```python
from lppr_dag.diagnostics import ess_bulk, ess_tail, rhat_rank

k, g, n = panel.k, panel.g, panel.n

def canonicalise(run):
    h0 = run["h0"].reshape(nd, k, g)
    order = np.argsort(h0.mean(axis=2), axis=1)
    h0 = np.take_along_axis(h0, order[:, :, None], axis=1)
    u = -np.sort(-run["u"].reshape(nd, n, k), axis=2)
    return h0.reshape(nd, k * g), u.reshape(nd, n * k)

h0_chains = np.stack([canonicalise(run)[0] for run in runs])  # chains x draws x params
u_chains = np.stack([canonicalise(run)[1] for run in runs])

for name, chains in (("H0", h0_chains), ("U", u_chains)):
    rhat = rhat_rank(chains)
    bulk = ess_bulk(chains)
    tail = ess_tail(chains)
    print(
        name,
        "R-hat max", round(float(rhat.max()), 3),
        "bulk ESS min", round(float(bulk.min())),
        "tail ESS min", round(float(tail.min())),
    )
```

`rhat_rank` expects `chains x draws x params` and returns the maximum of the
rank-normalised bulk and folded R-hat per parameter; `ess_bulk` and `ess_tail`
use Geyer's initial-positive-sequence estimator. The target is R-hat < 1.01
and ESS > 400 - the record above shows which blocks miss it.

### 5. Run a posterior predictive check

```python
from lppr_dag.diagnostics import posterior_predictive_check

h0 = np.concatenate([run["h0"].reshape(nd, k, g) for run in runs])
u = np.concatenate([run["u"].reshape(nd, n, k) for run in runs])
phi = np.concatenate([run["phi"] for run in runs])
mean_draws = panel.size_factors[None, :, None] * np.einsum("dnk,dkg->dng", u, h0)

ppc = posterior_predictive_check(
    panel.counts,
    mean_draws,
    phi,
    panel.cell_type,
    group_names=[f"cell type {i}" for i in range(panel.n_cell_type)],
    statistics=("mean", "variance", "zero_fraction"),
    seed=0,
)
for result in ppc:
    if result.p_value < 0.05:
        print(result.group, result.statistic, round(result.p_value, 3))
```

`mean_draws` is `draws x cells x genes`, `phi_draws` is one concentration per
draw (or one per entry for per-programme dispersion), and `groups` selects
the per-group checks (cell type or donor). Each `PpcResult` carries the
group, the statistic, the observed and replicated values and the two-sided
p-value.

### 6. Read the results

- **A small p-value in a PPC** means the model cannot reproduce that statistic
  of the observed data: near 0 the observed value is in the tail of the
  replicates, near 1 it is on the other side. Here the whole tail matters:
  the committed run rejects every block, and the zero-fraction and activity
  rejections point at the count model rather than at the sampler.
- **R-hat and ESS** answer a different question: did the chains mix and
  converge? R-hat near 1 and ESS in the hundreds are the usual targets; a
  block can converge and still be miscalibrated (`H0`) or be calibrated and
  fail to converge (`mu0`).
- **SBC rank histograms** test calibration: uniform is calibrated, a dome
  means intervals too wide, a U means too narrow. **Coverage** is the same
  statement per interval: empirical coverage should be close to nominal, and
  the average can hide block-level failures (`eps0` 0.760 vs `u_free` 0.9997
  at 95%).
- **What a failure means, and what to do next.** It is not a tuning problem
  and not fixed by more samples: rerunning at `target_accept = 0.99` halves
  the divergences (469 -> 257) but leaves the ridge blocks failing, and a
  tighter `alpha0` makes calibration worse against model-of-record truths.
  The documented next steps are a continuous or better-explored `eps0` slab
  (or a non-centred parameterisation), and per-gene dispersion or a
  zero-inflated likelihood for the count-model rejections (costed in
  `docs/decisions.md` section 11). Until then, posterior summaries of the
  failing blocks are diagnostics, not results.
