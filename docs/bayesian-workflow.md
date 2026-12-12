# Bayesian workflow

The seven-step gate of `docs/dag.md` section 5, recorded for the baseline
programme stage. The canonical step list and the table live in
`lppr_dag.workflow`; the numbers below are in `docs/bayesian-workflow.json`.

| Step | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Prior predictive | done | `crates/dag-core/tests/simulate.rs`, `docs/bayesian-workflow.json` | Prior draws are valid simplices and the implied counts are finite. |
| Fake data | done | `crates/dag-core/tests/sampler.rs`, `tests/test_reference.py`, `docs/bayesian-workflow.json` | Planted H0 recovered by NUTS and by the NumPyro reference; gamma is scored as a double-centred contrast and is weakly identified on short chains. |
| SBC | partial | `scripts/run_baseline_diagnostics.py --sbc-sims` | Rank test harness exists; a small number of simulations is run, not enough for a calibration claim. |
| PPC | done | `docs/bayesian-workflow.json` | Mean, variance and zero fraction per cell type and per donor. |
| Diagnostics | done | `docs/bayesian-workflow.json` | Divergences and split R-hat / ESS after canonicalising the exchangeable programme labels. |
| Exact LOO | deferred | - | Exact leave-one-cell-out needs one refit per held-out cell; deferred until the model is fast enough on the full panel. |
| Prior sensitivity | done | `docs/bayesian-workflow.json` | Two slab scales compared by the cosine of the H0 posterior mean. |

## Recorded run

Command (the extension is required):

```bash
uv run python scripts/run_baseline_diagnostics.py \
    --n-genes 32 --max-cells 2 --k 3 --draws 200 --warmup 200 --sbc-sims 3
```

Panel: 128 Kang control cells, 32 genes, 3 programmes, 8 cell types, 8 donors,
no batch contrast, 383 unconstrained coordinates.

| Step | Result |
| --- | --- |
| Prior predictive | mean count per cell x gene in [459, 521] over 20 prior draws |
| Fake data | H0 posterior-mean cosine 0.92 under the best label assignment; gamma double-centred contrast cosine 0.08 |
| SBC | ranks of the planted `phi` among 100 posterior draws: [98, 97, 51] for 3 simulations (inconclusive) |
| PPC | 4 of 24 cell-type and 3 of 24 donor checks with p < 0.05; median p 0.21 and 0.60 |
| Diagnostics | 1 divergence; split R-hat max 1.55 / median 1.09; ESS median 43 over 121 parameters |
| Exact LOO | deferred |
| Prior sensitivity | H0 posterior-mean cosine 0.999 between slab scales 0.5 and 1.5 |

## Reading the numbers

- **H0 recovery is strong** (0.92 cosine on planted data) and the loading
  matrix is exactly column-normalised by construction.
- **The chains are not converged.** With 200 warm-up draws on a 383-dimensional
  posterior the R-hat median is 1.09 and ESS median 43. The programme labels
  are exchangeable, so R-hat is computed after sorting programmes by mean
  loading; without that step the raw R-hat is meaningless (thousands, from
  label switching alone). Longer warm-up and more draws are needed before
  posterior summaries on this panel are trustworthy.
- **The cell-type effect is weakly identified** on this panel: the
  double-centred `gamma` contrast is not recovered. `gamma` enters through a
  softmax with `mu0` and the batch term, and 128 cells over 8 cell types leave
  little information per contrast.
- **PPC:** most groups are calibrated; the rejected mean/variance checks are
  the scalar dispersion not capturing gene-specific overdispersion.
- **SBC** needs many more simulations before it says anything; the harness is
  there and records ranks.
- **Exact LOO** is deferred: exact leave-one-cell-out would need one refit per
  cell. A PSIS-LOO proxy is the next step once the sampler is tuned.
