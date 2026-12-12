# E2 - model structure and identifiability

Exploratory experiments on the baseline programme model (`crates/dag-core`),
run on synthetic planted panels. They answer four structural questions and
every configuration is recorded in `results.json`, including the ones that
lose.

| id | question | code |
| --- | --- | --- |
| H1 | does a sparse spike-and-slab directly on `H0` improve recovery / interpretability? | `feat(h0-mask)` + `run_e2.py --only h1` |
| H2 | how many programmes `k` does the data support? | `run_e2.py --only h2` |
| H3 | does the annotation prior inform, or does its scale dominate? | `run_e2.py --only h3` |
| H4 | does a latent cell type change the identifiability of `gamma`? | `lppr_dag.latent` + `latent_cell_type.py` |

## Running

```bash
cargo build -p lppr-py                 # the extension is a cargo artifact
uv run python experiments/e2-structure/run_e2.py --only h2 --draws 200 --warmup 300 --seeds 0 1
```

`run_e2.py` appends to `results.json` (one entry per hypothesis plus the
settings of each run), so the four experiments can be run separately. The
full recorded run used `--draws 200 --warmup 300 --seeds 0 1`, `maxdepth 6`,
`target_accept 0.9` and two mask rounds.

## Panels

- `planted.planted_panel`: a block loading matrix (each gene owned by one
  programme), usage from the model's Dirichlet prior around a cell-type
  driven mean, negative-binomial counts with library sizes around 400.
- `planted.annotation_panel`: the same usage/count machinery but `H0` is
  generated from a sparse annotation matrix, so the annotation experiment
  has a truth to recover.

## Metrics

- `h0_cosine`: mean row cosine after the best programme matching (Hungarian
  assignment), because programme labels are exchangeable.
- `support`: entry-level precision / recall / F1 with the loading threshold
  `0.05` and truth `> 1/k`.
- `loo`: PSIS-LOO ELPD and its Pareto-k diagnostics from the posterior draws.
- `gamma_cosine`: cosine of the double-centred `gamma` interaction, the only
  identifiable part.
- `ari`: adjusted Rand index of inferred versus planted cell types.

## Files

- `core.py` - loads the compiled extension from `target/debug`.
- `planted.py` - planted panels and recovery metrics.
- `run_e2.py` - driver for H1-H3.
- `latent_cell_type.py` - H4 driver.
- `results.json` - every recorded run.
- `report.md` - the interpretation and the verdicts.
