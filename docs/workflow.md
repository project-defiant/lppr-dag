# Bayesian-workflow gate

Every stage records the seven-step gate. This is the record for the
novel-programme stage; the code is in `src/lppr_dag/workflow.py` and the
tests in `tests/test_workflow.py`, `tests/test_model.py` and
`tests/test_loo.py`.

| # | Step | Status | Evidence | Gap |
| --- | --- | --- | --- | --- |
| 1 | Prior predictive | done | `workflow.prior_predictive`; `test_prior_predictive_respects_the_model_structure`, `test_prior_predictive_varies_across_draws` | No calibration check of the predictive summaries yet. |
| 2 | Fake data | done | `test_fit_improves_the_logp_and_recovers_the_loading_subspace` recovers a known orthogonal `dH` (`L = 1`) | Multi-programme recovery is limited by the rotations in `docs/novel-programmes.md`. |
| 3 | SBC | deferred | - | No posterior sampler in this stage (MAP + analytic gradient only), so ranks cannot be computed honestly. The Laplace/optimiser hook is the place to add it. |
| 4 | PPC | done | `workflow.posterior_predictive_check`; `test_posterior_predictive_check_reports_bounded_p_values` | p-values are smoke-tested for range, not calibrated on many replicates. |
| 5 | Diagnostics | done | Finite-difference gradient tests in `crates/lppr-core/tests/novel_model.rs`; convergence and determinism in `test_fit_is_deterministic_for_a_fixed_start`; KKT diagnostic in `residual.py` | No MCMC trace diagnostics because there is no sampler. |
| 6 | Exact LOO | done | `loo.exact_loo_joint`, `loo.exact_loo_sequential`, `loo.compare_joint_sequential`; four tests in `tests/test_loo.py` | Cost is one refit per held-out cell. |
| 7 | Prior sensitivity | done | `workflow.prior_sensitivity` over novelty slab scales; `test_prior_sensitivity_reports_one_run_per_prior` | Compares the loading subspace and log density, not the LOO score. |

## Commands

```bash
cargo test --workspace --exclude lppr-py
cargo clippy --workspace -- -D warnings
cargo fmt --check
uv run pytest
```

The Rust core is the single implementation of the density and gradient;
the Python layer adapts arrays, runs the optimiser and the workflow gate.
