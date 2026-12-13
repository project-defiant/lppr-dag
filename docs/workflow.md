# Bayesian-workflow gate

Every stage records the seven-step gate. This is the record for the
novel-programme stage; the code is in `src/lppr_dag/workflow.py` and the
tests in `tests/test_workflow.py`, `tests/test_model.py` and
`tests/test_loo.py`.

| # | Step | Status | Evidence | Gap |
| --- | --- | --- | --- | --- |
| 1 | Prior predictive | done | `workflow.prior_predictive`; `test_prior_predictive_respects_the_model_structure`, `test_prior_predictive_varies_across_draws`; the regression priors by `regression_prior_draws_keep_usage_plausible` (Rust, 90% max share 0.939 < 0.95) | No calibration check of the predictive summaries yet. |
| 2 | Fake data | done | `test_fit_improves_the_logp_and_recovers_the_loading_subspace` recovers a known orthogonal `dH` (`L = 1`); E3 H1/H2 re-run with the priors move the recovery angles by < 0.02 deg | Multi-programme recovery is limited by the rotations in `docs/novel-programmes.md`. |
| 3 | SBC | deferred | - | No posterior sampler in this stage (MAP + analytic gradient only), so ranks cannot be computed honestly. The Laplace/optimiser hook is the place to add it. |
| 4 | PPC | done | `workflow.posterior_predictive_check`; `test_posterior_predictive_check_reports_bounded_p_values` | p-values are smoke-tested for range, not calibrated on many replicates. |
| 5 | Diagnostics | done | Finite-difference gradient tests in `crates/lppr-core/tests/novel_model.rs` including the `log_tau_gamma1` / `log_tau_beta` blocks; `the_gauge_direction_has_a_finite_normaliser`; convergence and determinism in `test_fit_is_deterministic_for_a_fixed_start`; KKT diagnostic in `residual.py` | No MCMC trace diagnostics because there is no sampler. |
| 6 | Exact LOO | done | `loo.exact_loo_joint`, `loo.exact_loo_sequential`, `loo.compare_joint_sequential`; four tests in `tests/test_loo.py`; E3 H1 re-run: joint wins 323 of 330 folds | Cost is one refit per held-out cell. This is refit LOO with profiled held-out usage, not Bayesian LOO. |
| 7 | Prior sensitivity | done | `workflow.prior_sensitivity` over novelty slab scales; `test_prior_sensitivity_reports_one_run_per_prior`; on the LOO fixture the joint-sequential difference is 33.9 / 31.9 / 40.0 for `tau_rate` 0.05 / 0.5 / 5 | Compares the loading subspace and log density, not the LOO score. The regression priors break the softmax shift gauge by shrinkage, so the regression summaries stay prior-dependent along it. |

## Commands

```bash
cargo test --workspace --exclude lppr-py
cargo clippy --workspace -- -D warnings
cargo fmt --check
uv run pytest
```

The Rust core is the single implementation of the density and gradient;
the Python layer adapts arrays, runs the optimiser and the workflow gate.
