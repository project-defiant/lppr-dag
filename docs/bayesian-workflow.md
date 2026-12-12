# Bayesian workflow gate - structural effects (stage 3)

Every model change passes the seven-step Bayesian workflow protocol (Gelman
et al., *Bayesian Data Analysis* 3rd ed. and the 2020 *Bayesian Workflow*
paper). The gate definition is owned by the LPPR documentation; this file
records the pass for the structural-effects stage. A step that cannot be run
in this environment is marked **NOT RUN** with the reason, never silently
skipped.

The component under test: the compositional usage regression

```text
U[c, :] ~ Dirichlet(alpha0 * softmax(
    mu0 + gamma[:, t[c]] + delta[d[c], p[c], :] + b[c] . zeta))
delta[group, k] ~ Normal(0, tau_d^2),  tau_d ~ HalfNormal(0.5)
gamma[k, t] free only on marker pairs
```

over the design of `StructuralData`. Evidence is the Rust suite
(`cargo test --workspace --exclude lppr-py`) and the Python suite
(`uv run pytest`).

| step | verdict | numbers |
| --- | --- | --- |
| 1 prior predictive | PASS | `prior_predictive_max_share_is_plausible`: 2,000 draws from the model's own prior scales give a 97.5% quantile of the maximum programme share of 0.860 < 0.95. The softmax keeps every draw on the simplex, so the check is about degenerate usage, not validity. |
| 2 fake data | PASS | `planted_effects_are_recovered_from_simulated_usage` and `test_map_fit_recovers_planted_effects`: 60 cells, 3 programmes, 2 donors, 2 perturbations, 3 cell types, Dirichlet noise at `alpha0 = 25`. MAP recovery correlation 0.929 for `delta` and 0.968 for the marker `gamma`; `alpha0` 28.0 against 25.0 planted; `tau_d` 0.241 against 0.35 planted (shrunken, as partial pooling predicts). |
| 3 SBC | NOT RUN | SBC needs many NUTS fits with the generating prior equal to the inference prior. The budget covered the fake-data recovery and one sampler run; NUTS itself is exercised by step 5. |
| 4 PPC | NOT RUN | There is no observed data set in this stage (data stays out of git), and a plug-in PPC on data simulated from the model would only restate step 2. |
| 5 diagnostics | PARTIAL | `nuts_returns_finite_draws_with_diagnostics`: one chain, 30 kept draws (30 warmup), seed 1, initialised at the MAP: 0 divergences, step size 0.297. R-hat and ESS need independent chains and are not reported. |
| 6 exact LOO / LODO | NOT RUN | This stage adds no competing model and the validation design has no held-out group; there is nothing to compare by elpd. |
| 7 prior sensitivity | PASS | `marker_effect_signs_survive_a_prior_scale_grid`: with `tau_gamma` at 0.25 and 1.0, at least three quarters of the planted marker effects keep their sign and match the truth. |

Outcome: **accepted with concerns** - steps 1, 2 and 7 pass, step 5 is partial
(single chain), and steps 3, 4 and 6 are NOT RUN with their reasons. The
concerns are the unrun SBC and the single-chain diagnostics, both of which
need a larger sampling budget, not a model change.
