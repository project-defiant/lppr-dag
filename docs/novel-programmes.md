# Novel programmes: `dH` and `V` from perturbed cells

Stage 2 of the LPPR-DAG model. The design authority is `docs/dag.md`,
especially section 4 on identifiability. This note records the model, the
residual construction and its error propagation, the identifiability
arguments and the comparison protocol.

## Inputs and the `H0` interface

The baseline stage hands over a directory with

| File | Content |
| --- | --- |
| `H0.npy` | `K x G` programme loadings, rows are programmes, columns follow the frozen gene order |
| `H0.metadata.json` | at least `{"genes": [G symbols], "programmes": [K names]}`; other keys are carried through |

`lppr_dag.h0.load_h0` validates the shapes, finiteness and uniqueness and
returns a `BaselineProgrammes` object. Every other input is aligned to
`h0.genes`. When the baseline branch is not merged, the interface is
exercised with simulated `H0` (see the tests).

## Model

For treated cells (unperturbed cells have `V[c, :] = 0`, a structural zero,
and never enter the likelihood):

```text
R[c, g] ~ NegBinomial(s[c] * sum_l V[c, l] dH[l, g], phi)
V[c, :] ~ Dirichlet(alpha1 * softmax(nu0 + gamma1[t[c], :] + U[c, :] Beta))
nu0 = contrast + mean * 1,
    contrast ~ Normal(0, nu0_sd^2),  mean ~ Normal(0, nu0_shift_sd^2)
gamma1 | tau_g ~ Normal(0, tau_g^2),  tau_g^2 ~ InverseGamma(tau_shape, tau_rate)
beta   | tau_b ~ Normal(0, tau_b^2),  tau_b^2 ~ InverseGamma(tau_shape, tau_rate)
dH = A P_z,  P_z = Z - Z Q^T (Q Z Q^T)^+ Q Z,  Z = diag(z)
z[l, g] ~ Bernoulli(pi_g),   pi_g = sigmoid(logit(pi0) + kappa * novelty_g)
dH[l, g] | z = 1 ~ Normal(0, tau^2),   dH[l, g] | z = 0 = 0
phi ~ LogNormal(phi_log_mean, phi_log_sd^2)
```

The regression priors are proper. The softmax has an exact shift gauge
`eta -> eta + c` (adding `c` to `nu0` and `-c` to every `gamma1` row leaves
the Dirichlet mean unchanged); the sum-zero Normal on the `nu0` contrast and
the broad Normal on its mean, together with the hierarchical Normals on
`gamma1` and `beta`, make the density normalisable along it. The gauge is
broken by the prior, not removed by a hard constraint, so the regression
summaries are prior-dependent along the gauge. `tau_g` and `tau_b` are
sampled through their logs; the inverse-gamma (rather than a half-Normal)
keeps the joint MAP finite (see `docs/decisions.md`, novel stage #10).

Propriety is a statement about the identified loading, not about the raw
coordinate. The priors make the joint density proper for `dH = A P_z`, `V`,
`phi`, `nu0`, `gamma1`, `beta` and the two scales, so every reported quantity
has a proper posterior. `A` is redundant: `P_z` annihilates `ker P_z` and the
density does not depend on that part, so the posterior over `A` itself
retains a flat direction over `ker P_z`. MAP estimates and reported summaries
are unaffected because they depend on `A` only through `dH`.

`novelty_g = 1 - ||H0[:, g]|| / max_g ||H0[:, g]||`, so a gene that already
loads on the baseline is a priori less likely to appear again.

The spike is a point mass, not a flat penalty: `P_z` projects onto the
intersection of `row(H0)^perp` and the coordinate subspace of included
entries, so an excluded entry is identically zero for every raw coordinate.
The indicators are a discrete parameter. `lppr_dag.model.fit_map` can update
them by hard EM (`update_inclusion=True`): given the current `dH`, an entry is
included when its posterior odds under a narrow spike (`spike_scale`) exceed
one half, and the mask is then repaired by re-including entries until the
negative-binomial mean remains valid. The gene-dependent `pi_g` enters that
decision, which is what lets the novelty prior change the inferred model.

The kernel is `crates/lppr-core/src/novel.rs`; `lppr_dag.model` wraps it for
numpy and `crates/lppr-py` exposes it to Python through PyO3.

## Residual construction and error propagation

`lppr_dag.residual.project_onto_h0` solves, per treated cell,

```text
u_hat[c] = argmin_{u >= 0} || Y[c] / s[c] - u H0 ||
R_raw    = Y - s * u_hat H0
R        = max(0, R_raw)
```

Writing the true treated expression as `Y = s (U* H0 + V dH) + eps`:

```text
R_raw = s V dH + s (U* - u_hat) H0 + eps.
```

The projection error does not vanish. NNLS guarantees the KKT conditions
only on the active set `A`:

```text
u_A = (H_A H_A^T)^{-1} H_A y / s
Cov(u_A) = (sigma^2 / s^2) (H_A H_A^T)^{-1}
Cov(R)   = sigma^2 I + s^2 H0^T Cov(u) H0
```

`propagate_error` reports `usage_se` and the standard deviation of the
*unclipped* residual from that first-order formula. Two further
approximations are quantified:

- **Clipping.** Entries with negative raw residual are reported as zero,
  a one-sided correction that biases the residual mean upward near zero.
  `ResidualFit.clipped_fraction` counts them (below a numerical tolerance).
- **KKT violation.** `ResidualFit.kkt_violation` is the largest violation
  of `grad >= 0` on inactive coordinates and `grad = 0` on active ones.

The residual is a continuous non-negative quantity, while the negative
binomial is written for counts; the kernel evaluates the continuous
extension of the NB density with `lgamma`. This is a quasi-likelihood
approximation, recorded here rather than hidden.

## Identifiability

The likelihood depends on loadings and usage only through their product.

1. **Combined rotation.** For any invertible `Q` with `S Q >= 0` and
   `Q^{-1} W` admissible, `(S, W)` and `(S Q, Q^{-1} W)` have identical
   likelihood. An orthogonal `Q` mixes `H0` with `dH`, so the *split*
   between baseline and novel is not identified by the likelihood alone.
   `lppr_dag.identifiability.combined_rotation` exhibits it numerically.
2. **Novel-block rotation.** Even with `H0` fixed, `dH' = M dH`,
   `V' = V M^{-1}` leaves `V dH` unchanged. The column-stochastic choice
   `M^{-1} = [[1-a, a], [a, 1-a]]` keeps `V'` on the simplex, and since
   `dH'` is a linear combination of rows of `dH`, orthogonality to `H0` is
   preserved. **The orthogonality constraint alone does not identify the
   novel programmes**: the spike-and-slab novelty prior (and the Dirichlet
   prior on `V`) is what breaks this symmetry. This is the reason for the
   design ruling that combines constraint and prior.
3. **Recovery.** With one novel programme (`L = 1`) the second rotation is
   trivial and MAP fitting recovers a known orthogonal `dH` from simulated
   counts (`tests/test_model.py`).

## Comparison: joint model vs sequential NMF

`lppr_dag.loo` computes **exact** leave-one-out by brute force: for every
treated cell it refits the model without that cell (warm-started from the
full fit) and evaluates the held-out cell's negative-binomial predictive
likelihood. Held-out factor scores are profiled by maximum likelihood with
the same rule for both methods, so the comparison isolates the loadings.
The sequential baseline (`lppr_dag.sequential`) freezes `H0`, projects,
and runs Lee-Seung NMF on the residual. `compare_joint_sequential` returns
the per-fold log likelihoods, the total difference and the number of cells
the joint model wins.

## Limitations

- `dH` is signed. Exact orthogonality to a non-negative, dense `H0` is
  incompatible with non-negative loadings, so the kernel keeps the signed
  complement and requires the implied NB mean to be non-negative. Where the
  mean is not positive at an observed count the density is zero and the
  reported gradient is zero (the boundary is not differentiable).
- The MAP fit uses the novelty prior with fixed inclusion indicators; the
  indicators are a discrete parameter that this stage does not sample.
- No posterior sampler is implemented yet, so SBC is deferred (see
  `docs/workflow.md`).
- The recovery demonstration uses `L = 1`; multi-programme recovery is
  limited by the rotations above.
