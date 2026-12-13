# Identifiability theory of the LPPR-DAG

Status: v0.1 (2026-12-12). Companion to `docs/dag.md` (design authority) and
`docs/decisions.md` (choices). Numerical confirmation:
`src/lppr_dag/identifiability_theory.py`, tests in
`tests/test_identifiability_theory.py`.

## 1. Scope and conventions

The DAG of `docs/dag.md` has a mean structure

```
M[c, g] = sum_k U[c, k] H0[k, g] + sum_l V[c, l] dH[l, g] = W H,
W = [U V] (C x m),  H = [H0; dH] (m x G),  m = k + l,
U[c, :] ~ Dirichlet(alpha0 * m0[c, :]),   m0 = softmax(eta0),
V[c, :] ~ Dirichlet(alpha1 * m1[c, :]),   m1 = softmax(eta1),
eta0[c, :] = mu0 + gamma[:, t_c] + delta[:, g_c] (+ batch),
eta1[c, :] = nu0 + gamma1[:, t_c] + delta1[:, g_c] + U[c, :] Beta,
Y[c, g] | U, V ~ NegBinomial(s[c] * M[c, g], phi),
delta ~ Normal(0, tau_d^2),  tau_d ~ HalfNormal(.),  H0, dH from the
annotation prior.
```

`C` cells, `G` genes, `k` baseline and `l` novel programmes, `T` cell types,
`D` donors, `P` perturbations, `n_g` observed donor x perturbation groups and
`c` connected components of the group x cell-type bipartite graph.

**What "identifiable" means here.** Three levels are distinguished, because
they answer different questions and are often conflated:

1. **Likelihood invariance.** A parameter map `theta -> theta'` with
   `L(theta') = L(theta)` for all data, or a direction in the null space of
   the expected-data Jacobian. This is a property of the model alone.
2. **Prior- or constraint-breaking.** The invariance survives a prior or a
   constraint only if the prior is itself invariant. Orthogonality, the
   simplex, the Dirichlet and the spike-and-slab each break part of the
   likelihood symmetry.
3. **Posterior invariance.** The intersection of (1) and (2): directions
   along which the posterior is exactly flat. Only these are true
   non-identifiabilities of the fitted model; the rest are gauges that the
   prior fixes arbitrarily.

**Group terminology.** A Lie group `G` acts smoothly on the parameter set
`Theta`. A parameter functional `f` is *identifiable up to `G`* at `theta` if
`F(theta') = F(theta)` (for the expected-data map `F`) implies
`theta' in G theta` locally. It is *locally identifiable up to `G`* if the
Jacobian null space equals the tangent space of the orbit. A *flat direction*
is a null direction of the Jacobian that is not tangent to an exact symmetry;
it is a first-order non-identifiability only.

The numerical module measures exact invariances by the relative residual
`||J v|| / (||J|| ||v||)` of a direction `v`. Finite-difference noise is about
`1e-9`; a direction is treated as invariant when its residual is below
`1e-8`.

## 2. The parameterisation

| Block | Shape | Domain | Enters through | Likelihood invariance | Broken by |
| --- | --- | --- | --- | --- | --- |
| `H0` | `k x G` | real | `U H0` | `GL(k)` inside `G_rot`; diagonal scale; `DS(k)` residual (P3) | annotation prior, Dirichlet |
| `dH` | `l x G` | real, `dH H0^T = 0` | `V dH` | `GL(l)`; cross-mixing with `H0` before orthogonality | spike-and-slab, orthogonality |
| `U` | `C x k` | simplex | `U H0`, `U Beta` | `GL(k)` with `H0`; row-stochastic on the simplex; `DS(k)` with `H0` (P3) | Dirichlet |
| `V` | `C x l` | simplex, `0` if `p = 0` | `V dH` | `GL(l)` with `dH` | Dirichlet |
| `mu0` | `k` | real | `eta0` | shift group (P5) | normal prior |
| `gamma` | `k x T` | real | `eta0` | shift group | normal prior, marker zeros |
| `delta` | `k x n_g` | real | `eta0` | shift group | `Normal(0, tau_d^2)` |
| `nu0`, `gamma1`, `delta1` | `l`, `l x T`, `l x n_g` | real | `eta1` | shift group for `eta1` | normal priors |
| `Beta` | `k x l` | real | `eta1` | co-rotates with `U` (P6) | normal prior |
| `alpha0`, `alpha1` | 1 | `(0, inf)` | Dirichlet | only through `alpha * m` | log-normal prior |
| `phi` | 1 | `(0, inf)` | NB variance | with `alpha` (P7) | log-normal prior |
| `tau_d` | 1 | `(0, inf)` | prior of `delta` only | scale with `delta` (P8) | half-normal |
| `psi0`, `psi1` | `k x A`, `l x A` | real | `log H0`, `log dH` | none | spike-and-slab, collinearity of `A` |

## 3. The invariance groups

### G1 - loading/usage rotation

`G_rot = GL(k+l)` acts by `(W, H) -> (W R^{-1}, R H)`. The mean `M = W H` is
invariant. In the brief's row convention `[H0 dH] -> R [H0 dH]` and
`[U V] -> [U V] R^{-1}`; for orthogonal `R` this is `[U V] R^T`. The rotation
constructions and the principal-angle comparison of programmes live in
`src/lppr_dag/identifiability.py`.

### G2 - orthogonality section

The constraint `dH H0^T = 0` is imposed on `H`. Its exact stabiliser inside
`G_rot` is the block-diagonal `GL(k) x GL(l)` (dimension `k^2 + l^2`); when
`k = l` a discrete swap `(H0, dH) -> (B dH, C H0)` also preserves it. The
orthogonality constraint therefore removes `2kl` of the `m^2` rotation
directions. To first order the tangent space of the constrained manifold
meets the gauge orbit in `m^2 - kl` directions (`k^2 + l^2 + kl`), because
the linearised constraint couples the cross blocks; those extra `kl`
directions leave the manifold at second order and are not exact
invariances.

### G3 - scale

`G_scale = (R^*)^m`, the diagonal subgroup `H -> D H`, `W -> W D^{-1}`, is a
subgroup of `G_rot`. `U` and `V` are separate compositions, so on the
simplices the only exact diagonal that survives is `D = I`; when `V = 0`
the `dH` scale is free (`l` directions). The simplices also leave a
non-diagonal doubly stochastic rotation, which is not a scale group; see P3.

### G4 - softmax shift (the compositional gauge)

For `eta = A Theta` with the cell design `A` (intercept, group, cell type),
`m = softmax(eta)` is invariant under `eta[c, :] -> eta[c, :] + a_c 1`.
Realisable `a` are exactly `col(A)`, of dimension `r = n_g + T - c`; the
parameter shifts with `a = 0` form the design null space of dimension
`1 + c` per programme. The Dirichlet density depends on `(alpha, m)` only
through `alpha * m`, and `m` only through `softmax(eta)`, so this is the
whole over-completeness of the `(alpha, eta)` parameterisation.

### G5 - usage vs structural effects

`U -> U A` with `A in GL(k)` is absorbed by `H0 -> A^{-1} H0` in the mean and
by `Beta -> A^{-1} Beta` in `eta1`; the structural effects `mu0, gamma,
delta` live on the prior mean of `U`, not on `U` itself, so they do not
transform.

### G6 - concentration vs dispersion

`alpha0` (Dirichlet) and `phi` (NB) both enter only the marginal variance.

### G7 - donor scale

`delta ~ Normal(0, tau_d^2)`: `tau_d` is a scale for `delta` and does not
enter the likelihood at all.

### G8 - label switching

`S_k x S_l` permutes programmes (and the corresponding rows of `H`, columns
of `W`, rows of the annotation weights and effects). This is discrete and
survives every continuous constraint.

## 4. Propositions

### P1 - the loading/usage gauge is exactly `GL(k+l)`

**Statement.** Let `W in R^{C x m}`, `H in R^{m x G}`, `M = W H`. If
`W' H' = W H` with `W`, `H` of rank `m`, then `W' = W R^{-1}` and `H' = R H`
for some `R in GL(m)`. At a generic point the Jacobian of `(W, H) -> M` has
rank `m(C + G - m)` and null space exactly the `m^2` rotation directions.

*Proof sketch.* `R H` with `W R^{-1}` gives the invariance directly. For the
converse, multiply `W' H' = W H` on the right by `H^T (H H^T)^{-1}`:
`W' (H' H^T) (H H^T)^{-1} = W`, so `W' = W R^{-1}` with
`R^{-1} = (H H^T)(H' H^T)^{-1}`; then `R H` and `H'` agree after multiplying
by the full-column-rank `W'`, so `H' = R H`. The Jacobian rank is the
dimension of the manifold `{rank <= m}` of `C x G` matrices,
`m(C + G - m)`, and the difference from `m(C + G)` parameters is `m^2`.

**Minimal constraint.** None for the mean; to fix the orbit pin `H` on a
`m x m` pivot block to the identity (`H[:, :m] = [I_k 0; 0 I_l]` is the
canonical form compatible with orthogonality). The annotation prior and the
Dirichlet prior also fix a representative stochastically.

**Remark (rank deficiency).** `W = [U V]` with `U` and `V` separate
compositions always satisfies `W (1_k, -1_l) = 0`, so `W` has rank at most
`m - 1`. If in addition `G > m`, then for every `z in ker W` and every
`q not in row(H)` the direction `dH = z q^T` (the differential of the full
`m x G` matrix `H`, whose `H0` part is `z[:k] q^T` and whose `dH` part is
`z[k:] q^T`), `dW = 0`, is a flat direction:
`dM = W dH = (W z) q^T = 0`. Taking `q in ker H` gives `G - m` independent
directions beyond the rotations (`q in row(H)` reproduces `m` of the `m^2`
rotation directions with `dW = 0`), so the null space is `m^2 + (G - m)`
(`G = m` gives the clean `m^2`), since `ker W` is one-dimensional here.
Note the shapes: `dH` is `m x G` and `dW` is `C x m`. A direction written in
`dW` alone would have to satisfy `dW H = 0`, and `H` has full row rank, so
`dW = 0`; `z q^T` has the shape of `dH`, not of `dW`. It is not a group
orbit: it is a point-dependent flat direction caused by the small rank of
the loading.

### P2 - orthogonality removes the cross-block rotations

**Statement.** On the manifold `O = {(H0, dH) : dH H0^T = 0}` the exact
stabiliser of `G_rot` is `GL(k) x GL(l)` (dimension `k^2 + l^2`), plus the
swap when `k = l`. Hence orthogonality removes `2kl` rotation directions.
The tangent intersection at a generic point has dimension `m^2 - kl`.

*Proof sketch.* `R = [[R00, R01], [R10, R11]]` preserves `O` for all points
only if `R10 X R00^T + R11 Y R01^T = 0` for all positive definite `X`, `Y`
(with `X = H0 H0^T`, `Y = dH dH^T`). Varying `X` and `Y` independently forces
`R10 R00^T = 0` and `R11 R01^T = 0`; invertibility leaves `R10 = R01 = 0`
(block diagonal) or, for `k = l`, the swap `R00 = R11 = 0` with invertible
off-diagonal blocks. The tangent statement differentiates `dH H0^T = 0`:
`S10 X + Y S01^T = 0` leaves `S00`, `S11` and `S01` free and determines
`S10 = -Y S01^T X^{-1}`, giving `k^2 + l^2 + kl = m^2 - kl` dimensions.

**Minimal constraint.** Orthogonality itself is the section; to fix the
remaining block gauge pin the pivot block of `H0` and of `dH`. The
spike-and-slab novelty prior is what separates the `l^2` novel rotations in
practice (`dH` rotations stay orthogonal to `H0`).

### P3 - the simplices fix the diagonal scale, not the doubly stochastic rotation

**Statement.** `H -> D H`, `W -> W D^{-1}` for diagonal invertible `D` is
the `m`-dimensional diagonal subgroup of P1. If `U` and `V` are separate
compositions with full column rank (`k` and `l`), the only diagonal that
keeps them on their simplices is `D = I`; if `V = 0`, the `dH` scale is
free in `l` directions. The simplex constraints do not, however, fix the
whole rotation: with `U` row-stochastic and `H0` column-stochastic, every
doubly stochastic `R` (`R 1 = 1`, `1^T R = 1^T`) acts by
`U -> U R^{-1}`, `H0 -> R H0` and preserves both simplices and the mean
`U H0`. The group `DS(k)` has dimension `(k - 1)^2` (4 at `k = 3`), contains
the permutations of P8, and is broken only by the Dirichlet and annotation
priors (or by a pin). No scale constraint is therefore needed in the model
of record, but the `(k - 1)^2` rotation is a likelihood gauge whose
representative the priors fix arbitrarily. The column-L1 constraint on
`H0` is not a scale constraint: it is an additional compositional
restriction (`docs/decisions.md`, column-L1 decision) that narrows the
surviving rotation from the row-stochastic subgroup of `GL(k)`
(`k (k - 1)` directions, left by the row simplex on `U`) to `DS(k)`
(`(k - 1)^2` directions).

*Proof sketch.* **Scale.** `U D_U^{-1}` must have row sums one:
`U (1/d_U - 1) = 0`, and `U` has rank `k`, so `1/d_U = 1`; likewise `V`.
With `V = 0` every `D_V` is admissible. If `U` is only non-negative, or if
the size factor `s` were free, the scale would survive and one pins `H`
(for example unit row norms).

**Doubly stochastic.** `R` doubly stochastic has a doubly stochastic
inverse `R^{-1}` (`R^{-1} 1 = 1`, `1^T R^{-1} = 1^T`), so
`(U R^{-1}) 1 = U (R^{-1} 1) = 1` and
`1^T (R H0) = (1^T R) H0 = 1^T`, while `(U R^{-1})(R H0) = U H0`.
Conversely, if `R` preserves the row sums of a full-rank `U` and the column
sums of a full-rank `H0`, then `R^{-1} 1 = 1` and `1^T R = 1^T`, so `R` is
doubly stochastic. The Birkhoff polytope has dimension
`k^2 - (2k - 1) = (k - 1)^2`: the `k` row and `k` column sum equations have
one dependency, and the rotation gauge uses the invertible part, which is
open and dense with the same dimension.

**Minimal constraint.** Pin `H0` on a `k x k` pivot block (P1), or fix a
representative of the `DS(k)` orbit (for example a triangular normalisation
or an ordering rule). The priors make the posterior proper without
identifying the representative. With `V` present, `V -> V R_{11}^{-1}` for
row-stochastic `R_{11}` is the analogous residual on the novel block
(`l (l - 1)` directions), because `dH` carries no simplex constraint.

**Remark.** The Dirichlet prior is not scale invariant even when the
simplex constraint is dropped, so the posterior scale is proper either way.
Orthogonality (G2) is invariant under block-diagonal rotations and does not
remove the `DS(k)` gauge.

### P4 - the softmax shift gauge

**Statement.** For `eta = A Theta`, `d = 1 + n_g + T`, `r = n_g + T - c`
(the rank of `A`), the Jacobian of `Theta -> m0 = softmax(A Theta)` has null
dimension `r + k (d - r) = r + k (1 + c)`. It is spanned by the shifts
`eta[c, :] -> eta[c, :] + a_c 1` with `a in col(A)` (`r` dimensions) and the
design shifts `a = 0` (`1 + c` per programme).

*Proof sketch.* Differentiate `m0`: the kernel of the softmax differential at
cell `c` is `span(1)`, so a null direction satisfies `A Delta Theta = a 1^T`
for some `a in R^C`, which implies `a in col(A)`. For each `a` the solution
space in `Delta Theta` has dimension `k (d - r)`; adding the `r` choices of
`a` gives the count. The design shifts are exactly `a = 0`, dimension
`1 + c` per programme because `dim ker A = 1 + c`.

**Minimal constraint.** The null space has dimension `r + k(1 + c)`, and a
pin set is a gauge only if it has that many independent rows on it. A
correct choice: pin all `d` parameters of one programme, which forces the
shared softmax kernel to `a = 0` (applying `A` to that zero column gives
`a`, and `a` is common to all programmes), and for every other programme
require its parameter column to be orthogonal to the design null space `N`
(`1 + c` rows each, `N^T N` invertible). Total
`d + (1 + c)(k - 1) = r + k(1 + c)`. Pinning `mu0 = 0` plus one `gamma` and
one `delta` entry per programme is **not** sufficient: for `k = 3`, `T = 2`,
connected, it leaves two softmax directions alive (rank 13 of 15), and
sum-to-zero contrasts of the same shape also leave two. Marker anchoring
(`gamma[j, t] = 0` outside the marker mask) is the structural-zero version
used by the model. The Rust kernel
`crates/lppr-core/src/identifiability.rs` computes the rank and null
dimension of the same design for the structural stage; this proposition is
the softmax-level statement of that count.

### P5 - concentration and dispersion are confounded in the mean

**Statement.** For `U ~ Dir(alpha0 m0)` and `Y_g | U ~ NB(s (U H)_g, phi)`,
with `Cov(U) = (diag m0 - m0 m0^T)/(alpha0 + 1)`,

```
E[Y_g]     = s (m0 H)_g                                   (independent of alpha0, phi)
Var[Y_g]   = s (m0 H)_g + s^2/phi (m0 H)_g^2
             + s^2 (1 + 1/phi) H[:, g]^T Cov(U) H[:, g].
```

From first moments alone `(alpha0, phi)` is completely unidentified
(two-dimensional null space). From second moments it is generically
identified, but the two variance columns are nearly collinear: their
singular-value ratio tends to zero as `alpha0 -> inf` (Dirichlet variance
vanishes) or as the NB term dominates. In the limits `alpha0 -> inf` and
`phi -> inf` one of the two is exactly unidentified. If `U` were observed,
`alpha0` would not enter the likelihood at all.

*Proof sketch.* The mean is `s E[U] H` and `E[U] = m0`. The variance is the
law of total variance with the NB variance `mu + mu^2/phi` and the
Dirichlet covariance above. The derivative with respect to `alpha0` is
proportional to the Dirichlet variance, which vanishes as
`1/(alpha0 + 1)`.

**Minimal constraint.** Pin one of the two (for example `phi` from a
baseline Poisson fit, or `alpha0` to the value that the usage prior implies),
or use strongly informative priors. Report both only together with the
second-moment statistic that separates them.

### P6 - the usage rotation needs the structural coefficient

**Statement.** The map `(U, H0, Beta) -> (U H0, softmax(nu0 + U Beta))` is
invariant under `U -> U A`, `H0 -> A^{-1} H0`, `Beta -> A^{-1} Beta` for
`A in GL(k)`. Dropping the `Beta` half changes `eta1` unless `U S Beta = 0`.

*Proof sketch.* `(U A)(A^{-1} H0) = U H0` and `(U A)(A^{-1} Beta) = U Beta`.
The structural effects on `U` (`mu0, gamma, delta`) parameterise the prior
of `U`, not `U` itself, so they are spectators of this symmetry; the
Dirichlet prior breaks it except for permutations.

**Minimal constraint.** If `Beta` is in the model, its gauge must be tied to
`U`'s; otherwise pinning `H0` (P1) already fixes the shared rotation.

### P7 - donor scale is prior-only

**Statement.** `tau_d` does not appear in the likelihood: `partial F /
partial tau_d = 0` exactly, so `e_tau` is a null direction. The prior is a
scale family, `p(delta | tau_d) d(delta)` invariant under
`(delta, tau_d) -> (c delta, c tau_d)`, so `tau_d` is determined only by the
magnitude of `delta` through the prior and has the usual funnel towards
zero.

*Proof sketch.* The generative model has `delta` in `eta0` and `tau_d` only
in the distribution of `delta`. The normal density transforms as
`p(c delta | c tau) c = p(delta | tau)`.

**Minimal constraint.** The hierarchical prior is the constraint. Report
`tau_d` as a posterior hyperparameter, not as data-identified donor
heterogeneity; fix it only for a sensitivity analysis.

### P8 - label switching is the only surviving continuous-scale symmetry

**Statement.** With exchangeable priors the posterior is invariant under
`S_k x S_l`: `H0 -> P0 H0`, `U -> U P0^T`, `psi0 -> P0 psi0`, etc. It is
discrete, so no continuous pin removes it; canonicalise by an ordering
functional or match programmes after the fact.

### P9 - what is identifiable

The following functionals are identifiable from the mean and the usage
softmax, even though the parameters are not:

- `M = U H0 + V dH` and `E[Y] = s M`;
- `m0`, `m1`;
- `row(H) = row([H0; dH])` (from `M` when `W` has full column rank), and
  with orthogonality `row(H0)` and `row(dH)` separately, up to the swap when
  `k = l`;
- `col(W) = col([U V])`;
- contrasts `gamma[j, t] - gamma[j, t']` and `delta[j, g] - delta[j, g']`
  within one connected component (cross-component differences need
  anchoring);
- `H0 H0^T` is **not** invariant; the row space is.

Not identifiable: individual entries of `H0`, `dH`, `U`, `V`, the absolute
levels of `mu0`, `gamma`, `delta`, the split between `gamma` and `delta`
inside a component, `tau_d` from data, and `(alpha0, phi)` separately from
the mean.

## 5. Numerical confirmation

`src/lppr_dag/identifiability_theory.py` builds the expected-data maps of
small instances (`k = 3`, `l = 2`, `T = 2`, two donors, five cells), forms
the central-difference Jacobian, and takes its SVD. The tests assert the
following (all values reproduced by `uv run pytest
tests/test_identifiability_theory.py`).

| Experiment | Instance | Rank | Null | Predicted | Constrained rank |
| --- | --- | --- | --- | --- | --- |
| loading rotation `GL(m)` | `C = G = 5` | 25 | 25 | `m^2 = 25` | 25 pins -> 50 = all |
| rank-deficient loading | `C = 5, G = 7` | 33 | 27 | `m^2 + (G - m) = 25 + 2`; flat residual `1e-11` | - |
| orthogonality | `k = 3, l = 2` | 25 | 25 | exact gauge 13, cross 12, first order 19 | canonical pins -> 50 |
| scale subgroup | `C = 5` | - | - | diagonal residuals `< 1e-10`, simplex kernel 0 (2 at baseline) | - |
| doubly stochastic | `k = 3`, `C = 5, G = 6` | 24 | 9 | `DS(k)` dim 4 of the 9; diagonal violates both simplices | pivot pin |
| structural shift, connected | `T = 2`, 2 groups | 6 | 9 | `r + k(1 + c) = 3 + 6` | correct 9 pins -> 15; naive 9 pins -> 13 |
| structural shift, disconnected | 2 components | 4 | 11 | `r + k(1 + c) = 2 + 9` | correct 11 pins -> 15; naive 9 pins -> 11 |
| usage/structural coupling | `k = 3`, `l = 2` | - | - | coupled `3e-11`, truncated `8e-3` | - |
| concentration/dispersion | `G = 6` | - | - | mean rank 0; variance ratio 0.13; at `alpha = 1e8` rank 1, ratio `4e-9`; pin -> 2 | - |
| donor scale | `k = 3`, 2 groups | 4 | 3 | `e_tau` residual exactly 0 | pin -> 5 |

The residuals of every predicted invariance direction are between `1e-11`
and `5e-10`, i.e. finite-difference noise; the constraint derivatives of
the block-diagonal rotations are `9e-11` while those of the cross rotations
are `0.56`.

## 6. Practical guidance

| Parameter / functional | What you can claim | What you cannot claim | Minimal constraint |
| --- | --- | --- | --- |
| `U`, `H0` | fitted mean, `row(H0)`, `col(U)`, matched programmes | individual loadings or usages, programme order | orthogonality + pivot pin, or annotation prior |
| `dH`, `V` | novel row space, number of novel programmes up to `l` | individual novel programmes, `dH` scale at baseline | orthogonality + spike-and-slab + pin |
| `U`, `H0` rotation | diagonal scale fixed by the simplex | an identified rotation: `DS(k)` is prior-broken | pivot pin on `H0`; the simplex alone leaves `(k-1)^2` directions |
| `mu0`, `gamma`, `delta` | `m0`, contrasts within a component, marker effects | absolute levels, `gamma` vs `delta` inside a component | `d + (1 + c)(k - 1)` pins (one programme full, others orthogonal to the design null), or marker anchoring |
| `nu0`, `gamma1`, `delta1`, `Beta` | `m1`, contrasts, `U Beta` | `Beta` separately from `U` | tie `Beta`'s gauge to `U` |
| `tau_d` | posterior scale of `delta` | data-identified donor heterogeneity | hierarchical prior; report as hyperparameter |
| `alpha0`, `phi` | the marginal count distribution given second moments | either one from the mean alone | pin one or informative priors |
| programme labels | a canonical labelling | the labels of the sampler | order by a functional or match |

## 7. Recommended gauge for the model

1. Keep `dH H0^T = 0` (the orthogonality section) and the spike-and-slab
   novelty prior; together they remove the cross-mixing and the novel-block
   rotation in practice.
2. Keep the simplex on `U` and `V`; it fixes the diagonal loading scale,
   but leaves the `(k - 1)^2` doubly stochastic rotation of P3, which only
   the priors (or a pivot pin on `H0`) break.
3. Keep `mu0 = 0` as the reference level and anchor `gamma` at one cell type
   per component and `delta` at one group per component when reporting
   effects; the sampler may keep the prior-chosen split because the zero
   centred priors make the posterior proper.
4. Report `tau_d`, `alpha0` and `phi` as hyperparameters with their priors,
   not as separately estimated data quantities, unless the second-moment
   model that identifies them is stated.
5. Canonicalise programme labels before summarising any posterior.
