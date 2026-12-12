# E2 - model structure and identifiability

Exploratory results for the four structural hypotheses of the brief. Every
configuration is in `results.json`; this report interprets them and states a
verdict per hypothesis. The panels are synthetic (no data set is needed for
structural questions): a block loading matrix with each gene owned by one
programme, usage from the model's Dirichlet prior around a cell-type driven
mean, negative-binomial counts with library sizes around 400 and dispersion
30. Fits are NUTS, 200 kept draws after 300 warm-up, 2 seeds, target accept
0.9. Recovery is scored after matching exchangeable programme labels.

## H1 - hard spike-and-slab mask directly on H0

Planted `k = 6`; the mask starts all-included and is updated by hard EM
between NUTS runs (3 rounds, 2 seeds). `mask` is the included fraction and
`TP / FP / FN` count mask entries against the planted support.

| fit | H0 cosine | ELPD | mask | TP / FP / FN |
| --- | --- | --- | --- | --- |
| dense, seed 0 | 0.782 | -6364.4 | - | - |
| dense, seed 1 | 0.808 | -6355.6 | - | - |
| masked seed 0, round 0 | 0.794 | -6367.0 | 1.000 | 30 / 150 / 0 |
| masked seed 0, round 1 | 0.865 | -6264.0 | 0.872 | 30 / 127 / 0 |
| masked seed 0, round 2 | **0.978** | **-5954.0** | 0.872 | 30 / 127 / 0 |
| masked seed 1, round 0 | 0.863 | -6274.7 | 0.839 | 26 / 125 / 4 |
| masked seed 1, round 1 | 0.836 | -6253.9 | 0.839 | 26 / 125 / 4 |
| masked seed 1, round 2 | 0.831 | -6277.7 | 0.839 | 26 / 125 / 4 |
| k = 10, round 0 | 0.808 | -6407.3 | 0.523 | 21 / 136 / 9 |
| k = 10, round 1 | 0.790 | -6351.5 | 0.523 | 26 / 131 / 4 |
| k = 10, round 2 | 0.806 | -6309.5 | 0.523 | 26 / 131 / 4 |

**Verdict: yes, the mask helps, but the gain is seed-dependent.** It excludes
13% of the entries at the well-specified k and 48% at the over-specified k
without ever emptying a programme. H0 cosine improves from 0.78-0.81 (dense)
to 0.83-0.98 and ELPD by 78 to 410. The first round is always a no-op: with a
softmax parameterisation every programme keeps positive mass, so an entry is
only excluded once the posterior is already concentrated - the mask
consolidates a concentrated posterior rather than creating one. The second
seed stabilises after one update at 0.84 and loses 4 truly-supported entries,
so the improvement is not uniform. At k = 10 the mask prunes half the entries
and keeps all ten programmes non-empty, with ~100 ELPD gained. The hard-EM
mask is a point estimate, not a posterior over inclusion, and Pareto-k stays
above 0.7 throughout.

## H2 - number of programmes k

Planted `k = 6`; the same panel is fitted at `k = 4, 6, 8, 10`.

| k | mean ELPD (PSIS-LOO) | stability cosine | max Pareto-k | H0 cosine (seeds) |
| --- | --- | --- | --- | --- |
| 4 | -6664.8 | 0.998 | 2.02 | 0.830, 0.844 |
| 6 | **-6344.7** | 0.950 | 3.71 | 0.965, 0.862 |
| 8 | -6656.9 | 0.992 | 1.93 | 0.784, 0.787 |
| 10 | -6604.9 | 0.988 | 1.34 | 0.840, 0.802 |

**Verdict: k = 6 is supported, and it is the only value LOO separates.**
ELPD at the planted value beats every neighbour by 260-320, about three
standard errors of the difference (the per-run SE is ~70), and it also has
the best H0 recovery on one of its two seeds. Stability does not
discriminate: every k is stable at >= 0.95, because two chains at the same k
agree even when the extra programmes are arbitrary. The caveat is the
Pareto-k column: it is above 0.7 for several cells at every k (3.71 at
k = 6), and the effective number of parameters at k = 6 is 186-298, so the
PSIS approximation is strained and the ranking is suggestive, not
certified. The supported range is the point estimate 6; 8 and 10 are
indistinguishable from each other and clearly worse than 6, and 4 is the
worst.

## H3 - annotation-prior scale and shuffled control

`H0` is generated from a sparse annotation prior (`A` is 30 genes x 10
terms, each programme loads on two terms), so there is a truth to recover.
`sd` is the Normal prior scale of `psi` in `DenseAnnotation`.

| configuration | H0 cosine | mean ELPD | psi cosine | term Jaccard |
| --- | --- | --- | --- | --- |
| sd = 0.5 | 0.978 | -5775.2 | -0.364, 0.055 | 0.056, 0.167 |
| sd = 1.0 | **0.983** | -5768.5 | **0.287, 0.272** | **0.444, 0.278** |
| sd = 2.0 | 0.982 | **-5758.2** | -0.058, -0.049 | 0.056, 0.111 |
| shuffled A, sd = 1.0 | 0.916 | -5848.4 | -0.085, -0.220 | 0.111, 0.167 |
| no annotation | 0.964 | -5839.7 | - | - |

**Verdict: the annotation informs only near sd = 1; the scale controls
whether it is the prior or the likelihood that wins.** At sd = 0.5 the prior
shrinks `psi` to zero (cosine ~ 0, Jaccard at chance), at sd = 2.0 the
posterior is too diffuse to pin the terms down (cosine ~ 0), and only at
sd = 1.0 are the planted terms recovered (Jaccard 0.44 / 0.28). The loading
side is less scale-sensitive: every configuration with the true `A` beats
the no-annotation fit on H0 cosine (0.978-0.983 vs 0.964), while the shuffled
control loses that advantage (0.916). The ELPD differences (60-90) are at
best one standard error of the difference (per-run SE ~ 70) and Pareto-k is
above 0.7 in every configuration, so the predictive evidence is weak; the
`psi` recovery is the discriminating signal. The scale must be tuned for the
weights themselves to be interpretable.

## H4 - cell type latent versus observed

Planted usage with three cell types. `gamma` is compared after double
centring (its identifiable interaction) and component matching; the observed
and latent fits share the same M-step code.

| configuration | ARI | gamma cosine | ELBO |
| --- | --- | --- | --- |
| observed labels, planted U | 1.000 | 0.997 | 1698.7 |
| latent mixture, planted U | 0.957 | 0.997 | 1700.4 |
| permuted labels, planted U | - | 0.556 | 744.9 |
| NUTS fit on counts (observed labels) | - | 0.274 | - |
| latent mixture on NUTS posterior-mean U | 1.000 | 0.359 | 947.6 |

**Verdict: a latent cell type does not change gamma identifiability; the
bottleneck is the estimation of U.** Given clean usage the mixture recovers
the planted types (ARI 0.957) and gamma as well as the observed-label model
(0.997 both); the only extra symmetry is the `t! = 6` permutation gauge,
which the matching removes. Feeding the same mixture the NUTS posterior-mean
U keeps the type clustering perfect (ARI 1.0) but degrades gamma to 0.359,
and the full NUTS fit with observed labels reaches only 0.274. The shrinkage
of U towards its Dirichlet mean, not the observation of t, is what limits
gamma - consistent with the workflow record's "gamma is weakly identified".
A companion sweep (`mixture_gauge.py`, recorded under `h4_gauge`) shows that
the mixture ELBO keeps rising with the number of components (it cannot select
the number of types) while ARI peaks sharply at the true 3:

| mixture size | ARI | components used | ELBO | gamma cosine |
| --- | --- | --- | --- | --- |
| 1 | 0.000 | 1 | 613.9 | 0.514 |
| 2 | 0.658 | 2 | 1567.2 | 0.879 |
| 3 | **0.957** | 3 | 1700.4 | **0.997** |
| 4 | 0.745 | 4 | 1713.1 | 0.953 |
| 5 | 0.614 | 5 | 1722.1 | 0.975 |
| 8 | 0.390 | 8 | 1737.7 | 0.987 |

An over-specified mixture overfits confidently: the ELBO prefers 8 components
while the type recovery is best at 3.

## Cross-cutting

- The loading side of the model is well behaved: H0 cosine 0.78-0.98 with no
  divergences in any of the recorded fits.
- The number of programmes and the annotation scale are the two knobs where a
  criterion (LOO, term recovery) exists; the cell-type treatment is not one
  of them, because its damage is downstream of U.
- PSIS-LOO's Pareto-k is the recurring weak point: the model's predictive
  tails are heavy enough that the importance-sampling proxy is unreliable
  even when its ranking is right.

## Limits

This is an exploration, not a workflow gate. Every claim rests on one
synthetic panel per hypothesis and two NUTS chains (one for H4), so no SBC,
no posterior predictive check and no multi-chain R-hat are reported; the
divergence counts are zero but that is not a convergence proof. PSIS-LOO is
the only predictive criterion and its Pareto-k diagnostics fail in most
cells, which is why the H2 and H3 verdicts lean on recovery metrics as well.
The H4 mixture fits treat the usage matrix as observed, so they isolate the
cell-type question from the joint (U, t) inference a full model would need.
The real data sets were not touched: the structural questions above do not
need them, and they stay out of git.
