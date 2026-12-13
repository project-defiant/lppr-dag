# Shared low-rank programme interactions on Tahoe-100M

Subset: 572 rows of 12 conditions from 5 plates (['plate4', 'plate5', 'plate6', 'plate7', 'plate8']); k = 12 programmes. Folds: 4 stratified within condition; exact leave-one-fold-out elpd.

Sampler: {'draws': 100, 'warmup': 200, 'target_accept': 0.99, 'seed': 0} (draws, warmup, target acceptance, seed).

The interaction is `Delta_p = Q L C_p Q^T` added to the shared response, with a horseshoe on the scores of each perturbation and an estimated global scale.

**Reading the comparison:** higher elpd is better. A paired difference is written as `first - second`, so a positive value favours the first model; the verdict is 'no evidence' unless the difference exceeds two standard errors.

## Exact LOO comparison

| model | elpd | per-fold | seconds | peak RSS (MB) |
|---|---|---|---|---|
| diag | 41813.71 | 10376.6, 10583.6, 10306.8, 10546.7 | 269 | 72 |
| full | 41788.28 | 10374.2, 10581.8, 10301.0, 10531.3 | 166 | 72 |
| shared:1 | 42147.29 | 10374.5, 10784.4, 10463.7, 10524.7 | 536 | 74 |
| shared:2 | 42423.74 | 10531.9, 10821.3, 10302.1, 10768.4 | 563 | 75 |
| shared:3 | 42559.63 | 10597.7, 10847.3, 10303.3, 10811.4 | 603 | 76 |

### Paired differences against M3 (full response)

- diag - full: +25.43 (se 12.51) - favours diag at two standard errors
- shared:1 - full: +359.01 (se 217.11) - no evidence
- shared:2 - full: +635.47 (se 223.72) - favours shared:2 at two standard errors
- shared:3 - full: +771.35 (se 258.60) - favours shared:3 at two standard errors

### Paired differences against M2 (diagonal response)

- full - diag: -25.43 (se 12.51) - favours diag at two standard errors
- shared:1 - diag: +333.59 (se 223.96) - no evidence
- shared:2 - diag: +610.04 (se 221.42) - favours shared:2 at two standard errors
- shared:3 - diag: +745.92 (se 256.54) - favours shared:3 at two standard errors

## Rank selection

- selected rank: 3

## Synergy readout

Perturbations: 0 = (R)-Verapamil (hydrochloride)@0.05, 1 = Anethole trithione@5, 2 = Bisoprolol (hemifumarate)@0.5, 3 = Dapagliflozin ((2S)-1,2-propanediol, hydrate)@0.5, 4 = Fenofibrate@0.05, 5 = Hexylresorcinol@0.05, 6 = Macitentan@0.05, 7 = Pasireotide (acetate)@0.5, 8 = Raltitrexed@5, 9 = Salicylic acid@5, 10 = Tirabrutinib@0.5, 11 = crizotinib@0.5.

3 chains per scale ({'draws': 200, 'warmup': 400, 'target_accept': 0.99, 'seed': 100}), pooled exactly. tau is the horseshoe global scale; R-hat and bulk ESS are rank-normalised split diagnostics on log tau across the chains. The interaction summary pools the chains of one scale.

| scale | tau median [95%] | R-hat | bulk ESS | max \|interaction\| | top entries excluding 0 | divergences |
|---|---|---|---|---|---|---|
| estimated | 1.91e-21 [9.76e-135, 0.0586] | 2.947 | 3 | 0.0837 | 0/10 | 58 |
| 0.1 | 0.1 [0.1, 0.1] | - | - | 0.197 | 6/10 | 61 |
| 0.03 | 0.03 [0.03, 0.03] | - | - | 0.0839 | 0/10 | 263 |

Per-chain max |interaction| (the pooled value above is the mean over the pooled draws, not the mean of these):

- `estimated`: [4.8e-48, 0.251, 1.13e-06]
- `0.1`: [0.572, 0.131, 0.205]
- `0.03`: [0.2, 0.115, 3.48e-05]

### Strongest entries at scale `estimated`

| perturbation | source l | outcome j | interaction | 95% interval |
|---|---|---|---|---|
| 10 | 8 | 8 | -0.0837 | [-0.2798, +0.0000] |
| 10 | 8 | 2 | +0.0782 | [-0.0000, +0.2653] |
| 3 | 8 | 8 | -0.0739 | [-0.2531, +0.0000] |
| 11 | 8 | 8 | -0.0731 | [-0.2466, +0.0000] |
| 3 | 8 | 2 | +0.0690 | [-0.0000, +0.2367] |
| 11 | 8 | 2 | +0.0684 | [-0.0000, +0.2314] |
| 10 | 8 | 4 | +0.0603 | [-0.0000, +0.2050] |
| 3 | 8 | 4 | +0.0534 | [-0.0000, +0.1826] |
| 11 | 8 | 4 | +0.0529 | [-0.0000, +0.1779] |
| 10 | 8 | 11 | -0.0462 | [-0.1569, +0.0000] |

### Strongest entries at scale `0.1`

| perturbation | source l | outcome j | interaction | 95% interval |
|---|---|---|---|---|
| 11 | 8 | 5 | +0.1971 | [-0.0022, +0.5794] |
| 10 | 8 | 5 | +0.1953 | [-0.0018, +0.6369] |
| 3 | 8 | 5 | +0.1867 | [+0.0089, +0.5707] |
| 9 | 8 | 5 | -0.1456 | [-0.4563, +0.0023] |
| 3 | 8 | 8 | -0.1352 | [-0.2287, -0.0527] |
| 3 | 7 | 9 | +0.1174 | [-0.0019, +0.2889] |
| 6 | 7 | 9 | -0.1153 | [-0.2706, -0.0207] |
| 11 | 6 | 11 | -0.1145 | [-0.3252, -0.0137] |
| 8 | 8 | 5 | -0.1134 | [-0.4393, -0.0008] |
| 9 | 8 | 8 | +0.1099 | [+0.0565, +0.1896] |

### Strongest entries at scale `0.03`

| perturbation | source l | outcome j | interaction | 95% interval |
|---|---|---|---|---|
| 7 | 7 | 2 | -0.0839 | [-0.2686, +0.0000] |
| 7 | 10 | 2 | +0.0724 | [-0.0000, +0.2120] |
| 6 | 7 | 2 | -0.0539 | [-0.2167, +0.0058] |
| 6 | 7 | 8 | +0.0526 | [-0.0177, +0.1344] |
| 0 | 1 | 2 | -0.0492 | [-0.1641, +0.0000] |
| 1 | 6 | 11 | +0.0480 | [-0.0000, +0.1417] |
| 6 | 7 | 9 | -0.0463 | [-0.0959, +0.0000] |
| 5 | 10 | 2 | +0.0430 | [-0.0087, +0.1998] |
| 5 | 10 | 8 | -0.0420 | [-0.1023, +0.0000] |
| 8 | 8 | 8 | +0.0419 | [-0.0024, +0.1832] |

## Interpretation

The rank grid selects r = 3. At the estimated scale the tau posterior is 1.91e-21 [9.76e-135, 0.0586] (R-hat 2.95, ESS 3) and the interaction is max |interaction| = 8.4e-02. At fixed scales the interaction is prior-conditional: the largest is at scale 0.1 (max |interaction| = 0.197, 6/10 top entries exclude zero). The LOO gain of the shared parameterisation over M3 (+771.4, se 258.6) is about the shared low-rank response, which regularises the per-perturbation response matrix; it is not evidence that the interaction scores are non-zero. The readout magnitudes are set by the prior scale, so only their structure is interpretable, and the fixed-scale summaries are illustrations, not data-selected values.
