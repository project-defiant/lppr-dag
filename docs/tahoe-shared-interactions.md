# Shared low-rank programme interactions on Tahoe-100M

Subset: 572 rows of 12 conditions from 5 plates (['plate4', 'plate5', 'plate6', 'plate7', 'plate8']); k = 12 programmes. Folds: 4 stratified within condition; exact leave-one-fold-out elpd.

Sampler: {'draws': 100, 'warmup': 200, 'target_accept': 0.99, 'seed': 0} (draws, warmup, target acceptance, seed).

The interaction is `Delta_p = Q L C_p Q^T` added to the shared response, with a horseshoe on the scores of each perturbation and an estimated global scale.

## Exact LOO comparison

| model | elpd | per-fold | seconds | peak RSS (MB) |
|---|---|---|---|---|
| diag | 41813.71 | 10376.6, 10583.6, 10306.8, 10546.7 | 269 | 72 |
| full | 41788.28 | 10374.2, 10581.8, 10301.0, 10531.3 | 166 | 72 |
| shared:1 | 42147.29 | 10374.5, 10784.4, 10463.7, 10524.7 | 536 | 74 |
| shared:2 | 42423.74 | 10531.9, 10821.3, 10302.1, 10768.4 | 563 | 75 |
| shared:3 | 42559.63 | 10597.7, 10847.3, 10303.3, 10811.4 | 603 | 76 |

### Paired differences against M3 (full response)

- diag: +25.43 (se 12.51) - evidence at the two-standard-error rule
- shared:1: +359.01 (se 217.11) - no evidence
- shared:2: +635.47 (se 223.72) - evidence at the two-standard-error rule
- shared:3: +771.35 (se 258.60) - evidence at the two-standard-error rule

### Paired differences against M2 (diagonal response)

- full: -25.43 (se 12.51) - evidence at the two-standard-error rule
- shared:1: +333.59 (se 223.96) - no evidence
- shared:2: +610.04 (se 221.42) - evidence at the two-standard-error rule
- shared:3: +745.92 (se 256.54) - evidence at the two-standard-error rule

## Rank selection

- selected rank: 3

## Synergy readout

Perturbations: 0 = (R)-Verapamil (hydrochloride)@0.05, 1 = Anethole trithione@5, 2 = Bisoprolol (hemifumarate)@0.5, 3 = Dapagliflozin ((2S)-1,2-propanediol, hydrate)@0.5, 4 = Fenofibrate@0.05, 5 = Hexylresorcinol@0.05, 6 = Macitentan@0.05, 7 = Pasireotide (acetate)@0.5, 8 = Raltitrexed@5, 9 = Salicylic acid@5, 10 = Tirabrutinib@0.5, 11 = crizotinib@0.5.

Full-data fit at the selected rank (shared:3:0.1), 371 s, peak RSS 77 MB, 14 divergences. `interaction[p, j, l]` is the extra change of programme `j` caused by the state along programme `l` in perturbation `p`; the score is the Frobenius norm. Intervals are equal-tailed 95% posterior intervals.

| perturbation | score | 95% interval |
|---|---|---|
| 0 | 0.3999 | [0.2808, 0.5395] |
| 1 | 0.5049 | [0.3876, 0.6848] |
| 2 | 0.3061 | [0.2215, 0.4048] |
| 3 | 0.9034 | [0.7628, 1.0659] |
| 4 | 0.4031 | [0.2872, 0.5750] |
| 5 | 0.5072 | [0.3295, 0.7146] |
| 6 | 0.4946 | [0.4047, 0.6162] |
| 7 | 0.5949 | [0.4907, 0.7801] |
| 8 | 0.4993 | [0.2464, 0.7237] |
| 9 | 0.5694 | [0.4476, 0.7054] |
| 10 | 0.8373 | [0.7290, 0.9604] |
| 11 | 0.9442 | [0.7666, 1.1750] |

| perturbation | source l | outcome j | interaction | 95% interval |
|---|---|---|---|---|
| 10 | 8 | 5 | +0.5715 | [+0.5018, +0.6551] |
| 11 | 8 | 5 | +0.5070 | [+0.4150, +0.6057] |
| 3 | 8 | 5 | +0.5012 | [+0.4043, +0.6031] |
| 9 | 8 | 5 | -0.3807 | [-0.4756, -0.2946] |
| 3 | 7 | 5 | -0.3646 | [-0.5847, -0.1195] |
| 8 | 8 | 5 | -0.3301 | [-0.4824, -0.1698] |
| 11 | 7 | 5 | -0.2858 | [-0.4432, -0.1529] |
| 5 | 8 | 5 | -0.2589 | [-0.3879, -0.1446] |
| 3 | 7 | 9 | +0.2534 | [+0.1908, +0.3014] |
| 7 | 8 | 5 | -0.2399 | [-0.3410, -0.1671] |

## Interpretation

The rank grid selects r = 3. The strongest entries are on perturbation 11 (max |interaction| = 5.72e-01; 10 of 10 strongest entries have a 95% interval excluding zero) and perturbation 11's synergy score is 0.944 against 0.306-0.903 for the others. The estimated-scale fit against M3 gives +771.4 (se 258.6) in exact LOO. The readout is at the fixed horseshoe scale 0.1, not the estimated one: the estimated-scale full-data fit collapsed the interaction to zero, so the fixed scale is a sensitivity check, not a data-selected value.
