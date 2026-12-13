# R4 - Translational biologist review

**Scope.** LPPR-DAG (`manuscript/`, `docs/comparator-benchmark.md`, `docs/annotation.md`) and the earlier LPPR PoC (`docs/decision-memo.md`, `docs/benchmark-report.md`, `docs/trait-linkage-results.md`, `docs/trait-prioritisation-results.md`, `docs/donor-heterogeneity.md`, `docs/k562-benchmark.md`, `docs/selectivity-map.md`, `docs/state-targeting.md`), plus the project wiki. Material was read only; this file is the only output.

**Verdict: not-yet-useful** for drug-target discovery. It is a careful methods/identifiability study with one calibrated mechanism-level result, but it produces no target, direction, disease context or validated safety signal that a target team could act on.

---

## What the work actually delivers against a target-discovery checklist

| Deliverable | What exists | Translational assessment |
|---|---|---|
| Target prioritisation | Trait-anchored programme effects and gene ranks for MCH and SLE (PoC, issue 14) | Not usable: no credible set concentrates, no colocalisation passes, and the ranking disagrees with L2G and does not recover canonical genes (see C2) |
| Mechanism | Level-1 programme response with donor random effects; novel-programme model | The only genuinely calibrated piece: LODO 128.29 vs 19.10 for the best baseline, donor sign-flip p = 0.0117. It describes a response, not a disease mechanism |
| Direction | Direction probability from posterior draws; coloc-gated propagation | Gate propagates 0 of 12 K562 programmes and 0 of 6 Kang programmes; direction is never propagated on real data |
| Safety / selectivity | K562 spillover map, growth-arrest classes, compound therapeutic-window margin | Exploratory and cell-line bound; the ranking is prior/membership-driven (control-reference ranking agrees with the centroid ranking at Spearman 0.803) |
| Disease context | None in LPPR-DAG; MCH/SLE GWAS only in the PoC | Missing. K562 (CML line) and Kang IFN-beta PBMC are not disease models |
| Donor variability | Hierarchical donor effects in LPPR-DAG; donor-heterogeneity model in the PoC | Measured but not resolved: LODO gives no evidence for heterogeneity (paired delta -65.30, se 34.03, 8 donors), no donor flagged, and the heterogeneous programmes are not the disease-relevant ones |

---

## Severity-ranked findings

### Critical

**C1. LPPR-DAG has no disease layer at all; it is a methods paper on cell lines.**
The manuscript is about geometry, priors, identifiability and novel-programme recovery on the Kang IFN-beta PBMC panel and synthetic data. The only trait-anchored work is in the earlier LPPR PoC, whose own decision memo is **NO-GO** as an Open Targets evidence source (level 1 GO, level 2 CONDITIONAL, level 3 NO-GO). A target discovery team reading LPPR-DAG alone would get no target, no trait, no direction and no disease context.

**C2. The gene -> programme -> trait chain fails its own positive controls on real data.**
No credible set concentrates: `alpha_max` is 0.0051 (K562 GATA1), 0.0053 (K562 KLF1) and 0.13 (Kang IFN-beta), with 95% sets of 193, 193 and 12-81 genes. Colocalisation propagates 0 of 12 K562 programmes and 0 of 6 Kang programmes. The canonical HBA1/MCH chain is not credible (HBA1 PIP 0.024, chain interval spans zero). For SLE, TYK2 gets LPPR z = 0, rank 2872, direction probability 0.000, while L2G ranks it 1 with score 0.957. A target-discovery method that misses the textbook positive controls cannot be trusted on novel ones.

**C3. What looks biological is largely cell-line or generic-stimulation artefact.**
K562 is a CML line whose dominant programmes are haemoglobin and cell cycle; the haemoglobin programme is a cell identity feature, not a disease mechanism. Kang IFN-beta is a generic interferon stimulation of PBMCs. The cross-context transfer result is decisive: the K562 response signature has cosine -0.35 in Kang and 0.16 in sci-Plex compounds, i.e. the response does not port across contexts. The one "real biology" test in the novel-programme work is flat: ISG AUROC 0.753 for all three feasible arms (H0 projection, sequential NMF, unconstrained kernel), and the ISG signal itself is weak (AUROC 0.61). Donor variability is small relative to the shared effect (`tau_response` 0.014 [0.010, 0.019]) and not supported by LODO.

### Important

**I1. It does not sit alongside L2G or MAGMA; it disagrees with them.**
MCH: Spearman of |z| vs L2G 0.067, top-100 Jaccard 0.005. SLE: Spearman -0.302, top-100 Jaccard 0.006. MAGMA global correlation is -0.000 (MCH) and 0.080 (SLE); only rank-level AUC on strong genes is high (0.984 / 0.999), which is a weak claim because the LPPR z is a single lead-variant estimate with winner's curse. Against Open Targets L2G - a mature, benchmarked gene-level product - there is no demonstrated added value and no head-to-head beyond this descriptive comparison.

**I2. There is no demonstrated edge over perturbation baselines, and the new comparator benchmark excludes LPPR-DAG itself.**
On the identified K562 centroid reference, Ota-style per-programme regression beats LPPR on held-out RMSE (0.066 vs 0.074) and effect recovery (0.635 vs 0.532). The LPPR-DAG comparator benchmark runs CellOT, CellCap, CINEMA-OT and D-SPIN on a shared Kang split (CINEMA-OT best, shift correlation 0.77) but does not score the paper's own model on that split. The paper therefore positions its competitors relative to each other, not itself relative to them.

**I3. Donor variability is measured but not resolved, so it cannot yet support responder or safety hypotheses.**
The donor-heterogeneity model passes SBC and planted checks, but exact LODO shows no evidence that heterogeneous beats homogeneous (64.11 vs 129.40, paired delta -65.30, se 34.03), no donor survives Bonferroni, and the SLE rank correlation between heterogeneity and disease effect is -0.086 over six programmes. Eight donors and sixteen pseudobulks are simply too few. The descriptive observation that the interferon programme carries the strongest SLE signal while not being the most heterogeneous is a null, not a finding.

**I4. Safety/selectivity is exploratory and context-bound.**
The spillover map classifies K562 perturbations as target-specific, toxicity-dominated or growth-arrested and computes a compound therapeutic margin. But the LPPR ranking agrees with Ota at Spearman 0.676 (top-10 overlap 5/10), the control-reference negative control still agrees at 0.803, and the top target (RPS3) is toxicity-dominated. It is a screen, not a safety claim, and it is K562-only.

**I5. The novel-programme component adds nothing on the one real biological test.**
The joint model beats sequential NMF decisively on exact LOO (323/330 folds, +563 nats) but the ISG AUROC is identical across arms, the constrained kernel is infeasible on dense real H0, and the novelty prior does not reliably break the H0/dH rotation (2 of 5 seeds). The comparison is solid on simulation and inconclusive-to-negative on real biology.

### Minor

**M1. Pathway interpretability is not demonstrated on real data.**
The Reactome/GO annotation prior recovers planted terms only near its tuned scale (`sd` = 1.0; Jaccard 0.444 and 0.278), and every configuration has Pareto-k > 0.7. No real-data enrichment readout of discovered programmes is reported, and Reactome/GO are pathway ontologies, not disease ontologies - they cannot supply disease context on their own.

**M2. Several documented approximations would each be material in a disease setting.**
The H basis drifts across IFN-beta treatment (2.13x the same-condition null at k = 10), so cross-condition projection is unsafe; gene instruments are lead variants, not eQTL/pQTL; coloc is a gene-level approximation with a fixed effect prior; and the trait side is a fixed-effect GLS projection with no predictive density for model comparison.

**M3. The genuinely reusable assets are the level-1 model, the identifiability results and the benchmark discipline.**
The calibrated programme response with donor-level inference, the honest negative results (triangular pin is not a gauge; fixing U overfits; the novelty prior does not break rotation), and the comparator benchmark are worth preserving. They are a foundation for a disease-context study, not a target-discovery product.

---

## Is the honest negative result itself useful?

Yes - more useful than most of the positive claims, if framed correctly. It establishes an **identifiability ceiling** for programme-level perturbation data:

> At programme level, perturbation response is identifiable and can be calibrated against donors; at gene level, one perturbation with k programme observations cannot be deconvolved into a credible causal gene set; and the programme -> trait step cannot be validated without variant-level colocalisation. The ceiling is a property of the design (observations per perturbation, cell context), not only of the model.

That is a real contribution to an Open Targets-style portfolio because it is a *reason not to invest yet* in programme-level mediation as an evidence source, with a named failure mode and a minimal design change that would move the ceiling. It is also a useful benchmark artefact: the comparator numbers (CINEMA-OT > D-SPIN > CellOT > CellCap on held-out shift recovery) and the reproducible negative results are things the field can build on. The framing should be "we tested whether programme DAGs can deliver target-grade evidence and they cannot yet; here is exactly where it breaks and what would fix it", not "we built a target-discovery model".

---

## Recommendations to make it useful

1. **Anchor in disease context and make the positive controls a gate.** Use disease-relevant primary or iPSC-derived cell types from case/control donors, and require the pipeline to recover HBA1/MCH, TYK2/SLE, IRF5 and STAT4 before it is allowed to nominate anything novel. Compare against L2G and MAGMA on the same loci, with variant-level colocalisation (eQTL/pQTL + GWAS, shared LD) rather than the current gene-level approximation.

2. **Either make gene-level attribution identifiable or stop claiming it.** Increase observations per perturbation (guide-level replication, multiple cell states, more donors) and use correlation-aware credible sets; if that is not feasible, re-scope the product to programme-level mediator hypothesis generation with explicit uncertainty, and say so. The current 193-gene credible sets are not a discovery output.

3. **Validate direction and donor robustness independently.** Replicate the programme -> trait direction in an external donor cohort, check eQTL/pQTL sign concordance, and perturb the top programme genes in the disease-relevant cell type. Fix the H-basis drift gate before any cross-condition reuse, pre-register the colocalisation threshold, and include LPPR-DAG itself in the comparator benchmark so its edge (or lack of one) is measured on the same split as CellOT, CellCap, CINEMA-OT and D-SPIN.
