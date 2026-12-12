# DAG design - full Bayesian model of programme-structured expression

Status: draft v0.1 (2026-12-12). This document is the design authority for the model;
the PRD lives in the Knowledgebase wiki.

## 1. Purpose

Explain gene expression as a mixture of interpretable programmes, separating:

- **baseline programmes** `H0` discovered from control cells, with per-cell usage `U`;
- **novel programmes** `dH` that appear only after perturbation, with usage `V`;
- the structured effects of **perturbation** `p`, **donor** `d` and **cell type** `t`
  on both `U` and `V`;
- **annotation priors** that tie programme loadings to Reactome (Open Targets) and
  GO gene sets.

The DAG exists so that every conditional independence claim, and therefore every
identifiability claim, is written down before inference.

## 2. Nodes

Observed (shaded):

| Node | Meaning |
| --- | --- |
| `Y[c,g]` | UMI count, cell c, gene g |
| `s[c]` | size factor / offset |
| `d[c]` | donor |
| `t[c]` | cell type (observed; latent variant later) |
| `p[c]` | perturbation (0 = baseline) |
| `b[c]` | batch / technical covariate |
| `A[g,a]` | annotation matrix: Reactome pathway and GO term membership |

Latent (unshaded):

| Node | Meaning |
| --- | --- |
| `H0[k,g]` | baseline programme loadings, k programmes |
| `dH[l,g]` | novel programme loadings, l programmes |
| `U[c,k]` | baseline usage |
| `V[c,l]` | novel usage (structural zero when `p = 0`) |
| `delta[d,p,k]` | donor x perturbation effect on baseline programme k |
| `gamma[k,t]` | cell-type effect on programme k |
| `psi[k,a]` | annotation -> programme loading weights |
| `tau_d` | donor-heterogeneity scale for `delta` |
| `phi` | dispersion / concentration parameters |

## 3. Generative model (edges)

```
d ----> U          donor baseline
t ----> U          cell-type baseline
p ----> U          perturbation effect on baseline programmes
b ----> U          technical covariates

d ----> V          donor-specific novel response
t ----> V          cell-type-specific novel response
p ----> V          perturbation induces novel programmes (V = 0 if p = 0)
U ----> V          state-dependent response (optional edge; the LPPR B matrix)

H0 ---> Y          baseline programmes
dH ---> Y          novel programmes
U  ---> Y          usage weights
V  ---> Y          novel usage weights
s  ---> Y          offset

A ----> psi -------> H0, dH     annotation prior on loadings
tau_d -> delta ----> U, V      hierarchical donor effects
gamma -> U, V                 cell-type effects
```

Generative form:

```
Y[c,g] ~ NegBinomial(s[c] * mu[c,g], phi)
mu[c,g] = sum_k U[c,k] H0[k,g] + sum_l V[c,l] dH[l,g]
U[c,:] ~ Dirichlet(alpha0 * m0[c,:])
m0[c,j] = softmax(mu0_j + gamma[j,t[c]] + delta[d[c],p[c],j] + b[c] . zeta[:,j])
V[c,:] ~ (p[c] == 0) ? 0 : Dirichlet(alpha1 * m1[c,:])
m1[c,l] = softmax(nu0_l + gamma1[l,t[c]] + delta1[d[c],p[c],l] + U[c,:] . Beta[:,l])
log H0[k,g] = phi0_k + sum_a psi0[k,a] A[g,a] + eps0[k,g]      eps0 ~ spike-and-slab
log dH[l,g] = phi1_l + sum_a psi1[l,a] A[g,a] + eps1[l,g]      eps1 ~ spike-and-slab
delta[d,p,j] ~ Normal(0, tau_d^2)   (partial pooling across donors)
tau_d ~ HalfNormal(...)
```

## 4. Conditional independencies and identifiability

The DAG implies:

- At baseline (`p = 0`, `V = 0`), `Y` depends on `U` and `H0` only. So `H0` is
  identified from controls, up to the standard NMF scale/rotation.
- In perturbed cells, `[H0 dH]` and `[U V]` have a joint rotation
  non-identifiability unless the novel part is constrained. Three options:
  1. **orthogonality**: `dH H0^T = 0`, so "novel" means orthogonal by definition;
  2. **novelty prior**: spike-and-slab on `dH` entries with a prior favouring genes
     not already loading on `H0`;
  3. **sequential**: freeze `H0`, project treated cells, discover `dH` on the residual.
  Recommendation: 1 + 2 jointly (constraint plus prior), with 3 as the fast baseline.
- `delta[d,p,j]` is separable from `gamma[j,t]` only if every donor contains every
  cell type; otherwise use a sparse `gamma` anchored on marker genes.
- The annotation weights `psi` are identified from within-programme gene
  enrichment; guard against annotation confounding (a programme dominated by
  mitochondrial genes would load on every oxidative term).

## 5. Inference strategy

Stage the model so each stage is a testable unit:

1. **Baseline**: `H0`, `U` with annotation priors, on control cells. NUTS or
   collapsed variational; posterior predictive checks per cell type and donor.
2. **Novel**: residual of treated cells after projecting on `H0`; `dH`, `V`
   with the orthogonality/novelty constraint. Compare against sequential NMF.
3. **Structured effects**: compositional regression of `U`, `V` on `p`, `d`, `t`
   (this is the LPPR level-1 model, reused), with `delta` hierarchical.
4. **Annotation**: estimate `psi` per programme, report Reactome/GO enrichment
   with intervals, and check for confounding.

Every stage records the seven-step Bayesian workflow gate
(prior predictive, fake data, SBC, PPC, diagnostics, exact LOO, prior sensitivity).

## 6. Data reuse

- Frozen gene order and projection convention from the LPPR repo
  (`config/projection.yaml`).
- Prepared K562 / Kang / sci-Plex / Tahoe artifacts (git-ignored in the old
  worktrees, copied read-only or addressed through a shared data root).
- Reactome pathways: Open Targets Platform data (DuckDB) or the Reactome download,
  with checksums. GO: the gene ontology release used by Open Targets.

## 7. Open decisions

- Novel-programme constraint: orthogonality + novelty prior vs sequential (see §4).
- Count likelihood: negative binomial per gene vs Poisson with a cell-level random
  effect (overdispersion source).
- Cell type observed vs latent in the first milestone.
- How many programmes k, l: selected by exact LOO or by a stable-clustering rule.
