# The DAG

LPPR-DAG is a staged Bayesian model of programme-structured expression. Its
design authority is the directed acyclic graph: every conditional
independence claim, and therefore every identifiability claim, is written
down before inference. This page reproduces the graph, the node table and the
generative equations of `docs/dag.md`; the full identifiability theory is in
`docs/identifiability-theory.md` in the repository.

## The graph

Shaded (observed) nodes are grouped separately from the latent ones. An edge
means "is a parent of" in the generative model.

```mermaid
flowchart LR
  subgraph observed["Observed"]
    Y["Y[c,g] counts"]
    s["s[c] size factor"]
    d["d[c] donor"]
    t["t[c] cell type"]
    p["p[c] perturbation"]
    b["b[c] batch"]
    A["A[g,a] annotations"]
  end

  subgraph latent["Latent"]
    H0["H0[k,g] baseline loadings"]
    dH["dH[l,g] novel loadings"]
    U["U[c,k] baseline usage"]
    V["V[c,l] novel usage"]
    delta["delta[d,p,k] donor x perturbation"]
    gamma["gamma[k,t] cell type"]
    psi["psi[k,a] annotation weights"]
    tau["tau_d donor scale"]
    phi["phi dispersion"]
  end

  d --> U
  t --> U
  p --> U
  b --> U

  d --> V
  t --> V
  p --> V
  U --> V

  H0 --> Y
  dH --> Y
  U --> Y
  V --> Y
  s --> Y
  phi --> Y

  A --> psi
  psi --> H0
  psi --> dH
  tau --> delta
  delta --> U
  delta --> V
  gamma --> U
  gamma --> V
```

The novel usage is structurally zero at baseline: `V = 0` whenever `p = 0`,
so the `V -> Y` edge is inactive in control cells. The edge `U -> V` is
optional - it is the LPPR level-1 response matrix `Beta` - and `p -> Y` does
not exist: perturbation acts on expression only through programme usage.

## Nodes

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

## Generative equations

$$
\begin{aligned}
Y_{cg} &\sim \mathrm{NegBinomial}\bigl(s_c\,\mu_{cg},\ \phi\bigr),\\
\mu_{cg} &= \sum_k U_{ck}\, H_{0,kg} + \sum_l V_{cl}\, dH_{lg},\\
U_{c,:} &\sim \mathrm{Dirichlet}\bigl(\alpha_0\, m_{0,c,:}\bigr),\\
m_{0,cj} &= \mathrm{softmax}\bigl(\mu_{0j} + \gamma_{j,t_c} + \delta_{d_c,p_c,j} + b_c \cdot \zeta_{:,j}\bigr),\\
V_{c,:} &\sim \begin{cases} 0 & p_c = 0\\ \mathrm{Dirichlet}\bigl(\alpha_1\, m_{1,c,:}\bigr) & \text{otherwise}\end{cases},\\
m_{1,cl} &= \mathrm{softmax}\bigl(\nu_{0l} + \gamma_{1,l,t_c} + \delta_{1,d_c,p_c,l} + U_{c,:}\cdot \beta_{:,l}\bigr),\\
\log H_{0,kg} &= \phi_{0k} + \sum_a \psi_{0,ka}\, A_{ga} + \epsilon_{0,kg}, \qquad \epsilon_0 \sim \text{spike-and-slab},\\
\log dH_{lg} &= \phi_{1l} + \sum_a \psi_{1,la}\, A_{ga} + \epsilon_{1,lg}, \qquad \epsilon_1 \sim \text{spike-and-slab},\\
\delta_{d,p,j} &\sim \mathrm{Normal}\bigl(0, \tau_d^2\bigr),\\
\tau_d &\sim \mathrm{HalfNormal}(\cdot).
\end{aligned}
$$

The loadings are on the log scale and enter through a softmax over
programmes, so every `H0` column sums to one (the column-L1 scale
constraint). `delta` is partially pooled across donors, `tau_d` is its
hierarchical scale, and the spike-and-slab on `epsilon` is the novelty /
sparsity prior on the loadings.

## What the DAG buys

- **The mediation assumption is explicit.** Perturbation, donor, cell type
  and batch act on expression through the usage compositions `U` and `V`
  (and, for the annotation prior, through the loadings). There is no
  `p -> Y` edge, so a "direct" perturbation effect is not in the model by
  construction; it can only appear as a change in programme usage.
- **The rotation gauge is visible.** The likelihood depends on `U` and `H0`
  only through the product `U H0`, so
  `(U, H0) -> (U R^{-1}, R H0)` leaves the mean unchanged for any invertible
  `R`: a `GL(k)` gauge. The Dirichlet prior on `U` and the column-L1
  constraint on `H0` fix the diagonal scale, but they do not fix the whole
  rotation. Orthogonality (`dH H0^T = 0`) removes the cross-block rotations,
  and the spike-and-slab novelty prior separates the novel block in practice.
  Programme labels are still exchangeable (label switching), so every
  posterior summary is computed after a label-invariant canonicalisation.
- **What is identifiable is stated in advance.** The fitted mean
  `U H0 + V dH`, the programme row spaces, contrasts of `gamma` and `delta`
  within a connected component, and the softmax means `m0`, `m1` are
  identifiable; individual loadings and usages, absolute effect levels and
  the split between `gamma` and `delta` are not. The propositions, proofs and
  numerical confirmation (P1-P9) are in `docs/identifiability-theory.md`,
  with the gauge summary in its section 6.

## Inference strategy

The model is staged so each stage is a testable unit (`docs/dag.md` section 5):

1. **Baseline** - `H0`, `U` with annotation priors on control cells; NUTS or
   collapsed variational inference, with posterior predictive checks per cell
   type and donor.
2. **Novel** - the residual of treated cells after projecting on `H0`; `dH`,
   `V` with the orthogonality / novelty constraint, compared against
   sequential NMF.
3. **Structured effects** - compositional regression of `U`, `V` on `p`, `d`,
   `t` (the LPPR level-1 model, reused), with hierarchical `delta`.
4. **Annotation** - `psi` per programme, reported as Reactome/GO enrichment
   with intervals and a confounding guard.

Every stage records the seven-step Bayesian workflow gate; the baseline
stage's record is on the [Bayesian analysis](bayesian-analysis.md) page.
