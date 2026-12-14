//! The baseline programme model: negative-binomial counts, Dirichlet usage
//! and a spike-and-slab annotated loading matrix.
//!
//! Generative model for control cells `c` and genes `g`:
//!
//! ```text
//! Y[c,g] ~ NegBinomial(s[c] * mu[c,g], phi),   mu[c,g] = sum_k U[c,k] H0[k,g]
//! U[c,:] ~ Dirichlet(alpha0 * softmax(mu0 + gamma[:,t[c]] + b[c].zeta))
//! log H0[k,g] = phi0_k + sum_a psi0[k,a] A[g,a] + eps0[k,g],  eps0 ~ Eps0Prior
//! sum_k H0[k,g] = 1  for every gene (column-L1 scale constraint)
//! ```
//!
//! The unconstrained coordinates used by NUTS are
//! `u` (the first `k-1` softmax logits of every cell, last fixed at zero),
//! `gamma`, `zeta`, `mu0`, `phi0`, `psi0`, `eps0` and `log phi`. The
//! column-L1 constraint is enforced exactly by the column softmax of `H0`.

use statrs::function::gamma::{digamma, ln_gamma};

use crate::annotation::AnnotationTerm;
use crate::data::BaselineData;
use crate::error::DagError;
use crate::likelihood::{dlogp_dconcentration, dlogp_dmean, log_pmf};
use crate::params::{
    BaselineOptions, BaselineParams, BaselinePrior, Dispersion, Eps0Prior, MeanLink,
};

/// Offsets of the parameter blocks inside the unconstrained vector.
///
/// `u` has length zero when `U` is fixed and `phi_prog` has length zero
/// unless the dispersion is per programme, so the same layout serves every
/// geometry option.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub(crate) u: usize,
    pub(crate) gamma: usize,
    pub(crate) zeta: usize,
    pub(crate) mu0: usize,
    pub(crate) phi0: usize,
    pub(crate) psi0: usize,
    pub(crate) eps0: usize,
    /// Auxiliary shrinkage coordinates of the `eps0` prior (empty for the
    /// spike-and-slab).
    pub(crate) eps0_aux: usize,
    pub(crate) log_phi: usize,
    pub(crate) phi_prog: usize,
    pub(crate) dim: usize,
}

/// Borrowed views of the unconstrained vector.
struct Unpacked<'a> {
    u: &'a [f64],
    gamma: &'a [f64],
    zeta: &'a [f64],
    mu0: &'a [f64],
    phi0: &'a [f64],
    psi0: &'a [f64],
    eps0: &'a [f64],
    eps0_aux: &'a [f64],
    log_phi: f64,
    phi_prog: &'a [f64],
}

/// Baseline programme model with a pluggable annotation term.
#[derive(Clone, Debug)]
pub struct BaselineModel<A: AnnotationTerm> {
    data: BaselineData,
    annotation: A,
    prior: BaselinePrior,
    options: BaselineOptions,
    layout: Layout,
    /// Optional hard inclusion mask of `H0`, row-major `k x g`.
    ///
    /// An excluded entry is exactly zero: the loading softmax only
    /// normalises included entries. `None` is the dense model.
    h0_mask: Option<Vec<bool>>,
}

impl<A: AnnotationTerm> BaselineModel<A> {
    /// Build the model with the baseline geometry, validating the prior and
    /// the annotation alignment.
    pub fn new(data: BaselineData, annotation: A, prior: BaselinePrior) -> Result<Self, DagError> {
        Self::new_with_options(data, annotation, prior, BaselineOptions::default())
    }

    /// Build the model with explicit geometry options.
    pub fn new_with_options(
        data: BaselineData,
        annotation: A,
        prior: BaselinePrior,
        options: BaselineOptions,
    ) -> Result<Self, DagError> {
        prior.validate()?;
        options.validate(data.n_cells(), data.n_programmes())?;
        if annotation.n_terms() > 0 && annotation.n_genes() != data.n_genes() {
            return Err(DagError::Data(format!(
                "annotation has {} genes, data has {}",
                annotation.n_genes(),
                data.n_genes()
            )));
        }
        let k = data.n_programmes();
        let n = data.n_cells();
        let t = data.n_cell_type();
        let b = data.n_batch();
        let a = annotation.n_terms();
        let g = data.n_genes();
        let u_dim = if options.fixed_u.is_some() {
            0
        } else {
            n * (k - 1)
        };
        let phi_prog_dim = if options.dispersion == Dispersion::PerProgramme {
            k.saturating_sub(1)
        } else {
            0
        };
        let u = 0;
        let gamma = u + u_dim;
        let zeta = gamma + (k - 1) * (t - 1);
        let mu0 = zeta + k * b;
        let phi0 = mu0 + (k - 1);
        let psi0 = phi0 + (k - 1);
        let eps0 = psi0 + k * a;
        let eps0_aux_dim = match options.eps0_prior {
            Eps0Prior::SpikeSlab => 0,
            // The horseshoe is placed on the identified free block: the
            // zero-sum expansion would give one gene contrast two independent
            // shrinkage factors and a prior the prior-predictive draw cannot
            // match.
            Eps0Prior::RegularisedHorseshoe => (k - 1) * g + 1,
            Eps0Prior::MarginalisedIndicator => 1,
        };
        let eps0_aux = eps0 + (k - 1) * g;
        let log_phi = eps0_aux + eps0_aux_dim;
        let phi_prog = log_phi + 1;
        let dim = phi_prog + phi_prog_dim;
        Ok(Self {
            data,
            annotation,
            prior,
            options,
            layout: Layout {
                u,
                gamma,
                zeta,
                mu0,
                phi0,
                psi0,
                eps0,
                eps0_aux,
                log_phi,
                phi_prog,
                dim,
            },
            h0_mask: None,
        })
    }

    /// Attach a hard inclusion mask to `H0` (row-major `k x g`).
    ///
    /// Every programme must keep at least one included gene and every gene
    /// at least one included programme, otherwise the column softmax has a
    /// zero denominator or a programme vanishes from the model.
    pub fn with_h0_mask(mut self, mask: Vec<bool>) -> Result<Self, DagError> {
        let k = self.data.n_programmes();
        let g = self.data.n_genes();
        if mask.len() != k * g {
            return Err(DagError::Data(format!(
                "H0 mask has {} entries, expected {k} x {g}",
                mask.len()
            )));
        }
        for prog in 0..k {
            if !mask[prog * g..(prog + 1) * g].iter().any(|z| *z) {
                return Err(DagError::Data(format!(
                    "H0 mask leaves programme {prog} empty"
                )));
            }
        }
        for gene in 0..g {
            if !(0..k).any(|prog| mask[prog * g + gene]) {
                return Err(DagError::Data(format!(
                    "H0 mask leaves gene {gene} without a programme"
                )));
            }
        }
        self.h0_mask = Some(mask);
        Ok(self)
    }

    /// The `H0` inclusion mask, when the model is sparse.
    pub fn h0_mask(&self) -> Option<&[bool]> {
        self.h0_mask.as_deref()
    }

    fn included(&self, prog: usize, gene: usize) -> bool {
        match &self.h0_mask {
            Some(mask) => mask[prog * self.data.n_genes() + gene],
            None => true,
        }
    }

    /// Posterior inclusion probability of every `H0` entry under a narrow
    /// spike, used by the hard-EM mask update.
    ///
    /// The spike is the point mass at zero and the slab is the density of a
    /// positive loading; with `z ~ Bernoulli(h0_pi)` the odds are
    /// `pi/(1-pi) * N(h0; slab) / N(h0; spike)`.
    pub fn h0_inclusion_probabilities(&self, h0: &[f64]) -> Vec<f64> {
        let prior = &self.prior;
        let log_odds_prior = (prior.h0_pi / (1.0 - prior.h0_pi)).ln();
        h0.iter()
            .map(|&value| {
                let log_odds = log_odds_prior + normal_logp(value, prior.h0_slab)
                    - normal_logp(value, prior.h0_spike);
                if log_odds >= 0.0 {
                    1.0 / (1.0 + (-log_odds).exp())
                } else {
                    let e = log_odds.exp();
                    e / (1.0 + e)
                }
            })
            .collect()
    }

    /// Hard-EM update of the `H0` mask from the posterior inclusion
    /// probabilities at `h0`; returns the number of entries that changed.
    ///
    /// The update is repaired so that no programme and no gene is left
    /// empty: the best entry of an emptied row or column is re-included.
    pub fn update_h0_mask(&mut self, h0: &[f64]) -> usize {
        let Some(current) = self.h0_mask.clone() else {
            return 0;
        };
        let k = self.data.n_programmes();
        let g = self.data.n_genes();
        let odds = self.h0_inclusion_probabilities(h0);
        let mut updated: Vec<bool> = odds.iter().map(|p| *p > 0.5).collect();
        for prog in 0..k {
            if !updated[prog * g..(prog + 1) * g].iter().any(|z| *z) {
                let best = (0..g)
                    .max_by(|a, b| {
                        h0[prog * g + *a]
                            .partial_cmp(&h0[prog * g + *b])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(0);
                updated[prog * g + best] = true;
            }
        }
        for gene in 0..g {
            if !(0..k).any(|prog| updated[prog * g + gene]) {
                let best = (0..k)
                    .max_by(|a, b| {
                        h0[*a * g + gene]
                            .partial_cmp(&h0[*b * g + gene])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(0);
                updated[best * g + gene] = true;
            }
        }
        let changed = current.iter().zip(&updated).filter(|(a, b)| a != b).count();
        self.h0_mask = Some(updated);
        changed
    }

    /// The control-cell data.
    pub fn data(&self) -> &BaselineData {
        &self.data
    }

    /// The annotation term.
    pub fn annotation(&self) -> &A {
        &self.annotation
    }

    /// The prior hyper-parameters.
    pub fn prior(&self) -> &BaselinePrior {
        &self.prior
    }

    /// The geometry options.
    pub fn options(&self) -> &BaselineOptions {
        &self.options
    }

    /// Number of free usage coordinates (zero when `U` is fixed).
    pub(crate) fn u_dim(&self) -> usize {
        if self.options.fixed_u.is_some() {
            0
        } else {
            self.data.n_cells() * (self.data.n_programmes() - 1)
        }
    }

    /// Number of free log-dispersion contrasts.
    pub(crate) fn phi_programme_dim(&self) -> usize {
        if self.options.dispersion == Dispersion::PerProgramme {
            self.data.n_programmes().saturating_sub(1)
        } else {
            0
        }
    }

    /// Number of auxiliary shrinkage coordinates of the `eps0` prior.
    pub(crate) fn eps0_aux_dim(&self) -> usize {
        match self.options.eps0_prior {
            Eps0Prior::SpikeSlab => 0,
            Eps0Prior::RegularisedHorseshoe => {
                (self.data.n_programmes() - 1) * self.data.n_genes() + 1
            }
            Eps0Prior::MarginalisedIndicator => 1,
        }
    }

    /// Block offsets of the unconstrained vector.
    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Dimension of the unconstrained parameter vector.
    pub fn dim(&self) -> usize {
        self.layout.dim
    }

    fn unpack<'a>(&self, theta: &'a [f64]) -> Unpacked<'a> {
        let l = &self.layout;
        let k = self.data.n_programmes();
        let t = self.data.n_cell_type();
        let b = self.data.n_batch();
        let a = self.annotation.n_terms();
        let g = self.data.n_genes();
        Unpacked {
            u: &theta[l.u..l.u + self.u_dim()],
            gamma: &theta[l.gamma..l.gamma + (k - 1) * (t - 1)],
            zeta: &theta[l.zeta..l.zeta + k * b],
            mu0: &theta[l.mu0..l.mu0 + (k - 1)],
            phi0: &theta[l.phi0..l.phi0 + (k - 1)],
            psi0: &theta[l.psi0..l.psi0 + k * a],
            eps0: &theta[l.eps0..l.eps0 + (k - 1) * g],
            eps0_aux: &theta[l.eps0_aux..l.eps0_aux + self.eps0_aux_dim()],
            log_phi: theta[l.log_phi],
            phi_prog: &theta[l.phi_prog..l.phi_prog + self.phi_programme_dim()],
        }
    }

    /// Expand the free log-dispersion contrasts to a zero-sum `k`-vector.
    fn expand_phi_prog(&self, free: &[f64]) -> Vec<f64> {
        Self::expand_sum_zero(free, self.data.n_programmes())
    }

    /// Expand the `(k-1) x g` free loading residuals to the `k x g` matrix
    /// whose columns sum to zero.
    ///
    /// Adding a constant to a whole `eps0` column shifts every H0 logit of
    /// that gene by the same amount and therefore leaves `H0` unchanged: it
    /// is a pure gauge direction of the likelihood. Fixing the column sums to
    /// zero removes it exactly instead of leaving a flat ridge that NUTS has
    /// to explore.
    fn expand_eps0(&self, eps0_free: &[f64]) -> Vec<f64> {
        let k = self.data.n_programmes();
        let g = self.data.n_genes();
        let mut eps0 = vec![0.0; k * g];
        for prog in 0..k.saturating_sub(1) {
            for gene in 0..g {
                eps0[prog * g + gene] = eps0_free[prog * g + gene];
            }
        }
        if k > 1 {
            for gene in 0..g {
                let mut sum = 0.0;
                for prog in 0..k - 1 {
                    sum += eps0_free[prog * g + gene];
                }
                eps0[(k - 1) * g + gene] = -sum;
            }
        }
        eps0
    }

    /// Free `eps0` coordinates in their model meaning.
    ///
    /// The regularised horseshoe samples `z` non-centred,
    /// `eps0 = tau * lambda_tilde * z`; the other families sample `eps0`
    /// directly.
    fn eps0_free(&self, free: &[f64], aux: &[f64]) -> Vec<f64> {
        let k = self.data.n_programmes();
        let g = self.data.n_genes();
        let m = (k - 1) * g;
        match self.options.eps0_prior {
            Eps0Prior::RegularisedHorseshoe => {
                let tau = aux[m].exp();
                let tau2 = tau * tau;
                let cap = self.prior.eps0_slab_cap;
                (0..m)
                    .map(|i| {
                        let lambda = aux[i].exp();
                        let local2 = cap * lambda * lambda / (cap + tau2 * lambda * lambda);
                        free[i] * tau * local2.sqrt()
                    })
                    .collect()
            }
            _ => free.to_vec(),
        }
    }

    /// Expand `n - 1` free coordinates to an `n`-vector summing to zero.
    ///
    /// The softmax argument of a programme is unchanged by adding a constant
    /// to every entry, so the level of `mu0` (or `phi0`) is a gauge that the
    /// prior alone would pin. The last entry is minus the sum of the others.
    pub(crate) fn expand_sum_zero(free: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (value, &f) in out.iter_mut().take(n.saturating_sub(1)).zip(free) {
            *value = f;
        }
        if n > 1 {
            out[n - 1] = -free.iter().sum::<f64>();
        }
        out
    }

    /// Expand the `(k-1) x (t-1)` free cell-type effects to `k x t` with zero
    /// row and column sums.
    ///
    /// The softmax argument `mu0_j + gamma[j,t]` is unchanged by adding a
    /// constant to a whole `gamma` column (absorbed by the softmax) or a
    /// whole row (absorbed by `mu0`), so the identifiable content is the
    /// interaction, of dimension `(k-1)(t-1)`.
    pub(crate) fn expand_gamma(&self, free: &[f64]) -> Vec<f64> {
        let k = self.data.n_programmes();
        let t = self.data.n_cell_type();
        let mut gamma = vec![0.0; k * t];
        for j in 0..k.saturating_sub(1) {
            for ct in 0..t.saturating_sub(1) {
                gamma[j * t + ct] = free[j * (t - 1) + ct];
            }
        }
        for j in 0..k.saturating_sub(1) {
            let sum: f64 = (0..t.saturating_sub(1)).map(|ct| gamma[j * t + ct]).sum();
            if t > 0 {
                gamma[j * t + t - 1] = -sum;
            }
        }
        for ct in 0..t {
            let sum: f64 = (0..k.saturating_sub(1)).map(|j| gamma[j * t + ct]).sum();
            if k > 0 {
                gamma[(k - 1) * t + ct] = -sum;
            }
        }
        gamma
    }

    /// Chain a gradient on the expanded `gamma` back to the free block.
    fn chain_gamma(&self, d_gamma: &[f64], free_grad: &mut [f64]) {
        let k = self.data.n_programmes();
        let t = self.data.n_cell_type();
        for j in 0..k.saturating_sub(1) {
            for ct in 0..t.saturating_sub(1) {
                free_grad[j * (t - 1) + ct] +=
                    d_gamma[j * t + ct] - d_gamma[j * t + t - 1] - d_gamma[(k - 1) * t + ct]
                        + d_gamma[(k - 1) * t + t - 1];
            }
        }
    }

    /// Loading matrix `H0` (`k x n_genes`) from its logits, with every gene
    /// column normalised to one (the column-L1 scale constraint).
    fn h0_matrix(&self, phi0: &[f64], psi0: &[f64], eps0: &[f64]) -> Vec<f64> {
        let k = self.data.n_programmes();
        let g = self.data.n_genes();
        let mut eta = vec![0.0; k * g];
        for prog in 0..k {
            for gene in 0..g {
                eta[prog * g + gene] = phi0[prog] + eps0[prog * g + gene];
            }
        }
        self.annotation.add_to_logits(psi0, k, &mut eta);
        let mut h0 = vec![0.0; k * g];
        for gene in 0..g {
            let mut max = f64::NEG_INFINITY;
            for prog in 0..k {
                if self.included(prog, gene) {
                    max = max.max(eta[prog * g + gene]);
                }
            }
            let mut sum = 0.0;
            for prog in 0..k {
                if self.included(prog, gene) {
                    let e = (eta[prog * g + gene] - max).exp();
                    h0[prog * g + gene] = e;
                    sum += e;
                }
            }
            for prog in 0..k {
                h0[prog * g + gene] /= sum;
            }
        }
        h0
    }

    /// Usage matrix `U` (`n_cells x k`) with rows summing to one.
    ///
    /// When `fixed_u` is set the matrix is returned unchanged; otherwise the
    /// free softmax logits (last fixed at zero) are mapped to the simplex.
    fn u_matrix(&self, p: &Unpacked) -> Vec<f64> {
        if let Some(u) = &self.options.fixed_u {
            return u.clone();
        }
        let n = self.data.n_cells();
        let k = self.data.n_programmes();
        let mut u = vec![0.0; n * k];
        for cell in 0..n {
            let base = cell * (k - 1);
            let mut max = 0.0f64; // the last logit is fixed at zero
            for j in 0..k - 1 {
                max = max.max(p.u[base + j]);
            }
            let mut sum = (-max).exp();
            for j in 0..k - 1 {
                let e = (p.u[base + j] - max).exp();
                u[cell * k + j] = e;
                sum += e;
            }
            for j in 0..k - 1 {
                u[cell * k + j] /= sum;
            }
            u[cell * k + k - 1] = (-max).exp() / sum;
        }
        u
    }

    /// Map one cell's linear predictor `v` to the Dirichlet mean `m0` and the
    /// chain factor `c` such that `dm0_j/dv_i = c_i (delta_ji - m0_j)`.
    pub(crate) fn link_mean(&self, v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let k = v.len();
        match self.options.link {
            MeanLink::Softmax => {
                let mut m0 = v.to_vec();
                softmax(&mut m0);
                let chain = m0.clone();
                (m0, chain)
            }
            MeanLink::Softplus => {
                let w: Vec<f64> = v.iter().map(|&x| softplus(x)).collect();
                let sum: f64 = w.iter().sum();
                let m0: Vec<f64> = w.iter().map(|x| x / sum).collect();
                let chain: Vec<f64> = v.iter().map(|&x| sigmoid(x) / sum).collect();
                debug_assert_eq!(m0.len(), k);
                (m0, chain)
            }
        }
    }

    /// Structured mean `m0` (`n_cells x k`) of the usage Dirichlet and the
    /// per-cell link chain `c`.
    fn m0_matrix(
        &self,
        p: &Unpacked,
        mu0: &[f64],
        gamma: &[f64],
        chain: &mut Vec<f64>,
    ) -> Vec<f64> {
        let n = self.data.n_cells();
        let k = self.data.n_programmes();
        let t = self.data.n_cell_type();
        let b = self.data.n_batch();
        let mut m0 = vec![0.0; n * k];
        chain.clear();
        chain.resize(n * k, 0.0);
        let mut v = vec![0.0; k];
        for cell in 0..n {
            let ct = self.data.cell_type(cell);
            for j in 0..k {
                let mut value = mu0[j] + gamma[j * t + ct];
                for batch in 0..b {
                    value += self.data.batch(cell, batch) * p.zeta[j * b + batch];
                }
                v[j] = value;
            }
            let (mean, c) = self.link_mean(&v);
            m0[cell * k..(cell + 1) * k].copy_from_slice(&mean);
            chain[cell * k..(cell + 1) * k].copy_from_slice(&c);
        }
        m0
    }

    /// Add the `eps0` prior's log density and its derivatives.
    ///
    /// `eps0` is the expanded `k x g` zero-sum matrix and `d_eps` its gradient;
    /// `free` is the identified `(k-1) x g` block. The spike-and-slab and the
    /// marginalised indicator are evaluated on the expanded matrix (the model
    /// of record's convention), while the regularised horseshoe is placed on
    /// the free block: the zero-sum expansion would otherwise give one gene
    /// contrast two independent shrinkage factors.
    #[allow(clippy::too_many_arguments)]
    fn eps0_prior_logp_grad(
        &self,
        eps0: &[f64],
        free: &[f64],
        aux: &[f64],
        lp: &mut f64,
        d_eps: &mut [f64],
        d_aux: &mut [f64],
    ) {
        let prior = &self.prior;
        let k = self.data.n_programmes();
        let g = self.data.n_genes();
        let m = (k - 1) * g;
        match self.options.eps0_prior {
            Eps0Prior::SpikeSlab => {
                for i in 0..k * g {
                    let (lse, dl) =
                        spike_slab(eps0[i], prior.eps0_pi, prior.eps0_spike, prior.eps0_slab);
                    *lp += lse;
                    d_eps[i] += dl;
                }
            }
            Eps0Prior::RegularisedHorseshoe => {
                // Non-centred horseshoe on the free block:
                // free[i] = z_i ~ N(0, 1), eps0_i = tau * lambda_tilde_i * z_i.
                // aux = [log lambda_0 .. log lambda_{m-1}, log tau]. The
                // z-chain term needs the likelihood gradient and is added
                // after the eps0 chain in `logp_and_grad`.
                let tau = aux[m].exp();
                let (lp_tau, d_tau) = half_cauchy_logp_log(tau, prior.eps0_tau0);
                *lp += lp_tau;
                d_aux[m] += d_tau;
                for i in 0..m {
                    *lp += normal_logp(free[i], 1.0);
                    let lambda = aux[i].exp();
                    let (lp_lambda, d_lambda) = half_cauchy_logp_log(lambda, 1.0);
                    *lp += lp_lambda;
                    d_aux[i] += d_lambda;
                }
            }
            Eps0Prior::MarginalisedIndicator => {
                // aux = [log slab].
                let log_slab = aux[0];
                let slab = log_slab.exp();
                *lp += normal_logp(log_slab - prior.eps0_slab.ln(), prior.eps0_slab_sd);
                d_aux[0] -=
                    (log_slab - prior.eps0_slab.ln()) / (prior.eps0_slab_sd * prior.eps0_slab_sd);
                for i in 0..k * g {
                    let (lse, dl) = spike_slab(eps0[i], prior.eps0_pi, prior.eps0_spike, slab);
                    *lp += lse;
                    d_eps[i] += dl;
                    // Posterior weight of the slab component times
                    // d log N(x; 0, slab^2) / d log slab.
                    let log_slab_component = prior.eps0_pi.ln() + normal_logp(eps0[i], slab);
                    let weight = (log_slab_component - lse).exp();
                    d_aux[0] += weight * ((eps0[i] / slab).powi(2) - 1.0);
                }
            }
        }
    }

    /// Unnormalised log posterior and its gradient in the unconstrained
    /// coordinates.
    pub fn logp_and_grad(&self, theta: &[f64]) -> Result<(f64, Vec<f64>), DagError> {
        if theta.len() != self.dim() {
            return Err(DagError::Param(format!(
                "expected {} coordinates, got {}",
                self.dim(),
                theta.len()
            )));
        }
        let data = &self.data;
        let n = data.n_cells();
        let g = data.n_genes();
        let k = data.n_programmes();
        let t = data.n_cell_type();
        let b = data.n_batch();
        let a = self.annotation.n_terms();
        let prior = &self.prior;
        let p = self.unpack(theta);
        let l = &self.layout;
        let mut grad = vec![0.0; self.dim()];
        let mut lp = 0.0;

        // ---- H0 and U in the constrained space -------------------------
        let eps0 = self.expand_eps0(&self.eps0_free(p.eps0, p.eps0_aux));
        let phi0 = Self::expand_sum_zero(p.phi0, k);
        let mu0 = Self::expand_sum_zero(p.mu0, k);
        let gamma = self.expand_gamma(p.gamma);
        let h0 = self.h0_matrix(&phi0, p.psi0, &eps0);
        let u = self.u_matrix(&p);
        let mut link_chain = Vec::new();
        let m0 = self.m0_matrix(&p, &mu0, &gamma, &mut link_chain);

        // ---- Dispersion -------------------------------------------------
        let per_programme = self.options.dispersion == Dispersion::PerProgramme;
        let phi_z = if per_programme {
            self.expand_phi_prog(p.phi_prog)
        } else {
            Vec::new()
        };
        let phi_k: Vec<f64> = if per_programme {
            phi_z.iter().map(|z| (p.log_phi + z).exp()).collect()
        } else {
            vec![p.log_phi.exp()]
        };

        // ---- U prior (Dirichlet + softmax Jacobian) and m0 chain --------
        let alpha0 = prior.alpha0;
        let mut d_u = vec![0.0; n * k];
        let mut d_v = vec![0.0; n * k];
        let mut g_j = vec![0.0; k];
        for cell in 0..n {
            let mut sum_lgamma = 0.0;
            for j in 0..k {
                let conc = alpha0 * m0[cell * k + j];
                sum_lgamma += ln_gamma(conc);
                let log_u = u[cell * k + j].ln();
                // Dirichlet kernel plus the softmax Jacobian `sum log U`.
                lp += conc * log_u;
                d_u[cell * k + j] += conc / u[cell * k + j];
                g_j[j] = alpha0 * (log_u - digamma(conc));
            }
            lp += ln_gamma(alpha0) - sum_lgamma;
            let mut dot = 0.0;
            for j in 0..k {
                dot += m0[cell * k + j] * g_j[j];
            }
            for j in 0..k {
                d_v[cell * k + j] = link_chain[cell * k + j] * (g_j[j] - dot);
            }
        }

        // ---- Priors on the structured usage effects --------------------
        lp += normal_logp_many(&mu0, prior.mu0_sd);
        lp += normal_logp_many(&gamma, prior.gamma_sd);
        lp += normal_logp_many(p.zeta, prior.zeta_sd);
        let mut d_mu0 = vec![0.0; k];
        let mut d_gamma = vec![0.0; k * t];
        for j in 0..k {
            d_mu0[j] -= mu0[j] / (prior.mu0_sd * prior.mu0_sd);
        }
        for i in 0..k * t {
            d_gamma[i] -= gamma[i] / (prior.gamma_sd * prior.gamma_sd);
        }
        for i in 0..k * b {
            grad[l.zeta + i] -= p.zeta[i] / (prior.zeta_sd * prior.zeta_sd);
        }
        for cell in 0..n {
            let ct = data.cell_type(cell);
            for j in 0..k {
                let dv = d_v[cell * k + j];
                d_mu0[j] += dv;
                d_gamma[j * t + ct] += dv;
                for batch in 0..b {
                    grad[l.zeta + j * b + batch] += data.batch(cell, batch) * dv;
                }
            }
        }

        // ---- Priors on the loading structure ---------------------------
        let mut d_phi0 = vec![0.0; k];
        for prog in 0..k {
            lp += normal_logp(phi0[prog], prior.phi0_sd);
            d_phi0[prog] -= phi0[prog] / (prior.phi0_sd * prior.phi0_sd);
        }
        lp += self.annotation.log_prior(p.psi0);
        self.annotation
            .grad_prior(p.psi0, &mut grad[l.psi0..l.psi0 + k * a]);
        if let Some(mask) = &self.h0_mask {
            let log_pi = prior.h0_pi.ln();
            let log_1m_pi = (1.0 - prior.h0_pi).ln();
            for &z in mask {
                lp += if z { log_pi } else { log_1m_pi };
            }
        }
        let mut d_eps = vec![0.0; k * g];
        let mut d_eps_aux = vec![0.0; self.eps0_aux_dim()];
        self.eps0_prior_logp_grad(
            &eps0,
            p.eps0,
            p.eps0_aux,
            &mut lp,
            &mut d_eps,
            &mut d_eps_aux,
        );

        // ---- Negative-binomial likelihood ------------------------------
        let mut d_h0 = vec![0.0; k * g];
        let mut d_phi = 0.0;
        let mut d_phi_k = vec![0.0; k];
        for cell in 0..n {
            let s = data.size_factor(cell);
            // Usage-weighted concentration of the cell (equals `phi` when
            // the dispersion is scalar).
            let phi_cell = if per_programme {
                (0..k).map(|j| u[cell * k + j] * phi_k[j]).sum()
            } else {
                phi_k[0]
            };
            let mut d_phi_cell = 0.0;
            for gene in 0..g {
                let mut mu = 0.0;
                for prog in 0..k {
                    mu += u[cell * k + prog] * h0[prog * g + gene];
                }
                let mean = s * mu;
                let y = data.count(cell, gene);
                lp += log_pmf(y, mean, phi_cell);
                let d_mu = dlogp_dmean(y, mean, phi_cell) * s;
                d_phi_cell += dlogp_dconcentration(y, mean, phi_cell);
                for prog in 0..k {
                    d_u[cell * k + prog] += d_mu * h0[prog * g + gene];
                    d_h0[prog * g + gene] += d_mu * u[cell * k + prog];
                }
            }
            if per_programme {
                for j in 0..k {
                    d_u[cell * k + j] += d_phi_cell * phi_k[j];
                    d_phi_k[j] += d_phi_cell * u[cell * k + j];
                }
            } else {
                d_phi += d_phi_cell;
            }
        }
        let z_phi = (p.log_phi - prior.log_phi_mean) / prior.log_phi_sd;
        lp += -0.5 * z_phi * z_phi - (prior.log_phi_sd * (2.0 * std::f64::consts::PI).sqrt()).ln();
        if per_programme {
            // phi_k = exp(log_phi + z_k) and z sums to zero, so every z_k
            // moves with log_phi; the free contrast i gets z_i - z_{k-1}.
            let d_z: Vec<f64> = (0..k).map(|j| d_phi_k[j] * phi_k[j]).collect();
            let prior_phi_sd = self.options.phi_programme_sd;
            let sd2 = prior_phi_sd * prior_phi_sd;
            lp += (0..k)
                .map(|j| normal_logp(phi_z[j], prior_phi_sd))
                .sum::<f64>();
            grad[l.log_phi] += d_z.iter().sum::<f64>() - z_phi / prior.log_phi_sd;
            for i in 0..k.saturating_sub(1) {
                grad[l.phi_prog + i] += d_z[i] - d_z[k - 1] - phi_z[i] / sd2 + phi_z[k - 1] / sd2;
            }
        } else {
            grad[l.log_phi] += d_phi * phi_k[0] - z_phi / prior.log_phi_sd;
        }

        // ---- Chain U and H0 through their softmax maps -----------------
        if self.options.fixed_u.is_none() {
            for cell in 0..n {
                let mut dot = 0.0;
                for j in 0..k {
                    dot += u[cell * k + j] * d_u[cell * k + j];
                }
                for m in 0..k - 1 {
                    grad[l.u + cell * (k - 1) + m] += u[cell * k + m] * (d_u[cell * k + m] - dot);
                }
            }
        }
        let mut d_eta = vec![0.0; k * g];
        for gene in 0..g {
            let mut dot = 0.0;
            for prog in 0..k {
                if self.included(prog, gene) {
                    dot += h0[prog * g + gene] * d_h0[prog * g + gene];
                }
            }
            for prog in 0..k {
                if !self.included(prog, gene) {
                    // The entry is a structural zero: its logit does not
                    // enter H0, so the likelihood contributes no gradient.
                    continue;
                }
                let d = h0[prog * g + gene] * (d_h0[prog * g + gene] - dot);
                d_eta[prog * g + gene] = d;
                d_phi0[prog] += d;
                d_eps[prog * g + gene] += d;
            }
        }
        self.annotation
            .accumulate_grad(&d_eta, k, &mut grad[l.psi0..l.psi0 + k * a]);
        for gene in 0..g {
            let last = d_eps[(k - 1) * g + gene];
            for prog in 0..k - 1 {
                grad[l.eps0 + prog * g + gene] += d_eps[prog * g + gene] - last;
            }
        }
        // Non-centred horseshoe: the chain from z to eps0 needs the
        // likelihood gradient that the chain above just produced.
        if self.options.eps0_prior == Eps0Prior::RegularisedHorseshoe {
            let m = (k - 1) * g;
            let tau = p.eps0_aux[m].exp();
            let tau2 = tau * tau;
            let cap = prior.eps0_slab_cap;
            for i in 0..m {
                let lambda = p.eps0_aux[i].exp();
                let scaled = cap + tau2 * lambda * lambda;
                let local = (cap * lambda * lambda / scaled).sqrt();
                let d_beta = grad[l.eps0 + i];
                let z = p.eps0[i];
                let beta = tau * local * z;
                grad[l.eps0 + i] = d_beta * tau * local - z;
                d_eps_aux[i] += d_beta * beta * cap / scaled;
                d_eps_aux[m] += d_beta * beta * (1.0 - tau2 * lambda * lambda / scaled);
            }
        }
        for (value, d) in grad[l.eps0_aux..l.eps0_aux + self.eps0_aux_dim()]
            .iter_mut()
            .zip(&d_eps_aux)
        {
            *value += d;
        }
        for prog in 0..k.saturating_sub(1) {
            grad[l.mu0 + prog] += d_mu0[prog] - d_mu0[k - 1];
            grad[l.phi0 + prog] += d_phi0[prog] - d_phi0[k - 1];
        }
        self.chain_gamma(&d_gamma, &mut grad[l.gamma..l.gamma + (k - 1) * (t - 1)]);

        Ok((lp, grad))
    }

    /// Unnormalised log posterior.
    pub fn logp(&self, theta: &[f64]) -> Result<f64, DagError> {
        Ok(self.logp_and_grad(theta)?.0)
    }

    /// Gradient of the unnormalised log posterior.
    pub fn grad(&self, theta: &[f64]) -> Result<Vec<f64>, DagError> {
        Ok(self.logp_and_grad(theta)?.1)
    }

    /// Map unconstrained coordinates to the constrained parameters.
    pub fn constrain(&self, theta: &[f64]) -> Result<BaselineParams, DagError> {
        if theta.len() != self.dim() {
            return Err(DagError::Param(format!(
                "expected {} coordinates, got {}",
                self.dim(),
                theta.len()
            )));
        }
        let p = self.unpack(theta);
        let k = self.data.n_programmes();
        let eps0 = self.expand_eps0(&self.eps0_free(p.eps0, p.eps0_aux));
        let phi0 = Self::expand_sum_zero(p.phi0, k);
        let mu0 = Self::expand_sum_zero(p.mu0, k);
        let gamma = self.expand_gamma(p.gamma);
        Ok(BaselineParams {
            h0: self.h0_matrix(&phi0, p.psi0, &eps0),
            u: self.u_matrix(&p),
            gamma,
            zeta: p.zeta.to_vec(),
            mu0,
            phi0,
            psi0: p.psi0.to_vec(),
            eps0,
            phi: p.log_phi.exp(),
        })
    }

    /// Starting point of the sampler: priors at their means, usage uniform.
    pub fn init(&self) -> Vec<f64> {
        let k = self.data.n_programmes();
        let g = self.data.n_genes();
        let mut theta = vec![0.0; self.dim()];
        // A tiny deterministic ripple keeps every coordinate away from an
        // exactly zero gradient, which NUTS rejects at initialisation.
        for (i, value) in theta.iter_mut().enumerate() {
            *value = 1e-3 * ((i as f64 * 0.7).sin());
        }
        theta[self.layout.log_phi] = self.prior.log_phi_mean;
        // Break the symmetric loading initialisation across programmes.
        for prog in 0..k.saturating_sub(1) {
            for gene in 0..g {
                theta[self.layout.eps0 + prog * g + gene] +=
                    1e-3 * ((prog + 1) as f64) * ((gene + 1) as f64).sqrt();
            }
        }
        match self.options.eps0_prior {
            Eps0Prior::SpikeSlab => {}
            Eps0Prior::RegularisedHorseshoe => {
                // Local scales at one, global scale at its prior scale.
                let m = (k - 1) * g;
                for i in 0..m {
                    theta[self.layout.eps0_aux + i] = 0.0;
                }
                theta[self.layout.eps0_aux + m] = self.prior.eps0_tau0.ln();
            }
            Eps0Prior::MarginalisedIndicator => {
                theta[self.layout.eps0_aux] = self.prior.eps0_slab.ln();
            }
        }
        theta
    }
}

fn softmax(x: &mut [f64]) {
    let mut max = f64::NEG_INFINITY;
    for &v in x.iter() {
        max = max.max(v);
    }
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Numerically stable `ln(1 + exp(x))`.
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically stable logistic function.
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn normal_logp(x: f64, sd: f64) -> f64 {
    -0.5 * (x / sd).powi(2) - (sd * (2.0 * std::f64::consts::PI).sqrt()).ln()
}

fn normal_logp_many(xs: &[f64], sd: f64) -> f64 {
    xs.iter().map(|&x| normal_logp(x, sd)).sum()
}

/// Log density and derivative of a half-Cauchy(0, `scale`) in log-scale
/// coordinates `log x` (the Jacobian `x` is included).
fn half_cauchy_logp_log(x: f64, scale: f64) -> (f64, f64) {
    let ratio2 = (x / scale) * (x / scale);
    let lp = (2.0 / std::f64::consts::PI).ln() - scale.ln() - (1.0 + ratio2).ln() + x.ln();
    let dl = 1.0 - 2.0 * ratio2 / (1.0 + ratio2);
    (lp, dl)
}

/// Log density and derivative of a two-Gaussian spike-and-slab mixture
/// `(1 - pi) N(0, spike^2) + pi N(0, slab^2)`.
fn spike_slab(x: f64, pi: f64, spike: f64, slab: f64) -> (f64, f64) {
    let log_spike = (1.0 - pi).ln() + normal_logp(x, spike);
    let log_slab = pi.ln() + normal_logp(x, slab);
    let lse = log_sum_exp(log_spike, log_slab);
    let d_spike = -x / (spike * spike);
    let d_slab = -x / (slab * slab);
    let dl = (log_spike - lse).exp() * d_spike + (log_slab - lse).exp() * d_slab;
    (lse, dl)
}

fn log_sum_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}
