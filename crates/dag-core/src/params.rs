//! Prior hyper-parameters and constrained parameters of the baseline model.

use crate::error::DagError;

/// Link of the Dirichlet mean `m0` to the linear predictor `v`.
///
/// `Softmax` is the model of record: `m0 = softmax(v)`. `Softplus` is the
/// geometry experiment's alternative, `m0 = softplus(v) / sum softplus(v)`,
/// a smooth stand-in for the literal linear normalisation `m0 = v_+ / sum v_+`
/// (which is non-differentiable at zero and makes the Dirichlet density
/// `-inf` whenever a component reaches the boundary).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeanLink {
    /// `m0 = softmax(v)`.
    #[default]
    Softmax,
    /// `m0 = softplus(v) / sum softplus(v)`.
    Softplus,
}

/// Prior family of the loading residuals `eps0`.
///
/// `eps0` columns sum to zero (the per-gene shift of the H0 logits is a gauge
/// direction of the likelihood), so every family is evaluated on the expanded
/// `k x g` matrix. The spike-and-slab is the model of record; the other two
/// are the NUTS-friendly variants compared in the calibration round.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Eps0Prior {
    /// Two-Gaussian spike-and-slab
    /// `(1 - pi) N(0, spike^2) + pi N(0, slab^2)`, the indicator marginalised
    /// (the model of record).
    #[default]
    SpikeSlab,
    /// Regularised horseshoe (Piironen & Vehtari 2017): one local half-Cauchy
    /// scale per expanded entry and one global half-Cauchy scale, with the
    /// slab-capped local variance `lambda_tilde^2 = c^2 lambda^2 / (c^2 + tau^2 lambda^2)`.
    RegularisedHorseshoe,
    /// Two-Gaussian spike-and-slab with the indicator marginalised and the
    /// slab scale inferred instead of fixed.
    MarginalisedIndicator,
}

/// Dispersion parameterisation of the negative-binomial likelihood.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dispersion {
    /// One concentration `phi` shared by every observation (the model of record).
    #[default]
    Scalar,
    /// One concentration per programme, mixed by usage:
    /// `phi_eff[c] = sum_k U[c,k] phi_k`, `phi_k = exp(log_phi + z_k)`,
    /// `sum_k z_k = 0`, `z_free ~ Normal(0, phi_programme_sd^2)`.
    PerProgramme,
}

/// Geometry options of the baseline model that are not part of the model of
/// record. The default value reproduces the baseline exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct BaselineOptions {
    /// Link of the Dirichlet mean.
    pub link: MeanLink,
    /// Dispersion parameterisation.
    pub dispersion: Dispersion,
    /// When set, `U` is a fixed `n_cells x k` matrix (row-major, rows on the
    /// simplex) instead of being sampled: the unconstrained vector loses the
    /// `n_cells * (k - 1)` usage coordinates.
    pub fixed_u: Option<Vec<f64>>,
    /// Prior sd of the centred log-dispersion contrasts `z_k`.
    pub phi_programme_sd: f64,
    /// Prior family of the loading residuals `eps0`.
    pub eps0_prior: Eps0Prior,
}

impl Default for BaselineOptions {
    fn default() -> Self {
        Self {
            link: MeanLink::Softmax,
            dispersion: Dispersion::Scalar,
            fixed_u: None,
            phi_programme_sd: 0.5,
            eps0_prior: Eps0Prior::SpikeSlab,
        }
    }
}

impl BaselineOptions {
    /// Validate the options against the data shape.
    pub fn validate(&self, n_cells: usize, n_programmes: usize) -> Result<(), DagError> {
        if let Some(u) = &self.fixed_u {
            if u.len() != n_cells * n_programmes {
                return Err(DagError::Data(format!(
                    "fixed_u has {} entries, expected {} (n_cells x n_programmes)",
                    u.len(),
                    n_cells * n_programmes
                )));
            }
            if u.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(DagError::Data(
                    "fixed_u entries must be finite and non-negative".to_string(),
                ));
            }
            for cell in 0..n_cells {
                let sum: f64 = u[cell * n_programmes..(cell + 1) * n_programmes]
                    .iter()
                    .sum();
                if (sum - 1.0).abs() > 1e-8 {
                    return Err(DagError::Data(format!(
                        "fixed_u row {cell} sums to {sum}, expected 1"
                    )));
                }
            }
        }
        if self.dispersion == Dispersion::PerProgramme
            && !(self.phi_programme_sd.is_finite() && self.phi_programme_sd > 0.0)
        {
            return Err(DagError::Data(
                "phi_programme_sd must be positive and finite".to_string(),
            ));
        }
        Ok(())
    }
}

/// Fixed prior hyper-parameters of the baseline programme model.
///
/// The values are deliberately weakly informative: the Dirichlet
/// concentration `alpha0` controls how close `U` stays to its structured mean
/// `m0`, the Normal scales shrink the effects and loadings, and the `eps0`
/// prior family ([`Eps0Prior`]) controls the sparsity of the loading residuals.
#[derive(Clone, Debug, PartialEq)]
pub struct BaselinePrior {
    /// Dirichlet concentration multiplier of the usage prior.
    pub alpha0: f64,
    /// Prior sd of the programme intercepts `mu0`.
    pub mu0_sd: f64,
    /// Prior sd of the cell-type effects `gamma`.
    pub gamma_sd: f64,
    /// Prior sd of the batch effects `zeta`.
    pub zeta_sd: f64,
    /// Prior sd of the loading intercepts `phi0`.
    pub phi0_sd: f64,
    /// Prior slab probability of `eps0`.
    pub eps0_pi: f64,
    /// Prior sd of the spike component of `eps0`.
    pub eps0_spike: f64,
    /// Prior sd of the slab component of `eps0`.
    pub eps0_slab: f64,
    /// Global half-Cauchy scale `tau0` of the regularised-horseshoe `eps0`
    /// prior.
    pub eps0_tau0: f64,
    /// Slab cap `c^2` of the regularised-horseshoe `eps0` prior.
    pub eps0_slab_cap: f64,
    /// Prior sd of the log slab scale of the marginalised-indicator `eps0`
    /// prior (centred at `log(eps0_slab)`).
    pub eps0_slab_sd: f64,
    /// Prior mean of `log phi`.
    pub log_phi_mean: f64,
    /// Prior sd of `log phi`.
    pub log_phi_sd: f64,
    /// Prior inclusion probability of an `H0` entry under the hard mask.
    pub h0_pi: f64,
    /// Narrow spike scale of an `H0` entry, used by the hard-EM update.
    pub h0_spike: f64,
    /// Slab scale of an included `H0` entry, used by the hard-EM update.
    pub h0_slab: f64,
}

impl Default for BaselinePrior {
    fn default() -> Self {
        Self {
            alpha0: 1.0,
            mu0_sd: 1.0,
            gamma_sd: 1.0,
            zeta_sd: 1.0,
            phi0_sd: 1.0,
            eps0_pi: 0.1,
            eps0_spike: 0.05,
            eps0_slab: 0.5,
            eps0_tau0: 0.5,
            eps0_slab_cap: 1.0,
            eps0_slab_sd: 1.0,
            log_phi_mean: 2f64.ln(),
            log_phi_sd: 1.0,
            h0_pi: 0.5,
            h0_spike: 0.01,
            h0_slab: 0.25,
        }
    }
}

impl BaselinePrior {
    /// Validate the hyper-parameters.
    pub fn validate(&self) -> Result<(), DagError> {
        let positive = [
            ("alpha0", self.alpha0),
            ("mu0_sd", self.mu0_sd),
            ("gamma_sd", self.gamma_sd),
            ("zeta_sd", self.zeta_sd),
            ("phi0_sd", self.phi0_sd),
            ("eps0_spike", self.eps0_spike),
            ("eps0_slab", self.eps0_slab),
            ("eps0_tau0", self.eps0_tau0),
            ("eps0_slab_cap", self.eps0_slab_cap),
            ("eps0_slab_sd", self.eps0_slab_sd),
            ("log_phi_sd", self.log_phi_sd),
            ("h0_spike", self.h0_spike),
            ("h0_slab", self.h0_slab),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(DagError::Data(format!(
                    "prior {name} must be positive and finite"
                )));
            }
        }
        if !(self.eps0_pi > 0.0 && self.eps0_pi < 1.0) {
            return Err(DagError::Data(
                "prior eps0_pi must lie in (0, 1)".to_string(),
            ));
        }
        if !(self.h0_pi > 0.0 && self.h0_pi < 1.0) {
            return Err(DagError::Data("prior h0_pi must lie in (0, 1)".to_string()));
        }
        if !self.log_phi_mean.is_finite() {
            return Err(DagError::Data(
                "prior log_phi_mean must be finite".to_string(),
            ));
        }
        Ok(())
    }
}

/// Parameters of the baseline model in their constrained space.
///
/// `h0` is `k x n_genes` with columns summing to one, `u` is `n_cells x k`
/// with rows summing to one, `gamma` is `k x n_cell_type`, `zeta` is
/// `k x n_batch`, `mu0` / `phi0` have `k` entries, `psi0` is `k x n_terms`,
/// `eps0` is `k x n_genes` and `phi` is the negative-binomial concentration.
#[derive(Clone, Debug, PartialEq)]
pub struct BaselineParams {
    pub h0: Vec<f64>,
    pub u: Vec<f64>,
    pub gamma: Vec<f64>,
    pub zeta: Vec<f64>,
    pub mu0: Vec<f64>,
    pub phi0: Vec<f64>,
    pub psi0: Vec<f64>,
    pub eps0: Vec<f64>,
    pub phi: f64,
}
