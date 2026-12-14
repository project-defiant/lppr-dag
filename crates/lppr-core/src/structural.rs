//! Structural effects of perturbation, donor and cell type on programme usage.
//!
//! This is stage 3 of the LPPR-DAG: the compositional regression
//!
//! ```text
//! U[c, :] ~ Dirichlet(alpha0 * softmax(
//!     mu0 + gamma[:, t[c]] + delta[d[c], p[c], :] + b[c] . zeta))
//! ```
//!
//! with a hierarchical donor effect `delta[d, p, k] ~ Normal(0, tau_d^2)` and a
//! marker-anchored cell-type effect `gamma[k, t]` (entries outside the marker
//! mask are structural zeros). The parameterisation and gauge choices are
//! documented in `docs/decisions.md`.
//!
//! Adapted from the LPPR proof of concept (`opentargets/LPPR`,
//! `crates/lppr-core`): the Dirichlet composition likelihood, the NUTS
//! plumbing and the sampler settings follow that model.

use crate::error::LpprError;
use crate::sampler::{SampleOutput, SampleSettings, run_nuts};
use nuts_rs::rand::{RngExt, SeedableRng, distr::Distribution, rngs::StdRng};
use nuts_rs::{CpuLogpFunc, HasDims, LogpError};
use statrs::distribution::Gamma;
use statrs::function::gamma::{digamma, ln_gamma};
use std::collections::HashMap;

/// Observation-level data of the structural-effects model.
///
/// `y` is the `n x k` programme usage matrix (row-major, each row a strictly
/// positive composition), `donor`, `pert` and `cell_type` are the design
/// labels of every cell, `covariates` is the `n x n_covariate` batch matrix
/// and `marker_mask` is the `k x n_cell_type` marker anchoring: programme `j`
/// may load on cell type `t` only when `marker_mask[j * n_cell_type + t]` is
/// true.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuralData {
    pub n: usize,
    pub k: usize,
    pub y: Vec<f64>,
    pub donor: Vec<usize>,
    pub n_donor: usize,
    pub pert: Vec<usize>,
    pub n_pert: usize,
    pub cell_type: Vec<usize>,
    pub n_cell_type: usize,
    pub covariates: Vec<f64>,
    pub n_covariate: usize,
    pub marker_mask: Vec<bool>,
}

/// Tolerance for "row sums to one" checks on compositions.
const SIMPLEX_TOL: f64 = 1e-6;

impl StructuralData {
    /// Build a data set, validating shapes, labels and the simplex.
    ///
    /// Requirements: `k >= 2`, `y` is `n x k` with `n = y.len() / k`, every
    /// row strictly positive and summing to one within `1e-6`, the labels have
    /// length `n` and lie in their range, the covariate matrix is
    /// `n x n_covariate` and finite, and the marker mask is
    /// `k x n_cell_type`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        y: Vec<f64>,
        k: usize,
        donor: Vec<usize>,
        n_donor: usize,
        pert: Vec<usize>,
        n_pert: usize,
        cell_type: Vec<usize>,
        n_cell_type: usize,
        covariates: Vec<f64>,
        n_covariate: usize,
        marker_mask: Vec<bool>,
    ) -> Result<Self, LpprError> {
        if k < 2 {
            return Err(LpprError::Shape(format!("need k >= 2, got k = {k}")));
        }
        if y.is_empty() || !y.len().is_multiple_of(k) {
            return Err(LpprError::Shape(format!(
                "y must hold a whole number of rows of k = {k} entries, got {}",
                y.len()
            )));
        }
        let n = y.len() / k;
        for (name, len) in [("donor", donor.len()), ("pert", pert.len())] {
            if len != n {
                return Err(LpprError::Shape(format!(
                    "{name} must have n = {n} entries, got {len}"
                )));
            }
        }
        if cell_type.len() != n {
            return Err(LpprError::Shape(format!(
                "cell_type must have n = {n} entries, got {}",
                cell_type.len()
            )));
        }
        if n_donor == 0 || n_pert == 0 || n_cell_type == 0 {
            return Err(LpprError::Shape(
                "need at least one donor, perturbation and cell type".to_string(),
            ));
        }
        if covariates.len() != n * n_covariate {
            return Err(LpprError::Shape(format!(
                "covariates must be n x n_covariate = {} entries, got {}",
                n * n_covariate,
                covariates.len()
            )));
        }
        if marker_mask.len() != k * n_cell_type {
            return Err(LpprError::Shape(format!(
                "marker_mask must be k x n_cell_type = {} entries, got {}",
                k * n_cell_type,
                marker_mask.len()
            )));
        }
        if let Some((idx, v)) = y
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite() || **v <= 0.0)
        {
            return Err(LpprError::Value(format!(
                "y[{idx}] must be finite and strictly positive for a Dirichlet likelihood, got {v}"
            )));
        }
        for (i, row) in y.chunks(k).enumerate() {
            let sum: f64 = row.iter().sum();
            if (sum - 1.0).abs() > SIMPLEX_TOL {
                return Err(LpprError::Value(format!(
                    "y row {i} sums to {sum}, not one"
                )));
            }
        }
        for (name, values, upper) in [
            ("donor", &donor, n_donor),
            ("pert", &pert, n_pert),
            ("cell_type", &cell_type, n_cell_type),
        ] {
            if let Some((idx, v)) = values.iter().enumerate().find(|(_, v)| **v >= upper) {
                return Err(LpprError::Value(format!(
                    "{name}[{idx}] = {v} is outside 0..{upper}"
                )));
            }
        }
        if let Some((idx, v)) = covariates.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(LpprError::Value(format!(
                "covariates[{idx}] is not finite: {v}"
            )));
        }
        Ok(Self {
            n,
            k,
            y,
            donor,
            n_donor,
            pert,
            n_pert,
            cell_type,
            n_cell_type,
            covariates,
            n_covariate,
            marker_mask,
        })
    }

    /// Donor x perturbation group of cell `i`.
    pub fn group(&self, i: usize) -> usize {
        self.donor[i] * self.n_pert + self.pert[i]
    }

    /// Number of donor x perturbation groups.
    pub fn n_group(&self) -> usize {
        self.n_donor * self.n_pert
    }

    /// Whether programme `j` is a marker of cell type `t`.
    pub fn is_marker(&self, j: usize, t: usize) -> bool {
        self.marker_mask[j * self.n_cell_type + t]
    }
}

/// Prior hyper-parameters of the structural-effects model.
///
/// All effects are centred at zero. `tau_d_scale` is the scale of the
/// half-normal prior on the donor heterogeneity `tau_d`; `log_alpha0_mean`
/// and `log_alpha0_sd` are the normal prior on the log Dirichlet
/// concentration.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuralPrior {
    pub tau_mu0: f64,
    pub tau_gamma: f64,
    pub tau_zeta: f64,
    pub tau_d_scale: f64,
    pub log_alpha0_mean: f64,
    pub log_alpha0_sd: f64,
}

impl Default for StructuralPrior {
    fn default() -> Self {
        Self {
            tau_mu0: 1.0,
            tau_gamma: 0.5,
            tau_zeta: 0.5,
            tau_d_scale: 0.5,
            log_alpha0_mean: 20.0f64.ln(),
            log_alpha0_sd: 1.0,
        }
    }
}

impl StructuralPrior {
    /// Validate the hyper-parameters: every scale must be finite and positive.
    pub fn validate(&self) -> Result<(), LpprError> {
        for (name, value) in [
            ("tau_mu0", self.tau_mu0),
            ("tau_gamma", self.tau_gamma),
            ("tau_zeta", self.tau_zeta),
            ("tau_d_scale", self.tau_d_scale),
            ("log_alpha0_sd", self.log_alpha0_sd),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(LpprError::NotPositive(name, value));
            }
        }
        if !self.log_alpha0_mean.is_finite() {
            return Err(LpprError::Value(format!(
                "log_alpha0_mean must be finite, got {}",
                self.log_alpha0_mean
            )));
        }
        Ok(())
    }
}

/// Parameters of the structural-effects model.
///
/// `gamma` is stored as the full `k x n_cell_type` matrix (row-major) with
/// structural zeros outside the marker mask, `delta` is the donor x
/// perturbation effect flattened group-major (`group = donor * n_pert + pert`,
/// then programme), and `zeta` is the `n_covariate x k` batch effect.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuralParams {
    pub mu0: Vec<f64>,
    pub gamma: Vec<f64>,
    pub delta: Vec<f64>,
    pub log_tau_d: f64,
    pub zeta: Vec<f64>,
    pub log_alpha0: f64,
}

impl StructuralParams {
    /// All-zero effects with unit-scale hyper-parameters (`tau_d = 1`,
    /// `alpha0 = 1`).
    pub fn zeros(data: &StructuralData) -> Self {
        Self {
            mu0: vec![0.0; data.k],
            gamma: vec![0.0; data.k * data.n_cell_type],
            delta: vec![0.0; data.n_group() * data.k],
            log_tau_d: 0.0,
            zeta: vec![0.0; data.n_covariate * data.k],
            log_alpha0: 0.0,
        }
    }

    /// Donor heterogeneity scale.
    pub fn tau_d(&self) -> f64 {
        self.log_tau_d.exp()
    }

    /// Dirichlet concentration.
    pub fn alpha0(&self) -> f64 {
        self.log_alpha0.exp()
    }
}

/// Settings for [`StructuralModel::map_fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct MapSettings {
    /// Number of Adam steps.
    pub steps: usize,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// First-moment decay.
    pub beta1: f64,
    /// Second-moment decay.
    pub beta2: f64,
    /// Numerical stabiliser of the Adam denominator.
    pub eps: f64,
}

impl Default for MapSettings {
    fn default() -> Self {
        Self {
            steps: 2000,
            learning_rate: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }
}

/// Output of [`StructuralModel::map_fit`].
#[derive(Clone, Debug)]
pub struct MapOutput {
    /// Best parameters seen.
    pub params: StructuralParams,
    /// Log density at the best parameters.
    pub logp: f64,
    /// Log density at the last iterate (diagnostic of a late oscillation).
    pub last_logp: f64,
    /// Number of Adam steps requested.
    pub steps: usize,
}

/// Structural-effects model: data plus prior hyper-parameters.
#[derive(Clone, Debug)]
pub struct StructuralModel {
    data: StructuralData,
    prior: StructuralPrior,
}

impl StructuralModel {
    /// Create a model with the default prior.
    pub fn new(data: StructuralData) -> Self {
        Self {
            data,
            prior: StructuralPrior::default(),
        }
    }

    /// Replace the prior hyper-parameters.
    pub fn with_prior(mut self, prior: StructuralPrior) -> Self {
        self.prior = prior;
        self
    }

    pub fn data(&self) -> &StructuralData {
        &self.data
    }

    pub fn prior(&self) -> &StructuralPrior {
        &self.prior
    }

    /// Draw a parameter set from the prior, including the hyper-parameters.
    ///
    /// `mu0`, the marker entries of `gamma`, `delta` and `zeta` are centred
    /// Normals at their prior scales, `tau_d` is half-Normal at
    /// `tau_d_scale`, and `log alpha0` is Normal at `log_alpha0_mean` with sd
    /// `log_alpha0_sd`. The draw is reproducible from `seed` and is the
    /// reference truth for SBC.
    pub fn sample_prior(&self, seed: u64) -> StructuralParams {
        let mut rng = StdRng::seed_from_u64(seed);
        let d = &self.data;
        let p = &self.prior;
        let mu0 = (0..d.k)
            .map(|_| p.tau_mu0 * standard_normal(&mut rng))
            .collect();
        let gamma = d
            .marker_mask
            .iter()
            .map(|marker| {
                if *marker {
                    p.tau_gamma * standard_normal(&mut rng)
                } else {
                    0.0
                }
            })
            .collect();
        let tau_d = (p.tau_d_scale * standard_normal(&mut rng)).abs();
        let delta = (0..d.n_group() * d.k)
            .map(|_| tau_d * standard_normal(&mut rng))
            .collect();
        let zeta = (0..d.n_covariate * d.k)
            .map(|_| p.tau_zeta * standard_normal(&mut rng))
            .collect();
        let log_alpha0 = p.log_alpha0_mean + p.log_alpha0_sd * standard_normal(&mut rng);
        StructuralParams {
            mu0,
            gamma,
            delta,
            log_tau_d: tau_d.ln(),
            zeta,
            log_alpha0,
        }
    }

    /// Draw usage compositions from the Dirichlet likelihood at `params`.
    ///
    /// Row-major `n x k`; every row is strictly positive and sums to one, and
    /// the draw is reproducible from `seed`.
    pub fn simulate_usage(&self, params: &StructuralParams, seed: u64) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        let k = self.data.k;
        let alpha0 = params.alpha0();
        let mut y = vec![0.0; self.data.n * k];
        for i in 0..self.data.n {
            let m = self.cell_composition(params, i);
            let mut sum = 0.0;
            for j in 0..k {
                let draw = Gamma::new((alpha0 * m[j]).max(1e-12), 1.0)
                    .expect("positive gamma shape")
                    .sample(&mut rng);
                y[i * k + j] = draw;
                sum += draw;
            }
            for j in 0..k {
                y[i * k + j] /= sum;
            }
        }
        y
    }

    /// Number of free cell-type effects: the number of allowed marker pairs.
    pub fn gamma_dim(&self) -> usize {
        self.data.marker_mask.iter().filter(|m| **m).count()
    }

    /// Number of free parameters (the NUTS dimension).
    ///
    /// Layout: `[mu0 (k), gamma free (n_marker), delta (n_group * k),
    /// log_tau_d (1), zeta (n_covariate * k), log_alpha0 (1)]`.
    pub fn param_dim(&self) -> usize {
        let d = &self.data;
        d.k + self.gamma_dim() + d.n_group() * d.k + 1 + d.n_covariate * d.k + 1
    }

    /// Linear predictor `eta` of cell `i`.
    fn linear_predictor(&self, params: &StructuralParams, i: usize, eta: &mut [f64]) {
        let d = &self.data;
        let t = d.cell_type[i];
        let g = d.group(i);
        for (j, e) in eta.iter_mut().enumerate() {
            let mut value =
                params.mu0[j] + params.gamma[j * d.n_cell_type + t] + params.delta[g * d.k + j];
            for q in 0..d.n_covariate {
                value += d.covariates[i * d.n_covariate + q] * params.zeta[q * d.k + j];
            }
            *e = value;
        }
    }

    /// Predicted usage composition of cell `i`.
    pub fn cell_composition(&self, params: &StructuralParams, i: usize) -> Vec<f64> {
        let k = self.data.k;
        let mut eta = vec![0.0; k];
        let mut m = vec![0.0; k];
        self.linear_predictor(params, i, &mut eta);
        softmax(&eta, &mut m);
        m
    }

    /// Mean predicted usage per programme, averaged over cells.
    pub fn mean_composition(&self, params: &StructuralParams) -> Vec<f64> {
        let k = self.data.k;
        let mut mean = vec![0.0; k];
        let mut eta = vec![0.0; k];
        let mut m = vec![0.0; k];
        for i in 0..self.data.n {
            self.linear_predictor(params, i, &mut eta);
            softmax(&eta, &mut m);
            for j in 0..k {
                mean[j] += m[j];
            }
        }
        mean.iter_mut().for_each(|v| *v /= self.data.n as f64);
        mean
    }

    /// Whether the parameter shapes and the structural zeros are valid.
    fn params_valid(&self, params: &StructuralParams) -> bool {
        let d = &self.data;
        if params.mu0.len() != d.k
            || params.gamma.len() != d.k * d.n_cell_type
            || params.delta.len() != d.n_group() * d.k
            || params.zeta.len() != d.n_covariate * d.k
        {
            return false;
        }
        let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
        finite(&params.mu0)
            && finite(&params.gamma)
            && finite(&params.delta)
            && finite(&params.zeta)
            && params.log_tau_d.is_finite()
            && params.log_alpha0.is_finite()
            && params.tau_d() > 0.0
            && params.tau_d().is_finite()
            && params.alpha0() > 0.0
            && params.alpha0().is_finite()
            && (0..d.k).all(|j| {
                (0..d.n_cell_type)
                    .all(|t| d.is_marker(j, t) || params.gamma[j * d.n_cell_type + t] == 0.0)
            })
    }

    /// Dirichlet log likelihood of the usage compositions.
    pub fn log_likelihood(&self, params: &StructuralParams) -> f64 {
        if !self.params_valid(params) {
            return f64::NEG_INFINITY;
        }
        let d = &self.data;
        let alpha0 = params.alpha0();
        let mut eta = vec![0.0; d.k];
        let mut m = vec![0.0; d.k];
        let mut ll = 0.0;
        for i in 0..d.n {
            self.linear_predictor(params, i, &mut eta);
            softmax(&eta, &mut m);
            ll += ln_gamma(alpha0);
            for (j, m_j) in m.iter().enumerate() {
                let a = alpha0 * m_j;
                ll -= ln_gamma(a);
                ll += (a - 1.0) * d.y[i * d.k + j].ln();
            }
        }
        ll
    }

    /// Log prior density in the unconstrained parameterisation.
    ///
    /// `log_tau_d` and `log_alpha0` are the sampled coordinates, so the
    /// half-normal on `tau_d` carries its `log tau_d` Jacobian and the normal
    /// on `log_alpha0` is direct. Constants independent of the parameters are
    /// dropped.
    pub fn log_prior(&self, params: &StructuralParams) -> f64 {
        if !self.params_valid(params) {
            return f64::NEG_INFINITY;
        }
        let p = &self.prior;
        let mut lp = 0.0;
        for v in &params.mu0 {
            lp -= 0.5 * (v / p.tau_mu0).powi(2);
        }
        let d = &self.data;
        for (idx, v) in params.gamma.iter().enumerate() {
            if d.marker_mask[idx] {
                lp -= 0.5 * (v / p.tau_gamma).powi(2);
            }
        }
        let tau_d = params.tau_d();
        for v in &params.delta {
            lp -= 0.5 * (v / tau_d).powi(2);
        }
        lp -= params.delta.len() as f64 * tau_d.ln();
        // Half-normal on tau_d plus the Jacobian of tau_d = exp(log tau_d).
        lp += params.log_tau_d - 0.5 * (tau_d / p.tau_d_scale).powi(2);
        for v in &params.zeta {
            lp -= 0.5 * (v / p.tau_zeta).powi(2);
        }
        let z = (params.log_alpha0 - p.log_alpha0_mean) / p.log_alpha0_sd;
        lp -= 0.5 * z * z;
        lp
    }

    /// Joint log density of the data and the parameters.
    pub fn logp(&self, params: &StructuralParams) -> f64 {
        if !self.params_valid(params) {
            return f64::NEG_INFINITY;
        }
        self.log_likelihood(params) + self.log_prior(params)
    }

    /// Gradient of [`Self::logp`] with respect to the free parameters.
    ///
    /// The layout matches [`Self::param_dim`]; the marker-masked entries of
    /// `gamma` are absent. Returns a vector of `NaN`s outside the domain.
    pub fn grad(&self, params: &StructuralParams) -> Vec<f64> {
        let dim = self.param_dim();
        if !self.params_valid(params) {
            return vec![f64::NAN; dim];
        }
        let d = &self.data;
        let k = d.k;
        let alpha0 = params.alpha0();
        let n_marker = self.gamma_dim();
        let n_group = d.n_group();
        let mut g_mu0 = vec![0.0; k];
        let mut g_gamma = vec![0.0; k * d.n_cell_type];
        let mut g_delta = vec![0.0; n_group * k];
        let mut g_zeta = vec![0.0; d.n_covariate * k];
        let mut g_log_alpha0 = 0.0;
        let mut eta = vec![0.0; k];
        let mut m = vec![0.0; k];
        let mut g = vec![0.0; k];
        for i in 0..d.n {
            self.linear_predictor(params, i, &mut eta);
            softmax(&eta, &mut m);
            let mut g_dot_m = 0.0;
            for j in 0..k {
                let a = alpha0 * m[j];
                g[j] = digamma(alpha0) - digamma(a) + d.y[i * k + j].ln();
                g_dot_m += g[j] * m[j];
                g_log_alpha0 += a * g[j];
            }
            let t = d.cell_type[i];
            let group = d.group(i);
            for j in 0..k {
                let d_eta = alpha0 * m[j] * (g[j] - g_dot_m);
                g_mu0[j] += d_eta;
                g_gamma[j * d.n_cell_type + t] += d_eta;
                g_delta[group * k + j] += d_eta;
                for q in 0..d.n_covariate {
                    g_zeta[q * k + j] += d.covariates[i * d.n_covariate + q] * d_eta;
                }
            }
        }
        // Prior gradients in the same coordinates.
        let p = &self.prior;
        for (j, v) in g_mu0.iter_mut().enumerate() {
            *v -= params.mu0[j] / (p.tau_mu0 * p.tau_mu0);
        }
        let tau_d = params.tau_d();
        let mut sum_delta2 = 0.0;
        for (j, v) in g_delta.iter_mut().enumerate() {
            *v -= params.delta[j] / (tau_d * tau_d);
            sum_delta2 += params.delta[j] * params.delta[j];
        }
        let g_log_tau_d = sum_delta2 / (tau_d * tau_d) - params.delta.len() as f64 + 1.0
            - (tau_d / p.tau_d_scale).powi(2);
        for (idx, v) in g_gamma.iter_mut().enumerate() {
            if d.marker_mask[idx] {
                *v -= params.gamma[idx] / (p.tau_gamma * p.tau_gamma);
            }
        }
        for (q, v) in g_zeta.iter_mut().enumerate() {
            *v -= params.zeta[q] / (p.tau_zeta * p.tau_zeta);
        }
        g_log_alpha0 -=
            (params.log_alpha0 - p.log_alpha0_mean) / (p.log_alpha0_sd * p.log_alpha0_sd);

        let mut out = Vec::with_capacity(dim);
        out.extend_from_slice(&g_mu0);
        out.extend(
            (0..k * d.n_cell_type)
                .filter(|idx| d.marker_mask[*idx])
                .map(|idx| g_gamma[idx]),
        );
        debug_assert_eq!(out.len(), k + n_marker);
        out.extend_from_slice(&g_delta);
        out.push(g_log_tau_d);
        out.extend_from_slice(&g_zeta);
        out.push(g_log_alpha0);
        out
    }

    /// Joint log density and gradient, sharing one pass over the data.
    pub fn logp_grad(&self, params: &StructuralParams) -> (f64, Vec<f64>) {
        let lp = self.logp(params);
        if !lp.is_finite() {
            return (lp, vec![f64::NAN; self.param_dim()]);
        }
        (lp, self.grad(params))
    }

    /// Map an unconstrained vector to model parameters.
    ///
    /// `tau_d` and `alpha0` are `exp` of their coordinates; the masked
    /// cell-type entries are filled with structural zeros.
    pub fn constrain(&self, unconstrained: &[f64]) -> Result<StructuralParams, LpprError> {
        let d = &self.data;
        let expected = self.param_dim();
        if unconstrained.len() != expected {
            return Err(LpprError::ParamDim {
                expected,
                got: unconstrained.len(),
            });
        }
        if let Some((idx, v)) = unconstrained
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(LpprError::Value(format!(
                "unconstrained[{idx}] is not finite: {v}"
            )));
        }
        let mut idx = 0;
        let mu0 = unconstrained[idx..idx + d.k].to_vec();
        idx += d.k;
        let mut gamma = vec![0.0; d.k * d.n_cell_type];
        for (entry, allowed) in gamma.iter_mut().zip(&d.marker_mask) {
            if *allowed {
                *entry = unconstrained[idx];
                idx += 1;
            }
        }
        let delta = unconstrained[idx..idx + d.n_group() * d.k].to_vec();
        idx += d.n_group() * d.k;
        let log_tau_d = unconstrained[idx];
        idx += 1;
        let zeta = unconstrained[idx..idx + d.n_covariate * d.k].to_vec();
        idx += d.n_covariate * d.k;
        let log_alpha0 = unconstrained[idx];
        let tau_d = log_tau_d.exp();
        if tau_d <= 0.0 || !tau_d.is_finite() {
            return Err(LpprError::NotPositive("tau_d", tau_d));
        }
        let alpha0 = log_alpha0.exp();
        if alpha0 <= 0.0 || !alpha0.is_finite() {
            return Err(LpprError::NotPositive("alpha0", alpha0));
        }
        Ok(StructuralParams {
            mu0,
            gamma,
            delta,
            log_tau_d,
            zeta,
            log_alpha0,
        })
    }

    /// Map model parameters to the unconstrained vector.
    ///
    /// Errors when a non-marker `gamma` entry is non-zero: those entries are
    /// structural zeros, not a gauge to project away.
    pub fn unconstrain(&self, params: &StructuralParams) -> Result<Vec<f64>, LpprError> {
        if !self.params_valid(params) {
            return Err(LpprError::Value(
                "parameters are not finite or violate the structural zeros".to_string(),
            ));
        }
        let d = &self.data;
        let mut out = Vec::with_capacity(self.param_dim());
        out.extend_from_slice(&params.mu0);
        out.extend(
            params
                .gamma
                .iter()
                .zip(&d.marker_mask)
                .filter(|(_, allowed)| **allowed)
                .map(|(v, _)| *v),
        );
        out.extend_from_slice(&params.delta);
        out.push(params.log_tau_d);
        out.extend_from_slice(&params.zeta);
        out.push(params.log_alpha0);
        Ok(out)
    }

    /// Draw from the posterior with NUTS.
    ///
    /// The sampler targets [`Self::logp`] in the unconstrained coordinates of
    /// [`Self::constrain`].
    pub fn sample(
        &self,
        settings: &SampleSettings,
    ) -> Result<SampleOutput<StructuralParams>, LpprError> {
        let raw = run_nuts(
            StructuralPosterior { model: self },
            self.param_dim(),
            settings,
        )?;
        let mut draws = Vec::with_capacity(raw.positions.len());
        for position in &raw.positions {
            draws.push(
                self.constrain(position)
                    .map_err(|e| LpprError::Sampler(e.to_string()))?,
            );
        }
        Ok(SampleOutput {
            draws,
            diverging: raw.diverging,
            divergences: raw.divergences,
            step_size: raw.step_size,
        })
    }

    /// Maximum a posteriori fit with Adam on the unconstrained coordinates.
    ///
    /// Useful as a fast point estimate, a NUTS initialisation and the
    /// recovery check of the simulated-data validation. The best position
    /// seen (by [`Self::logp`]) is returned, so a late oscillation cannot
    /// degrade the fit.
    pub fn map_fit(
        &self,
        init: &StructuralParams,
        settings: &MapSettings,
    ) -> Result<MapOutput, LpprError> {
        if settings.steps == 0 {
            return Err(LpprError::Value("steps must be positive".to_string()));
        }
        if !(settings.learning_rate > 0.0 && settings.learning_rate.is_finite()) {
            return Err(LpprError::Value(format!(
                "learning_rate must be positive, got {}",
                settings.learning_rate
            )));
        }
        let mut u = self.unconstrain(init)?;
        let dim = u.len();
        let mut m = vec![0.0; dim];
        let mut v = vec![0.0; dim];
        let mut best_u = u.clone();
        let mut best_lp = self.logp(&self.constrain(&u)?);
        let mut last_lp = best_lp;
        for t in 1..=settings.steps {
            let params = match self.constrain(&u) {
                Ok(p) => p,
                Err(_) => break,
            };
            let (lp, g) = self.logp_grad(&params);
            if !lp.is_finite() || g.iter().any(|x| !x.is_finite()) {
                break;
            }
            last_lp = lp;
            if lp > best_lp {
                best_lp = lp;
                best_u.clone_from(&u);
            }
            let b1 = 1.0 - settings.beta1.powf(t as f64);
            let b2 = 1.0 - settings.beta2.powf(t as f64);
            for i in 0..dim {
                m[i] = settings.beta1 * m[i] + (1.0 - settings.beta1) * g[i];
                v[i] = settings.beta2 * v[i] + (1.0 - settings.beta2) * g[i] * g[i];
                let m_hat = m[i] / b1;
                let v_hat = v[i] / b2;
                u[i] += settings.learning_rate * m_hat / (v_hat.sqrt() + settings.eps);
            }
        }
        Ok(MapOutput {
            params: self.constrain(&best_u)?,
            logp: best_lp,
            last_logp: last_lp,
            steps: settings.steps,
        })
    }

    /// Dimension labels of the unconstrained vector, for sampler diagnostics.
    pub(crate) fn posterior_dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([
            ("mu0".to_string(), self.data.k as u64),
            ("gamma".to_string(), self.gamma_dim() as u64),
            (
                "delta".to_string(),
                (self.data.n_group() * self.data.k) as u64,
            ),
            ("log_tau_d".to_string(), 1),
            (
                "zeta".to_string(),
                (self.data.n_covariate * self.data.k) as u64,
            ),
            ("log_alpha0".to_string(), 1),
        ])
    }
}

/// Numerically stable softmax.
fn softmax(eta: &[f64], out: &mut [f64]) {
    let max = eta.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for (o, e) in out.iter_mut().zip(eta) {
        *o = (e - max).exp();
        sum += *o;
    }
    for o in out.iter_mut() {
        *o /= sum;
    }
}

/// Standard normal draw by Box-Muller, on the `nuts-rs` RNG.
fn standard_normal<R: RngExt + ?Sized>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().max(f64::MIN_POSITIVE);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Unnormalised posterior over the unconstrained parameters, as seen by NUTS.
struct StructuralPosterior<'a> {
    model: &'a StructuralModel,
}

#[derive(Debug, thiserror::Error)]
#[error("posterior position is outside the model domain")]
struct PosteriorError;

impl LogpError for PosteriorError {
    fn is_recoverable(&self) -> bool {
        false
    }
}

impl HasDims for StructuralPosterior<'_> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        self.model.posterior_dim_sizes()
    }
}

impl CpuLogpFunc for StructuralPosterior<'_> {
    type LogpError = PosteriorError;
    type ExpandedVector = Vec<f64>;
    type FlowParameters = ();

    fn dim(&self) -> usize {
        self.model.param_dim()
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, Self::LogpError> {
        let params = match self.model.constrain(position) {
            Ok(p) => p,
            Err(_) => {
                gradient.fill(0.0);
                return Ok(f64::NEG_INFINITY);
            }
        };
        let lp = self.model.logp(&params);
        if !lp.is_finite() {
            gradient.fill(0.0);
            return Ok(f64::NEG_INFINITY);
        }
        let g = self.model.grad(&params);
        gradient.copy_from_slice(&g);
        Ok(lp)
    }

    fn expand_vector<R: nuts_rs::rand::Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        position: &[f64],
    ) -> Result<Self::ExpandedVector, nuts_rs::CpuMathError> {
        Ok(position.to_vec())
    }
}
