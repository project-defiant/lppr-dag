//! Prior predictive draws and count simulation for the baseline model.

use nuts_rs::rand::{RngExt, SeedableRng, distr::Distribution, rngs::StdRng};
use statrs::distribution::{Gamma, NegativeBinomial};

use crate::annotation::AnnotationTerm;
use crate::model::BaselineModel;
use crate::params::{BaselineParams, BaselinePrior};

fn centre(values: &mut [f64]) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    for value in values {
        *value -= mean;
    }
}

fn double_centre(values: &mut [f64], k: usize, t: usize) {
    for j in 0..k {
        let mean = values[j * t..(j + 1) * t].iter().sum::<f64>() / t as f64;
        for ct in 0..t {
            values[j * t + ct] -= mean;
        }
    }
    for ct in 0..t {
        let mean = (0..k).map(|j| values[j * t + ct]).sum::<f64>() / k as f64;
        for j in 0..k {
            values[j * t + ct] -= mean;
        }
    }
}

fn standard_normal<R: RngExt + ?Sized>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().max(f64::MIN_POSITIVE);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn normal<R: RngExt + ?Sized>(rng: &mut R, sd: f64) -> f64 {
    sd * standard_normal(rng)
}

/// Draw from a half-Cauchy(0, `scale`) by inverting its CDF.
fn half_cauchy<R: RngExt + ?Sized>(rng: &mut R, scale: f64) -> f64 {
    let u: f64 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
    scale * (std::f64::consts::PI * u / 2.0).tan()
}

impl<A: AnnotationTerm> BaselineModel<A> {
    /// Draw a parameter set from the prior, in the constrained space.
    ///
    /// The gauge-fixed effects are drawn as their *expanded* values from the
    /// priors of the model and then projected onto the free block, so the
    /// free coordinates carry the restricted prior (`gamma` double-centred,
    /// `mu0`/`phi0` zero-sum, `eps0` columns zero-sum). U is drawn from its
    /// actual prior `Dirichlet(alpha0 * m0)`, with m0 the softmax of the
    /// structured effects.
    pub fn sample_prior(&self, seed: u64) -> BaselineParams {
        let theta = self.sample_prior_theta(seed);
        self.constrain(&theta)
            .expect("prior draw has the model dimension")
    }

    /// Draw the full unconstrained prior vector, auxiliary shrinkage
    /// coordinates included.
    ///
    /// [`Self::sample_prior`] returns the constrained parameters, which do
    /// not depend on the auxiliary coordinates; this is the draw a caller
    /// needs to simulate from or to rank the whole state.
    pub fn sample_prior_theta(&self, seed: u64) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = self.data().n_cells();
        let k = self.data().n_programmes();
        let g = self.data().n_genes();
        let t = self.data().n_cell_type();
        let b = self.data().n_batch();
        let a = self.annotation().n_terms();
        let prior: &BaselinePrior = self.prior();
        let layout = *self.layout();
        let mut theta = vec![0.0; self.dim()];

        let mut gamma = vec![0.0; k * t];
        for value in gamma.iter_mut() {
            *value = normal(&mut rng, prior.gamma_sd);
        }
        double_centre(&mut gamma, k, t);
        let mut offset = layout.gamma;
        for j in 0..k.saturating_sub(1) {
            for ct in 0..t.saturating_sub(1) {
                theta[offset] = gamma[j * t + ct];
                offset += 1;
            }
        }

        for i in 0..k * b {
            theta[layout.zeta + i] = normal(&mut rng, prior.zeta_sd);
        }

        let mut mu0 = vec![0.0; k];
        for value in mu0.iter_mut() {
            *value = normal(&mut rng, prior.mu0_sd);
        }
        centre(&mut mu0);
        for j in 0..k.saturating_sub(1) {
            theta[layout.mu0 + j] = mu0[j];
        }
        let mut phi0 = vec![0.0; k];
        for value in phi0.iter_mut() {
            *value = normal(&mut rng, prior.phi0_sd);
        }
        centre(&mut phi0);
        for j in 0..k.saturating_sub(1) {
            theta[layout.phi0 + j] = phi0[j];
        }
        for i in 0..k * a {
            theta[layout.psi0 + i] = normal(&mut rng, 1.0);
        }

        let mut eps0 = vec![0.0; k * g];
        match self.options().eps0_prior {
            crate::params::Eps0Prior::SpikeSlab => {
                for value in eps0.iter_mut() {
                    let sd = if rng.random::<f64>() < prior.eps0_pi {
                        prior.eps0_slab
                    } else {
                        prior.eps0_spike
                    };
                    *value = normal(&mut rng, sd);
                }
            }
            crate::params::Eps0Prior::RegularisedHorseshoe => {
                // Draw the global and local scales, then the slab-capped
                // Gaussian leaves; store the scales so the state is coherent.
                let tau = half_cauchy(&mut rng, prior.eps0_tau0);
                for (i, value) in eps0.iter_mut().enumerate() {
                    let lambda = half_cauchy(&mut rng, 1.0);
                    let lambda2 = lambda * lambda;
                    let local2 =
                        prior.eps0_slab_cap * lambda2 / (prior.eps0_slab_cap + tau * tau * lambda2);
                    *value = tau * local2.sqrt() * standard_normal(&mut rng);
                    theta[layout.eps0_aux + i] = lambda.ln();
                }
                theta[layout.eps0_aux + k * g] = tau.ln();
            }
            crate::params::Eps0Prior::MarginalisedIndicator => {
                let log_slab = prior.eps0_slab.ln() + normal(&mut rng, prior.eps0_slab_sd);
                let slab = log_slab.exp();
                theta[layout.eps0_aux] = log_slab;
                for value in eps0.iter_mut() {
                    let sd = if rng.random::<f64>() < prior.eps0_pi {
                        slab
                    } else {
                        prior.eps0_spike
                    };
                    *value = normal(&mut rng, sd);
                }
            }
        }
        for gene in 0..g {
            let mean: f64 = (0..k).map(|prog| eps0[prog * g + gene]).sum::<f64>() / k as f64;
            for prog in 0..k {
                eps0[prog * g + gene] -= mean;
            }
        }
        for prog in 0..k.saturating_sub(1) {
            for gene in 0..g {
                theta[layout.eps0 + prog * g + gene] = eps0[prog * g + gene];
            }
        }

        theta[layout.log_phi] = prior.log_phi_mean + normal(&mut rng, prior.log_phi_sd);
        if self.phi_programme_dim() > 0 {
            let mut z = vec![0.0; k];
            for value in z.iter_mut() {
                *value = normal(&mut rng, self.options().phi_programme_sd);
            }
            centre(&mut z);
            for j in 0..k.saturating_sub(1) {
                theta[layout.phi_prog + j] = z[j];
            }
        }
        debug_assert_eq!(layout.dim, self.dim());

        if self.options().fixed_u.is_none() {
            let zeta = theta[layout.zeta..layout.zeta + k * b].to_vec();
            let mut v = vec![0.0; k];
            for cell in 0..n {
                for j in 0..k {
                    let mut value = mu0[j] + gamma[j * t + self.data().cell_type(cell)];
                    for batch in 0..b {
                        value += self.data().batch(cell, batch) * zeta[j * b + batch];
                    }
                    v[j] = value;
                }
                let (m0, _chain) = self.link_mean(&v);
                let mut u = vec![0.0; k];
                for j in 0..k {
                    u[j] = Gamma::new((prior.alpha0 * m0[j]).max(1e-8), 1.0)
                        .expect("positive gamma shape")
                        .sample(&mut rng)
                        .max(1e-12);
                }
                for j in 0..k - 1 {
                    theta[cell * (k - 1) + j] = u[j].ln() - u[k - 1].ln();
                }
            }
        }
        theta
    }

    /// Likelihood mean `s[c] * sum_k U[c,k] H0[k,g]`, row-major
    /// `n_cells x n_genes`.
    pub fn predictive_mean(&self, params: &BaselineParams) -> Vec<f64> {
        let n = self.data().n_cells();
        let g = self.data().n_genes();
        let k = self.data().n_programmes();
        let mut mean = vec![0.0; n * g];
        for cell in 0..n {
            for gene in 0..g {
                let mut mu = 0.0;
                for prog in 0..k {
                    mu += params.u[cell * k + prog] * params.h0[prog * g + gene];
                }
                mean[cell * g + gene] = self.data().size_factor(cell) * mu;
            }
        }
        mean
    }

    /// Draw a count matrix from the likelihood at `params`, row-major
    /// `n_cells x n_genes`, reproducible from `seed`.
    pub fn simulate_counts(&self, params: &BaselineParams, seed: u64) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mean = self.predictive_mean(params);
        let phi = params.phi;
        mean.iter()
            .map(|&m| {
                let p = phi / (phi + m);
                NegativeBinomial::new(phi, p)
                    .expect("valid negative binomial")
                    .sample(&mut rng) as f64
            })
            .collect()
    }
}
