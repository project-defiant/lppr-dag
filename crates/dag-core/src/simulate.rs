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
        let mut rng = StdRng::seed_from_u64(seed);
        let n = self.data().n_cells();
        let k = self.data().n_programmes();
        let g = self.data().n_genes();
        let t = self.data().n_cell_type();
        let b = self.data().n_batch();
        let a = self.annotation().n_terms();
        let prior: &BaselinePrior = self.prior();
        let mut theta = vec![0.0; self.dim()];

        // Blocks in layout order: u, gamma, zeta, mu0, phi0, psi0, eps0,
        // log phi. U is filled last because it depends on gamma, zeta, mu0.
        let mut offset = n * (k - 1);

        let mut gamma = vec![0.0; k * t];
        for value in gamma.iter_mut() {
            *value = normal(&mut rng, prior.gamma_sd);
        }
        double_centre(&mut gamma, k, t);
        for j in 0..k.saturating_sub(1) {
            for ct in 0..t.saturating_sub(1) {
                theta[offset] = gamma[j * t + ct];
                offset += 1;
            }
        }

        let zeta_at = offset;
        for _ in 0..k * b {
            theta[offset] = normal(&mut rng, prior.zeta_sd);
            offset += 1;
        }

        let mut mu0 = vec![0.0; k];
        for value in mu0.iter_mut() {
            *value = normal(&mut rng, prior.mu0_sd);
        }
        centre(&mut mu0);
        for value in mu0.iter().take(k - 1) {
            theta[offset] = *value;
            offset += 1;
        }
        let mut phi0 = vec![0.0; k];
        for value in phi0.iter_mut() {
            *value = normal(&mut rng, prior.phi0_sd);
        }
        centre(&mut phi0);
        for value in phi0.iter().take(k - 1) {
            theta[offset] = *value;
            offset += 1;
        }
        for _ in 0..k * a {
            theta[offset] = normal(&mut rng, 1.0);
            offset += 1;
        }

        let mut eps0 = vec![0.0; k * g];
        for value in eps0.iter_mut() {
            let sd = if rng.random::<f64>() < prior.eps0_pi {
                prior.eps0_slab
            } else {
                prior.eps0_spike
            };
            *value = normal(&mut rng, sd);
        }
        for gene in 0..g {
            let mean: f64 = (0..k).map(|prog| eps0[prog * g + gene]).sum::<f64>() / k as f64;
            for prog in 0..k {
                eps0[prog * g + gene] -= mean;
            }
        }
        for prog in 0..k.saturating_sub(1) {
            for gene in 0..g {
                theta[offset] = eps0[prog * g + gene];
                offset += 1;
            }
        }

        theta[offset] = prior.log_phi_mean + normal(&mut rng, prior.log_phi_sd);
        debug_assert_eq!(offset + 1, self.dim());

        let zeta = theta[zeta_at..zeta_at + k * b].to_vec();
        let mut v = vec![0.0; k];
        for cell in 0..n {
            for j in 0..k {
                let mut value = mu0[j] + gamma[j * t + self.data().cell_type(cell)];
                for batch in 0..b {
                    value += self.data().batch(cell, batch) * zeta[j * b + batch];
                }
                v[j] = value;
            }
            let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = v.iter().map(|x| (x - max).exp()).sum();
            let mut u = vec![0.0; k];
            for j in 0..k {
                let m0 = (v[j] - max).exp() / sum;
                u[j] = Gamma::new((prior.alpha0 * m0).max(1e-8), 1.0)
                    .expect("positive gamma shape")
                    .sample(&mut rng)
                    .max(1e-12);
            }
            for j in 0..k - 1 {
                theta[cell * (k - 1) + j] = u[j].ln() - u[k - 1].ln();
            }
        }
        self.constrain(&theta)
            .expect("prior draw has the model dimension")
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
