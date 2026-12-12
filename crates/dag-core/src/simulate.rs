//! Prior predictive draws and count simulation for the baseline model.

use nuts_rs::rand::{RngExt, SeedableRng, distr::Distribution, rngs::StdRng};
use statrs::distribution::NegativeBinomial;

use crate::annotation::AnnotationTerm;
use crate::model::BaselineModel;
use crate::params::{BaselineParams, BaselinePrior};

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
        // Fill the blocks in the same order as the unconstrained layout:
        // u, gamma, zeta, mu0, phi0, psi0, eps0, log phi.
        let mut offset = 0;
        for _ in 0..n * (k - 1) {
            theta[offset] = normal(&mut rng, 1.0);
            offset += 1;
        }
        for _ in 0..k * t {
            theta[offset] = normal(&mut rng, prior.gamma_sd);
            offset += 1;
        }
        for _ in 0..k * b {
            theta[offset] = normal(&mut rng, prior.zeta_sd);
            offset += 1;
        }
        for _ in 0..k {
            theta[offset] = normal(&mut rng, prior.mu0_sd);
            offset += 1;
        }
        for _ in 0..k {
            theta[offset] = normal(&mut rng, prior.phi0_sd);
            offset += 1;
        }
        for _ in 0..k * a {
            theta[offset] = normal(&mut rng, 1.0);
            offset += 1;
        }
        for _ in 0..k.saturating_sub(1) * g {
            let sd = if rng.random::<f64>() < prior.eps0_pi {
                prior.eps0_slab
            } else {
                prior.eps0_spike
            };
            theta[offset] = normal(&mut rng, sd);
            offset += 1;
        }
        theta[offset] = prior.log_phi_mean + normal(&mut rng, prior.log_phi_sd);
        debug_assert_eq!(offset + 1, self.dim());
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
