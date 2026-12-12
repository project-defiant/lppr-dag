//! Shared simulation helpers for the structural-effects tests.

#![allow(dead_code)]

use lppr_core::structural::{StructuralData, StructuralModel, StructuralParams};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Gamma};

/// A balanced design with `n` cells cycling through donors, perturbations and
/// cell types, one batch covariate centred at zero, and uniform placeholder
/// usage (replaced by [`simulate_y`]).
#[allow(clippy::too_many_arguments)]
pub fn design(
    n: usize,
    k: usize,
    n_donor: usize,
    n_pert: usize,
    n_ct: usize,
    marker_mask: Vec<bool>,
) -> StructuralData {
    let y = vec![1.0 / k as f64; n * k];
    let donor = (0..n).map(|i| i % n_donor).collect();
    let pert = (0..n).map(|i| (i / n_donor) % n_pert).collect();
    let cell_type = (0..n).map(|i| (i / (n_donor * n_pert)) % n_ct).collect();
    let covariates = (0..n).map(|i| (i % 5) as f64 / 2.0 - 1.0).collect();
    StructuralData::new(
        y,
        k,
        donor,
        n_donor,
        pert,
        n_pert,
        cell_type,
        n_ct,
        covariates,
        1,
        marker_mask,
    )
    .unwrap()
}

/// Draw usage compositions from the Dirichlet likelihood at `truth`.
pub fn simulate_y(model: &StructuralModel, truth: &StructuralParams, seed: u64) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let k = model.data().k;
    let alpha0 = truth.alpha0();
    let mut y = vec![0.0; model.data().n * k];
    for i in 0..model.data().n {
        let m = model.cell_composition(truth, i);
        let mut sum = 0.0;
        for j in 0..k {
            let draw: f64 = Gamma::new(alpha0 * m[j], 1.0).unwrap().sample(&mut rng);
            y[i * k + j] = draw;
            sum += draw;
        }
        for j in 0..k {
            y[i * k + j] /= sum;
        }
    }
    y
}

/// Replace the placeholder usage of `data` with simulated compositions.
pub fn with_y(data: &StructuralData, y: Vec<f64>) -> StructuralData {
    StructuralData::new(
        y,
        data.k,
        data.donor.clone(),
        data.n_donor,
        data.pert.clone(),
        data.n_pert,
        data.cell_type.clone(),
        data.n_cell_type,
        data.covariates.clone(),
        data.n_covariate,
        data.marker_mask.clone(),
    )
    .unwrap()
}

/// Pearson correlation of two equal-length slices.
pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (x, y) in a.iter().zip(b) {
        cov += (x - ma) * (y - mb);
        va += (x - ma) * (x - ma);
        vb += (y - mb) * (y - mb);
    }
    cov / (va.sqrt() * vb.sqrt())
}
