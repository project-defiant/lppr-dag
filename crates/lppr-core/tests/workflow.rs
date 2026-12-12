//! Bayesian-workflow checks: prior predictive implications and prior
//! sensitivity of the recovered marker effects.

mod common;

use lppr_core::structural::{MapSettings, StructuralModel, StructuralParams, StructuralPrior};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

fn softmax(eta: &[f64]) -> Vec<f64> {
    let max = eta.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = eta.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

#[test]
fn prior_predictive_max_share_is_plausible() {
    // Draw the effects from the model's own prior scales and look at the
    // implied programme share of a cell. The softmax keeps every draw on the
    // simplex; the check is that the prior does not force degenerate usage.
    let prior = StructuralPrior::default();
    let mut rng = StdRng::seed_from_u64(4);
    let k = 5;
    let n_cov = 2;
    let normal = |scale: f64, rng: &mut StdRng| Normal::new(0.0, scale).unwrap().sample(rng);
    let mut shares = Vec::new();
    for _ in 0..2000 {
        let mu0: Vec<f64> = (0..k).map(|_| normal(prior.tau_mu0, &mut rng)).collect();
        let gamma: Vec<f64> = (0..k).map(|_| normal(prior.tau_gamma, &mut rng)).collect();
        let tau_d = normal(prior.tau_d_scale, &mut rng).abs();
        let delta: Vec<f64> = (0..k).map(|_| normal(tau_d, &mut rng)).collect();
        let cov: Vec<f64> = (0..n_cov).map(|_| rng.random_range(-1.0..1.0)).collect();
        let zeta: Vec<f64> = (0..k * n_cov)
            .map(|_| normal(prior.tau_zeta, &mut rng))
            .collect();
        let eta: Vec<f64> = (0..k)
            .map(|j| {
                mu0[j]
                    + gamma[j]
                    + delta[j]
                    + (0..n_cov).map(|q| cov[q] * zeta[q * k + j]).sum::<f64>()
            })
            .collect();
        shares.push(softmax(&eta).into_iter().fold(0.0, f64::max));
    }
    shares.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q975 = shares[(0.975 * shares.len() as f64) as usize];
    assert!(q975 < 0.95, "prior predictive max share 97.5% = {q975}");
}

fn marker_truth() -> StructuralParams {
    let data = common::design(
        60,
        3,
        2,
        2,
        3,
        vec![true, true, false, false, true, false, false, false, true],
    );
    let mut p = StructuralParams::zeros(&data);
    p.mu0 = vec![0.3, -0.2, 0.1];
    p.gamma[0] = 0.5;
    p.gamma[1] = -0.3;
    p.gamma[4] = 0.4;
    p.gamma[8] = -0.5;
    p.delta = vec![
        0.5, -0.3, 0.2, -0.4, 0.1, 0.3, 0.2, 0.4, -0.2, -0.1, -0.2, 0.5,
    ];
    p.log_tau_d = 0.35f64.ln();
    p.zeta = vec![0.3, -0.2, 0.1];
    p.log_alpha0 = 25.0f64.ln();
    p
}

#[test]
fn marker_effect_signs_survive_a_prior_scale_grid() {
    let base = common::design(
        60,
        3,
        2,
        2,
        3,
        vec![true, true, false, false, true, false, false, false, true],
    );
    let truth = marker_truth();
    let model0 = StructuralModel::new(base.clone());
    let y = common::simulate_y(&model0, &truth, 13);
    let data = common::with_y(&base, y);
    let fit = |tau_gamma: f64| {
        let prior = StructuralPrior {
            tau_gamma,
            ..StructuralPrior::default()
        };
        let model = StructuralModel::new(data.clone()).with_prior(prior);
        let init = StructuralParams::zeros(model.data());
        model
            .map_fit(
                &init,
                &MapSettings {
                    steps: 3000,
                    learning_rate: 0.05,
                    ..MapSettings::default()
                },
            )
            .unwrap()
            .params
            .gamma
    };
    let tight = fit(0.25);
    let loose = fit(1.0);
    let mask = &data.marker_mask;
    let mut agree = 0;
    let mut total = 0;
    for idx in 0..mask.len() {
        if mask[idx] && truth.gamma[idx] != 0.0 {
            total += 1;
            if tight[idx].signum() == loose[idx].signum()
                && tight[idx].signum() == truth.gamma[idx].signum()
            {
                agree += 1;
            }
        }
    }
    assert!(
        agree * 4 >= total * 3,
        "only {agree} of {total} marker effect signs agree across the prior grid"
    );
}
