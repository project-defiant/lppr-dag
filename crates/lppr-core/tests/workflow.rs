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

fn marker_mask() -> Vec<bool> {
    vec![true, true, false, false, true, false, false, false, true]
}

#[test]
fn structural_prior_draws_respect_the_model_and_its_scales() {
    let data = common::design(30, 3, 2, 2, 3, marker_mask());
    let model = StructuralModel::new(data.clone());
    let draw = model.sample_prior(1);
    for j in 0..data.k {
        for t in 0..data.n_cell_type {
            if !data.marker_mask[j * data.n_cell_type + t] {
                assert_eq!(draw.gamma[j * data.n_cell_type + t], 0.0);
            }
        }
    }
    assert_eq!(draw.mu0.len(), data.k);
    assert_eq!(draw.delta.len(), data.n_group() * data.k);
    assert_eq!(draw.zeta.len(), data.n_covariate * data.k);
    assert!(draw.tau_d() > 0.0 && draw.tau_d().is_finite());
    assert!(draw.alpha0() > 0.0 && draw.alpha0().is_finite());
}

#[test]
fn structural_prior_scales_are_runtime() {
    let data = common::design(30, 3, 2, 2, 3, marker_mask());
    let median_tau = |scale: f64| {
        let model = StructuralModel::new(data.clone()).with_prior(StructuralPrior {
            tau_d_scale: scale,
            ..StructuralPrior::default()
        });
        let mut values: Vec<f64> = (0..400)
            .map(|seed| model.sample_prior(seed).tau_d())
            .collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        values[values.len() / 2]
    };
    let tight = median_tau(0.1);
    let wide = median_tau(1.0);
    assert!(
        wide > 3.0 * tight,
        "tau_d median should follow tau_d_scale: {wide} vs {tight}"
    );
}

#[test]
fn structural_prior_validation_rejects_out_of_domain_values() {
    assert!(StructuralPrior::default().validate().is_ok());
    for bad in [
        StructuralPrior {
            tau_mu0: 0.0,
            ..StructuralPrior::default()
        },
        StructuralPrior {
            tau_d_scale: -1.0,
            ..StructuralPrior::default()
        },
        StructuralPrior {
            log_alpha0_sd: f64::INFINITY,
            ..StructuralPrior::default()
        },
        StructuralPrior {
            log_alpha0_mean: f64::NAN,
            ..StructuralPrior::default()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

#[test]
fn simulated_usage_is_a_reproducible_composition() {
    let data = common::design(30, 3, 2, 2, 3, marker_mask());
    let model = StructuralModel::new(data.clone());
    let truth = model.sample_prior(3);
    let a = model.simulate_usage(&truth, 11);
    let b = model.simulate_usage(&truth, 11);
    let c = model.simulate_usage(&truth, 12);
    assert_eq!(a, b);
    assert_ne!(a, c);
    for row in a.chunks(data.k) {
        assert!(row.iter().all(|value| *value > 0.0));
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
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
