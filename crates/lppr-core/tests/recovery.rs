//! Recovery of planted effects and partial pooling of the donor scale.

mod common;

use lppr_core::structural::{
    MapSettings, StructuralModel, StructuralParams,
};

const K: usize = 3;
const N_CT: usize = 3;
const N_DONOR: usize = 2;
const N_PERT: usize = 2;

/// Programme 0 -> cell types 0 and 1, programme 1 -> type 1, programme 2 ->
/// type 2.
fn marker_mask() -> Vec<bool> {
    vec![true, true, false, false, true, false, false, false, true]
}

fn truth() -> StructuralParams {
    let data = common::design(60, K, N_DONOR, N_PERT, N_CT, marker_mask());
    let mut p = StructuralParams::zeros(&data);
    p.mu0 = vec![0.3, -0.2, 0.1];
    for (j, t, v) in [
        (0usize, 0usize, 0.5f64),
        (0, 1, -0.3),
        (1, 1, 0.4),
        (2, 2, -0.5),
    ] {
        p.gamma[j * N_CT + t] = v;
    }
    p.delta = vec![
        0.5, -0.3, 0.2, -0.4, 0.1, 0.3, 0.2, 0.4, -0.2, -0.1, -0.2, 0.5,
    ];
    p.log_tau_d = 0.35f64.ln();
    p.zeta = vec![0.3, -0.2, 0.1];
    p.log_alpha0 = 25.0f64.ln();
    p
}

fn fit(model: &StructuralModel) -> StructuralParams {
    let init = StructuralParams::zeros(model.data());
    let settings = MapSettings {
        steps: 3000,
        learning_rate: 0.05,
        ..MapSettings::default()
    };
    model.map_fit(&init, &settings).unwrap().params
}

#[test]
fn planted_effects_are_recovered_from_simulated_usage() {
    let base = common::design(60, K, N_DONOR, N_PERT, N_CT, marker_mask());
    let truth = truth();
    let model0 = StructuralModel::new(base.clone());
    let y = common::simulate_y(&model0, &truth, 11);
    let model = StructuralModel::new(common::with_y(&base, y));
    let est = fit(&model);
    let delta_corr = common::correlation(&est.delta, &truth.delta);
    assert!(delta_corr > 0.5, "delta correlation {delta_corr}");
    let marker_truth: Vec<f64> = truth
        .gamma
        .iter()
        .zip(&base.marker_mask)
        .filter(|(_, m)| **m)
        .map(|(v, _)| *v)
        .collect();
    let marker_est: Vec<f64> = est
        .gamma
        .iter()
        .zip(&base.marker_mask)
        .filter(|(_, m)| **m)
        .map(|(v, _)| *v)
        .collect();
    let gamma_corr = common::correlation(&marker_est, &marker_truth);
    assert!(gamma_corr > 0.5, "gamma correlation {gamma_corr}");
    let alpha0 = est.alpha0();
    assert!(
        (alpha0 - 25.0).abs() < 12.5,
        "alpha0 {alpha0} not within a factor two of 25"
    );
    assert!(est.tau_d() > 0.0 && est.tau_d().is_finite());
}

#[test]
fn the_donor_scale_is_estimated_and_pools_towards_zero() {
    let base = common::design(60, K, N_DONOR, N_PERT, N_CT, marker_mask());
    let zero = {
        let mut p = truth();
        p.delta = vec![0.0; N_DONOR * N_PERT * K];
        p.log_tau_d = 0.02f64.ln();
        p
    };
    let large = truth();
    let fit_tau = |truth: &StructuralParams, seed: u64| {
        let model0 = StructuralModel::new(base.clone());
        let y = common::simulate_y(&model0, truth, seed);
        let model = StructuralModel::new(common::with_y(&base, y));
        fit(&model).tau_d()
    };
    let tau_zero = fit_tau(&zero, 5);
    let tau_large = fit_tau(&large, 5);
    assert!(
        tau_zero < tau_large,
        "tau_d should shrink when the donor effects are zero: {tau_zero} vs {tau_large}"
    );
}
