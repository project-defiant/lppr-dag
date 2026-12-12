//! Density and gradient of the structural-effects model.

use lppr_core::error::LpprError;
use lppr_core::structural::{StructuralData, StructuralModel, StructuralParams};
use statrs::function::gamma::ln_gamma;

/// Four cells, two programmes, two donors, two perturbations, two cell types.
///
/// Programme 0 is a marker of cell type 0 and programme 1 of cell type 1.
fn tiny_data() -> StructuralData {
    StructuralData::new(
        vec![0.6, 0.4, 0.3, 0.7, 0.5, 0.5, 0.2, 0.8],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![0, 1, 0, 1],
        2,
        vec![0, 1, 0, 1],
        2,
        vec![],
        0,
        vec![true, false, false, true],
    )
    .unwrap()
}

#[test]
fn data_rejects_rows_that_do_not_sum_to_one() {
    let err = StructuralData::new(
        vec![0.6, 0.5],
        2,
        vec![0],
        1,
        vec![0],
        1,
        vec![0],
        1,
        vec![],
        0,
        vec![true, true],
    )
    .unwrap_err();
    assert!(matches!(err, LpprError::Value(_)), "got {err:?}");
}

#[test]
fn data_rejects_out_of_range_donor() {
    let err = StructuralData::new(
        vec![0.6, 0.4],
        2,
        vec![1],
        1,
        vec![0],
        1,
        vec![0],
        1,
        vec![],
        0,
        vec![true, true],
    )
    .unwrap_err();
    assert!(matches!(err, LpprError::Value(_)), "got {err:?}");
}

#[test]
fn data_rejects_a_marker_mask_of_the_wrong_length() {
    let err = StructuralData::new(
        vec![0.6, 0.4],
        2,
        vec![0],
        1,
        vec![0],
        1,
        vec![0],
        1,
        vec![],
        0,
        vec![true],
    )
    .unwrap_err();
    assert!(matches!(err, LpprError::Shape(_)), "got {err:?}");
}

#[test]
fn dirichlet_likelihood_matches_the_closed_form() {
    // One cell, one cell type, one donor and one perturbation: eta = 0, so
    // m = (1/2, 1/2) and alpha_j = alpha0 / 2.
    let data = StructuralData::new(
        vec![0.6, 0.4],
        2,
        vec![0],
        1,
        vec![0],
        1,
        vec![0],
        1,
        vec![],
        0,
        vec![true, true],
    )
    .unwrap();
    let model = StructuralModel::new(data);
    let mut params = StructuralParams::zeros(model.data());
    let alpha0: f64 = 20.0;
    params.log_alpha0 = alpha0.ln();
    let got = model.log_likelihood(&params);
    let a = alpha0 / 2.0;
    let want = ln_gamma(alpha0) - 2.0 * ln_gamma(a) + (a - 1.0) * (0.6f64.ln() + 0.4f64.ln());
    assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
}

#[test]
fn softmax_shifts_the_mean_composition() {
    // A positive mu0 on programme 0 must raise its expected usage above 1/2.
    let data = tiny_data();
    let model = StructuralModel::new(data);
    let mut params = StructuralParams::zeros(model.data());
    params.mu0 = vec![1.0, -1.0];
    let m = model.mean_composition(&params);
    assert!(m[0] > 0.5 && m[1] < 0.5, "m = {m:?}");
    assert!((m.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}
