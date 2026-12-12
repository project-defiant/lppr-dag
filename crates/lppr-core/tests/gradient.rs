//! Finite-difference checks of the structural-effects gradient.

use lppr_core::structural::{StructuralData, StructuralModel, StructuralParams};

/// A design exercising every block: markers, covariates, several donors and
/// perturbations, and both cell types.
fn design() -> StructuralData {
    let y = vec![
        0.5, 0.3, 0.2, 0.2, 0.5, 0.3, 0.3, 0.2, 0.5, 0.6, 0.2, 0.2, 0.1, 0.6, 0.3, 0.3, 0.3, 0.4,
        0.4, 0.4, 0.2, 0.2, 0.3, 0.5, 0.5, 0.25, 0.25, 0.25, 0.5, 0.25, 0.2, 0.2, 0.6, 0.3, 0.4,
        0.3,
    ];
    StructuralData::new(
        y,
        3,
        vec![0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1],
        2,
        vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        2,
        vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
        3,
        vec![
            0.1, -0.2, 0.3, 0.0, -0.1, 0.2, -0.3, 0.2, 0.1, 0.2, 0.0, -0.2, 0.1, 0.3, -0.1, -0.2,
            0.2, 0.0, 0.0, 0.1, -0.3, 0.2, -0.1, 0.1,
        ],
        2,
        // programme 0 -> type 0, programme 1 -> types 1 and 2, programme 2 -> type 2
        vec![true, false, false, false, true, true, false, false, true],
    )
    .unwrap()
}

fn params(model: &StructuralModel) -> StructuralParams {
    let data = model.data();
    let mut p = StructuralParams::zeros(data);
    p.mu0 = vec![0.3, -0.2, 0.1];
    for (j, t, v) in [
        (0usize, 0usize, 0.4f64),
        (1, 1, -0.3),
        (1, 2, 0.2),
        (2, 2, 0.1),
    ] {
        p.gamma[j * data.n_cell_type + t] = v;
    }
    p.delta = (0..data.n_group() * data.k)
        .map(|i| 0.1 * ((i % 5) as f64 - 2.0))
        .collect();
    p.log_tau_d = 0.4f64.ln();
    p.zeta = vec![0.2, -0.1, 0.3, 0.05, -0.2, 0.15];
    p.log_alpha0 = 15.0f64.ln();
    p
}

#[test]
fn analytic_gradient_matches_finite_differences() {
    let model = StructuralModel::new(design());
    let p = params(&model);
    let u = model.unconstrain(&p).unwrap();
    let (_, grad) = model.logp_grad(&p);
    assert_eq!(grad.len(), u.len());
    let h = 1e-6;
    for i in 0..u.len() {
        let mut plus = u.clone();
        let mut minus = u.clone();
        plus[i] += h;
        minus[i] -= h;
        let lp_plus = model.logp(&model.constrain(&plus).unwrap());
        let lp_minus = model.logp(&model.constrain(&minus).unwrap());
        assert!(lp_plus.is_finite() && lp_minus.is_finite(), "coord {i}");
        let numeric = (lp_plus - lp_minus) / (2.0 * h);
        let analytic = grad[i];
        let scale = analytic.abs().max(numeric.abs()).max(1.0);
        assert!(
            (analytic - numeric).abs() < 1e-5 * scale,
            "coord {i}: analytic {analytic}, numeric {numeric}"
        );
    }
}

#[test]
fn unconstrained_roundtrip_is_the_identity_on_valid_parameters() {
    let model = StructuralModel::new(design());
    let p = params(&model);
    let u = model.unconstrain(&p).unwrap();
    let back = model.constrain(&u).unwrap();
    assert_eq!(back, p);
}

#[test]
fn constrain_fills_structural_zeros_for_non_markers() {
    let model = StructuralModel::new(design());
    let u: Vec<f64> = (0..model.param_dim()).map(|i| 0.01 * i as f64).collect();
    let p = model.constrain(&u).unwrap();
    let data = model.data();
    for j in 0..data.k {
        for t in 0..data.n_cell_type {
            if !data.is_marker(j, t) {
                assert_eq!(p.gamma[j * data.n_cell_type + t], 0.0, "gamma[{j},{t}]");
            }
        }
    }
}

#[test]
fn unconstrain_rejects_a_nonzero_non_marker_effect() {
    let model = StructuralModel::new(design());
    let mut p = params(&model);
    p.gamma[0 * model.data().n_cell_type + 1] = 0.5;
    assert!(model.unconstrain(&p).is_err());
}

#[test]
fn logp_is_neg_infinite_outside_the_domain() {
    let model = StructuralModel::new(design());
    let mut p = params(&model);
    p.log_alpha0 = f64::NAN;
    assert_eq!(model.logp(&p), f64::NEG_INFINITY);
}

#[test]
fn logp_gradient_agrees_with_logp_and_grad() {
    let model = StructuralModel::new(design());
    let p = params(&model);
    let (lp, g) = model.logp_grad(&p);
    assert_eq!(lp, model.logp(&p));
    assert_eq!(g, model.grad(&p));
}
