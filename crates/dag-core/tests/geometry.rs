//! Finite-difference validation of the geometry variants: the softplus mean
//! link, per-programme dispersion and a fixed usage matrix.
//!
//! Each test checks the analytic gradient of `logp_and_grad` against central
//! differences in the unconstrained coordinates, exactly like the baseline
//! gradient test, so a variant that forgets a chain-rule term fails here.

use dag_core::BaselineData;
use dag_core::annotation::DenseAnnotation;
use dag_core::model::BaselineModel;
use dag_core::params::{BaselineOptions, BaselinePrior, Dispersion, MeanLink};

fn data() -> BaselineData {
    // 4 cells, 5 genes, 3 programmes, 2 donors, 2 cell types, 1 batch.
    #[rustfmt::skip]
    let counts = vec![
        3.0, 0.0, 1.0, 4.0, 0.0,
        0.0, 2.0, 1.0, 0.0, 5.0,
        2.0, 2.0, 0.0, 1.0, 1.0,
        1.0, 0.0, 3.0, 0.0, 2.0,
    ];
    BaselineData::new(
        counts,
        vec![1.0, 1.5, 0.7, 2.0],
        vec![0, 1, 0, 1],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![0.5, -0.5, 0.5, -0.5],
        1,
        4,
        5,
        3,
    )
    .unwrap()
}

fn annotation() -> DenseAnnotation {
    // 5 genes x 2 terms.
    #[rustfmt::skip]
    let a = vec![
        1.0, 0.0,
        0.0, 1.0,
        0.5, 0.5,
        1.0, 1.0,
        0.0, 0.0,
    ];
    DenseAnnotation::new(a, 5, 2, 1.0).unwrap()
}

fn theta(dim: usize) -> Vec<f64> {
    (0..dim)
        .map(|i| 0.2 * ((i as f64 * 1.7).sin() + 0.3 * (i as f64 * 0.31).cos()))
        .collect()
}

fn check_gradient(model: &BaselineModel<DenseAnnotation>) {
    let theta = theta(model.dim());
    let lp = model.logp(&theta).unwrap();
    assert!(lp.is_finite(), "logp = {lp}");
    let grad = model.grad(&theta).unwrap();
    let h = 1e-6;
    for i in 0..theta.len() {
        let mut plus = theta.clone();
        let mut minus = theta.clone();
        plus[i] += h;
        minus[i] -= h;
        let fd = (model.logp(&plus).unwrap() - model.logp(&minus).unwrap()) / (2.0 * h);
        assert!(
            (fd - grad[i]).abs() < 1e-5 * (1.0 + fd.abs()),
            "coordinate {i}: fd={fd} analytic={}",
            grad[i]
        );
    }
}

#[test]
fn default_options_reproduce_the_baseline() {
    let baseline = BaselineModel::new(data(), annotation(), BaselinePrior::default()).unwrap();
    let explicit = BaselineModel::new_with_options(
        data(),
        annotation(),
        BaselinePrior::default(),
        BaselineOptions::default(),
    )
    .unwrap();
    assert_eq!(baseline.dim(), explicit.dim());
    let theta = theta(baseline.dim());
    assert_eq!(
        baseline.logp(&theta).unwrap(),
        explicit.logp(&theta).unwrap()
    );
}

#[test]
fn softplus_link_gradient_matches_finite_differences() {
    let options = BaselineOptions {
        link: MeanLink::Softplus,
        ..BaselineOptions::default()
    };
    let model =
        BaselineModel::new_with_options(data(), annotation(), BaselinePrior::default(), options)
            .unwrap();
    check_gradient(&model);
}

#[test]
fn per_programme_dispersion_gradient_matches_finite_differences() {
    let options = BaselineOptions {
        dispersion: Dispersion::PerProgramme,
        ..BaselineOptions::default()
    };
    let model =
        BaselineModel::new_with_options(data(), annotation(), BaselinePrior::default(), options)
            .unwrap();
    // k - 1 = 2 extra coordinates on top of the baseline dimension.
    let baseline = BaselineModel::new(data(), annotation(), BaselinePrior::default()).unwrap();
    assert_eq!(model.dim(), baseline.dim() + 2);
    check_gradient(&model);
}

#[test]
fn fixed_u_gradient_matches_finite_differences_and_removes_the_block() {
    let n = 4;
    let k = 3;
    let fixed: Vec<f64> = (0..n).flat_map(|_| vec![0.5, 0.3, 0.2]).collect();
    let options = BaselineOptions {
        fixed_u: Some(fixed.clone()),
        ..BaselineOptions::default()
    };
    let model =
        BaselineModel::new_with_options(data(), annotation(), BaselinePrior::default(), options)
            .unwrap();
    let baseline = BaselineModel::new(data(), annotation(), BaselinePrior::default()).unwrap();
    assert_eq!(model.dim(), baseline.dim() - n * (k - 1));
    let params = model.constrain(&theta(model.dim())).unwrap();
    assert_eq!(params.u, fixed);
    check_gradient(&model);
}

#[test]
fn fixed_u_with_the_wrong_shape_is_rejected() {
    let options = BaselineOptions {
        fixed_u: Some(vec![0.5, 0.5]),
        ..BaselineOptions::default()
    };
    assert!(
        BaselineModel::new_with_options(data(), annotation(), BaselinePrior::default(), options)
            .is_err()
    );
}
