//! Finite-difference validation of the baseline model gradient and the
//! structural constraints of the constrained parameter space.

use dag_core::BaselineData;
use dag_core::annotation::DenseAnnotation;
use dag_core::model::BaselineModel;
use dag_core::params::BaselinePrior;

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

fn model() -> BaselineModel<DenseAnnotation> {
    BaselineModel::new(data(), annotation(), BaselinePrior::default()).unwrap()
}

fn theta(dim: usize) -> Vec<f64> {
    // Deterministic, non-degenerate values so every coordinate moves.
    (0..dim)
        .map(|i| 0.2 * ((i as f64 * 1.7).sin() + 0.3 * (i as f64 * 0.31).cos()))
        .collect()
}

#[test]
fn logp_is_finite_at_a_generic_point() {
    let model = model();
    let lp = model.logp(&theta(model.dim())).unwrap();
    assert!(lp.is_finite(), "logp = {lp}");
}

#[test]
fn gradient_matches_finite_differences() {
    let model = model();
    let theta = theta(model.dim());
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
fn constrained_parameters_lie_on_their_simplices() {
    let model = model();
    let params = model.constrain(&theta(model.dim())).unwrap();
    let k = model.data().n_programmes();
    let g = model.data().n_genes();
    let n = model.data().n_cells();
    for gene in 0..g {
        let sum: f64 = (0..k).map(|prog| params.h0[prog * g + gene]).sum();
        assert!((sum - 1.0).abs() < 1e-12, "H0 column {gene} sums to {sum}");
    }
    for cell in 0..n {
        let sum: f64 = (0..k).map(|prog| params.u[cell * k + prog]).sum();
        assert!((sum - 1.0).abs() < 1e-12, "U row {cell} sums to {sum}");
    }
    assert!(params.phi > 0.0);
}

#[test]
fn loading_residual_columns_sum_to_zero() {
    // The per-gene shift of the H0 logits leaves H0 unchanged; it is a pure
    // gauge direction of the likelihood, so eps0 columns are constrained to
    // sum to zero and the level is carried by the prior on phi0.
    let model = model();
    let params = model.constrain(&theta(model.dim())).unwrap();
    let k = model.data().n_programmes();
    let g = model.data().n_genes();
    for gene in 0..g {
        let sum: f64 = (0..k).map(|prog| params.eps0[prog * g + gene]).sum();
        assert!(sum.abs() < 1e-12, "eps0 column {gene} sums to {sum}");
    }
}

#[test]
fn structured_effects_are_gauge_fixed() {
    // gamma has zero row and column sums, mu0 and phi0 sum to zero: the
    // additive shifts of the softmax arguments are removed by construction.
    let model = model();
    let params = model.constrain(&theta(model.dim())).unwrap();
    let k = model.data().n_programmes();
    let t = model.data().n_cell_type();
    let gamma = &params.gamma;
    for prog in 0..k {
        let row: f64 = (0..t).map(|ct| gamma[prog * t + ct]).sum();
        assert!(row.abs() < 1e-12, "gamma row {prog} sums to {row}");
    }
    for ct in 0..t {
        let col: f64 = (0..k).map(|prog| gamma[prog * t + ct]).sum();
        assert!(col.abs() < 1e-12, "gamma column {ct} sums to {col}");
    }
    assert!(params.mu0.iter().sum::<f64>().abs() < 1e-12);
    assert!(params.phi0.iter().sum::<f64>().abs() < 1e-12);
}
