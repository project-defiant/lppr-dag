//! Prior predictive and count simulation for the baseline model.

use dag_core::BaselineData;
use dag_core::annotation::DenseAnnotation;
use dag_core::model::BaselineModel;
use dag_core::params::BaselinePrior;

fn data() -> BaselineData {
    #[rustfmt::skip]
    let counts = vec![
        3.0, 0.0, 1.0, 4.0,
        0.0, 2.0, 1.0, 0.0,
        2.0, 2.0, 0.0, 1.0,
    ];
    BaselineData::new(
        counts,
        vec![1.0, 1.5, 0.7],
        vec![0, 1, 0],
        2,
        vec![0, 0, 1],
        2,
        vec![0.5, -0.5, 0.5],
        1,
        3,
        4,
        2,
    )
    .unwrap()
}

fn model() -> BaselineModel<DenseAnnotation> {
    let annotation =
        DenseAnnotation::new(vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 0.0], 4, 2, 1.0).unwrap();
    BaselineModel::new(data(), annotation, BaselinePrior::default()).unwrap()
}

#[test]
fn prior_draws_are_valid_parameters() {
    let model = model();
    let params = model.sample_prior(7);
    let k = model.data().n_programmes();
    let g = model.data().n_genes();
    let n = model.data().n_cells();
    for gene in 0..g {
        let sum: f64 = (0..k).map(|prog| params.h0[prog * g + gene]).sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
    for cell in 0..n {
        let sum: f64 = (0..k).map(|prog| params.u[cell * k + prog]).sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
    assert!(params.phi > 0.0);
    assert_eq!(params.psi0.len(), k * 2);
}

#[test]
fn predictive_mean_is_size_factor_times_u_h0() {
    let model = model();
    let params = model.constrain(&model.init()).unwrap();
    let mean = model.predictive_mean(&params);
    let (n, g, k) = (
        model.data().n_cells(),
        model.data().n_genes(),
        model.data().n_programmes(),
    );
    for cell in 0..n {
        for gene in 0..g {
            let mu: f64 = (0..k)
                .map(|prog| params.u[cell * k + prog] * params.h0[prog * g + gene])
                .sum();
            let want = model.data().size_factor(cell) * mu;
            assert!((mean[cell * g + gene] - want).abs() < 1e-12);
        }
    }
}

#[test]
fn simulated_counts_are_reproducible_and_non_negative() {
    let model = model();
    let params = model.constrain(&model.init()).unwrap();
    let a = model.simulate_counts(&params, 11);
    let b = model.simulate_counts(&params, 11);
    let c = model.simulate_counts(&params, 12);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert!(a.iter().all(|&y| y >= 0.0 && y.fract() == 0.0));
}

#[test]
fn simulated_counts_are_finite_under_the_model() {
    let model = model();
    let params = model.constrain(&model.init()).unwrap();
    let counts = model.simulate_counts(&params, 3);
    let data = BaselineData::new(
        counts,
        (0..model.data().n_cells())
            .map(|c| model.data().size_factor(c))
            .collect(),
        model.data().donor_labels().to_vec(),
        model.data().n_donor(),
        model.data().cell_type_labels().to_vec(),
        model.data().n_cell_type(),
        model.data().batch_design().to_vec(),
        model.data().n_batch(),
        model.data().n_cells(),
        model.data().n_genes(),
        model.data().n_programmes(),
    )
    .unwrap();
    let annotation =
        DenseAnnotation::new(vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 0.0], 4, 2, 1.0).unwrap();
    let fit = BaselineModel::new(data, annotation, BaselinePrior::default()).unwrap();
    let lp = fit.logp(&fit.init()).unwrap();
    assert!(lp.is_finite(), "logp = {lp}");
}
