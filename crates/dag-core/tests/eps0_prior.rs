//! The `eps0` prior variants: selectable, finite, gauge-fixed and with
//! gradients that match finite differences.
//!
//! The spike-and-slab of the model of record is compared with the
//! regularised horseshoe and the marginalised indicator. Every variant lives
//! on the same zero-sum `eps0` columns and the same unconstrained layout, so
//! the finite-difference check runs over the *whole* vector, auxiliary
//! shrinkage coordinates included.

use dag_core::model::BaselineModel;
use dag_core::params::{BaselineOptions, BaselinePrior, Eps0Prior};
use dag_core::{BaselineData, NoAnnotation};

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

fn model_with(eps0_prior: Eps0Prior) -> BaselineModel<NoAnnotation> {
    let options = BaselineOptions {
        eps0_prior,
        ..BaselineOptions::default()
    };
    BaselineModel::new_with_options(data(), NoAnnotation, BaselinePrior::default(), options)
        .unwrap()
}

fn variants() -> [Eps0Prior; 3] {
    [
        Eps0Prior::SpikeSlab,
        Eps0Prior::RegularisedHorseshoe,
        Eps0Prior::MarginalisedIndicator,
    ]
}

fn theta(dim: usize) -> Vec<f64> {
    // Deterministic, non-degenerate values so every coordinate moves.
    (0..dim)
        .map(|i| 0.2 * ((i as f64 * 1.7).sin() + 0.3 * (i as f64 * 0.31).cos()))
        .collect()
}

#[test]
fn spike_slab_is_the_default_eps0_prior() {
    assert_eq!(BaselineOptions::default().eps0_prior, Eps0Prior::SpikeSlab);
}

#[test]
fn every_variant_has_a_finite_density() {
    for eps0_prior in variants() {
        let model = model_with(eps0_prior);
        let lp = model.logp(&theta(model.dim())).unwrap();
        assert!(lp.is_finite(), "{eps0_prior:?}: logp = {lp}");
    }
}

#[test]
fn variants_add_exactly_their_auxiliary_coordinates() {
    let base = model_with(Eps0Prior::SpikeSlab).dim();
    let k = data().n_programmes();
    let g = data().n_genes();
    // The horseshoe samples one local scale per free eps0 entry and one
    // global scale; the marginalised indicator samples the slab scale only.
    assert_eq!(
        model_with(Eps0Prior::RegularisedHorseshoe).dim(),
        base + (k - 1) * g + 1
    );
    assert_eq!(model_with(Eps0Prior::MarginalisedIndicator).dim(), base + 1);
}

#[test]
fn initialisation_is_valid_for_every_variant() {
    for eps0_prior in variants() {
        let model = model_with(eps0_prior);
        let theta = model.init();
        assert_eq!(theta.len(), model.dim(), "{eps0_prior:?}");
        let lp = model.logp(&theta).unwrap();
        assert!(lp.is_finite(), "{eps0_prior:?}: logp = {lp}");
    }
}

#[test]
fn gradient_matches_finite_differences_for_every_eps0_prior() {
    for eps0_prior in variants() {
        let model = model_with(eps0_prior);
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
                "{eps0_prior:?} coordinate {i}: fd={fd} analytic={}",
                grad[i]
            );
        }
    }
}

#[test]
fn prior_draws_keep_the_eps0_columns_zero_sum() {
    for eps0_prior in variants() {
        let model = model_with(eps0_prior);
        let params = model.sample_prior(7);
        let k = data().n_programmes();
        let g = data().n_genes();
        assert_eq!(params.eps0.len(), k * g);
        for gene in 0..g {
            let sum: f64 = (0..k).map(|prog| params.eps0[prog * g + gene]).sum();
            assert!(sum.abs() < 1e-12, "{eps0_prior:?} gene {gene}: sum = {sum}");
        }
        assert!(params.eps0.iter().all(|value| value.is_finite()));
        assert!(params.phi > 0.0);
    }
}
