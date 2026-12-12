//! Hard spike-and-slab mask directly on the loading matrix `H0`.
//!
//! The mask is a binary inclusion indicator per `H0` entry: an excluded
//! entry is a structural zero, not a shrunken value. The tests pin the three
//! properties the experiment relies on: the constrained matrix stays a
//! column composition, the gradient is still the exact gradient of the
//! masked log density, and the hard-EM update never empties a programme or a
//! gene.

use dag_core::BaselineData;
use dag_core::annotation::NoAnnotation;
use dag_core::model::BaselineModel;
use dag_core::params::{BaselineParams, BaselinePrior};

fn data() -> BaselineData {
    // 6 cells, 6 genes, 3 programmes, 2 donors, 3 cell types, no batch.
    #[rustfmt::skip]
    let counts = vec![
        3.0, 0.0, 1.0, 4.0, 0.0, 2.0,
        0.0, 2.0, 1.0, 0.0, 5.0, 1.0,
        2.0, 2.0, 0.0, 1.0, 1.0, 0.0,
        1.0, 0.0, 3.0, 0.0, 2.0, 2.0,
        0.0, 1.0, 0.0, 2.0, 0.0, 4.0,
        4.0, 0.0, 2.0, 1.0, 1.0, 0.0,
    ];
    BaselineData::new(
        counts,
        vec![1.0, 1.5, 0.7, 2.0, 1.1, 0.9],
        vec![0, 1, 0, 1, 0, 1],
        2,
        vec![0, 0, 1, 1, 2, 2],
        3,
        vec![],
        0,
        6,
        6,
        3,
    )
    .unwrap()
}

fn model(mask: Option<Vec<bool>>) -> BaselineModel<NoAnnotation> {
    let model = BaselineModel::new(data(), NoAnnotation, BaselinePrior::default()).unwrap();
    match mask {
        Some(mask) => model.with_h0_mask(mask).unwrap(),
        None => model,
    }
}

fn theta(dim: usize) -> Vec<f64> {
    (0..dim)
        .map(|i| 0.2 * ((i as f64 * 1.7).sin() + 0.3 * (i as f64 * 0.31).cos()))
        .collect()
}

// Programme 0 owns genes 0-1, programme 1 genes 2-3, programme 2 genes 4-5.
fn block_mask() -> Vec<bool> {
    let mut mask = vec![false; 3 * 6];
    for gene in 0..6 {
        mask[(gene / 2) * 6 + gene] = true;
    }
    mask
}

#[test]
fn masked_entries_are_exact_zeros_and_columns_stay_compositions() {
    let model = model(Some(block_mask()));
    let params = model.constrain(&theta(model.dim())).unwrap();
    let k = model.data().n_programmes();
    let g = model.data().n_genes();
    let mask = block_mask();
    for prog in 0..k {
        for gene in 0..g {
            let value = params.h0[prog * g + gene];
            if mask[prog * g + gene] {
                assert!(value > 0.0, "included entry ({prog}, {gene}) is zero");
            } else {
                assert_eq!(value, 0.0, "excluded entry ({prog}, {gene}) is not zero");
            }
        }
    }
    for gene in 0..g {
        let sum: f64 = (0..k).map(|prog| params.h0[prog * g + gene]).sum();
        assert!((sum - 1.0).abs() < 1e-12, "column {gene} sums to {sum}");
    }
}

#[test]
fn gradient_matches_finite_differences_with_a_mask() {
    let model = model(Some(block_mask()));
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
fn all_included_mask_only_adds_the_bernoulli_prior() {
    let dense = model(None);
    let masked = model(Some(vec![true; 3 * 6]));
    let theta = theta(dense.dim());
    let difference = masked.logp(&theta).unwrap() - dense.logp(&theta).unwrap();
    let expected = (3 * 6) as f64 * 0.5f64.ln();
    assert!(
        (difference - expected).abs() < 1e-10,
        "difference {difference}, expected {expected}"
    );
}

#[test]
fn mask_rejects_an_empty_programme_or_gene() {
    let model = BaselineModel::new(data(), NoAnnotation, BaselinePrior::default()).unwrap();
    let mut empty_programme = vec![true; 3 * 6];
    for gene in 0..6 {
        empty_programme[6 + gene] = false;
    }
    assert!(model.clone().with_h0_mask(empty_programme).is_err());

    let mut empty_gene = vec![true; 3 * 6];
    for prog in 0..3 {
        empty_gene[prog * 6 + 2] = false;
    }
    assert!(model.clone().with_h0_mask(empty_gene).is_err());
    assert!(model.clone().with_h0_mask(vec![true; 5]).is_err());
    assert!(model.with_h0_mask(vec![true; 3 * 6]).is_ok());
}

#[test]
fn hard_em_update_keeps_every_row_and_column_non_empty() {
    let mut model = model(Some(vec![true; 3 * 6]));
    // A parameter set with all mass on one programme of every gene would
    // make the update want to empty the other programmes.
    let params = BaselineParams {
        h0: vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
        u: vec![1.0 / 3.0; 6 * 3],
        gamma: vec![0.0; 3 * 3],
        zeta: vec![],
        mu0: vec![0.0; 3],
        phi0: vec![0.0; 3],
        psi0: vec![],
        eps0: vec![0.0; 3 * 6],
        phi: 2.0,
    };
    let changed = model.update_h0_mask(&params.h0);
    assert!(changed > 0, "the update should have excluded entries");
    let mask = model.h0_mask().unwrap();
    for prog in 0..3 {
        assert!(
            mask[prog * 6..(prog + 1) * 6].iter().any(|z| *z),
            "programme {prog} was emptied"
        );
    }
    for gene in 0..6 {
        assert!(
            (0..3).any(|prog| mask[prog * 6 + gene]),
            "gene {gene} lost every programme"
        );
    }
}

#[test]
fn dense_entries_are_included_and_tiny_entries_excluded() {
    let model = model(Some(vec![true; 3 * 6]));
    let mut params = model.constrain(&theta(model.dim())).unwrap();
    // One large and one tiny loading; the odds must separate them.
    params.h0[0] = 0.8;
    params.h0[6] = 1e-4;
    let odds = model.h0_inclusion_probabilities(&params.h0);
    assert!(odds[0] > 0.5, "large entry odds = {}", odds[0]);
    assert!(odds[6] < 0.5, "tiny entry odds = {}", odds[6]);
}

#[test]
fn nuts_runs_with_a_mask_and_keeps_excluded_entries_zero() {
    // The excluded coordinates still carry their eps0 prior, so NUTS has a
    // non-zero gradient at initialisation; the constrained draws must keep
    // the structural zeros exact.
    let model = model(Some(block_mask()));
    let out = model
        .sample(&dag_core::SampleSettings {
            draws: 20,
            warmup: 20,
            seed: 0,
            maxdepth: 4,
            target_accept: 0.8,
        })
        .unwrap();
    assert_eq!(out.draws.len(), 20);
    let mask = block_mask();
    for draw in &out.draws {
        for (i, &included) in mask.iter().enumerate() {
            if !included {
                assert_eq!(draw.h0[i], 0.0, "excluded entry {i} is not zero");
            }
        }
    }
}
