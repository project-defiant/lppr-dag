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

#[test]
fn prior_usage_follows_the_dirichlet_mean() {
    // With a large concentration the prior draw of U must hug m0, the
    // softmax of the structured effects; an independent logit-normal draw
    // would not.
    use dag_core::params::BaselinePrior;

    let template = model();
    let data = template.data().clone();
    let tight = BaselineModel::new(
        data.clone(),
        DenseAnnotation::new(vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 0.0], 4, 2, 1.0).unwrap(),
        BaselinePrior {
            alpha0: 1000.0,
            ..BaselinePrior::default()
        },
    )
    .unwrap();
    let params = tight.sample_prior(5);
    let k = data.n_programmes();
    let t = data.n_cell_type();
    let b = data.n_batch();
    for cell in 0..data.n_cells() {
        let mut v = vec![0.0; k];
        for (j, value) in v.iter_mut().enumerate() {
            *value = params.mu0[j] + params.gamma[j * t + data.cell_type(cell)];
            for batch in 0..b {
                *value += data.batch(cell, batch) * params.zeta[j * b + batch];
            }
        }
        let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = v.iter().map(|x| (x - max).exp()).sum();
        for (j, &value) in v.iter().enumerate() {
            let m0 = (value - max).exp() / sum;
            assert!(
                (params.u[cell * k + j] - m0).abs() < 0.05,
                "cell {cell} programme {j}: u={} m0={m0}",
                params.u[cell * k + j]
            );
        }
    }
}

#[test]
fn prior_annotation_weights_follow_the_annotation_slab() {
    // `psi0` is drawn from the annotation prior's own scale. A hard-coded
    // unit scale would make the two empirical sds below identical.
    let draws = 400;
    let sd = |annotation_sd: f64| {
        let annotation = DenseAnnotation::new(
            vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 0.0],
            4,
            2,
            annotation_sd,
        )
        .unwrap();
        let model = BaselineModel::new(data(), annotation, BaselinePrior::default()).unwrap();
        let mut values = Vec::new();
        for seed in 0..draws {
            values.extend(model.sample_prior(seed).psi0);
        }
        (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
    };
    let narrow = sd(0.2);
    let wide = sd(3.0);
    assert!(
        (narrow - 0.2).abs() < 0.05,
        "psi0 sd {narrow}, expected 0.2"
    );
    assert!((wide - 3.0).abs() < 0.5, "psi0 sd {wide}, expected 3.0");
}

#[test]
fn prior_effects_follow_the_restricted_normal() {
    // The prior is Normal(0, sd^2) on the *expanded* gauge-fixed effects, so
    // the free coordinates are a projection, not independent N(0, sd^2).
    // With k = t = 2 the double-centred gamma has entries +-d with
    // Var(d) = 0.25 for unit sd, i.e. sd 0.5, not 1.
    let model = model();
    let draws = 500;
    let mut values = Vec::with_capacity(draws);
    for seed in 0..draws {
        values.push(model.sample_prior(seed as u64).gamma[0]);
    }
    let sd = (values.iter().map(|v| v * v).sum::<f64>() / draws as f64).sqrt();
    assert!((sd - 0.5).abs() < 0.1, "gamma sd = {sd}, expected 0.5");
}
