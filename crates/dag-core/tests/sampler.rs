//! NUTS sampler: reproducibility and fake-data recovery of the planted
//! loading matrix and cell-type effect.

use dag_core::{BaselineData, BaselineModel, BaselineParams, BaselinePrior, NoAnnotation};

fn dummy_data(counts: Vec<f64>) -> BaselineData {
    // 12 cells, 8 genes, 2 programmes, 2 donors, 2 cell types, 1 batch.
    let n = 12;
    let mut donor = Vec::with_capacity(n);
    let mut cell_type = Vec::with_capacity(n);
    for c in 0..n {
        donor.push(c % 2);
        cell_type.push(if c < 6 { 0 } else { 1 });
    }
    BaselineData::new(
        counts,
        (0..n).map(|c| 1.0 + 0.1 * (c % 3) as f64).collect(),
        donor,
        2,
        cell_type,
        2,
        vec![
            0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5,
        ],
        1,
        n,
        8,
        2,
    )
    .unwrap()
}

fn planted() -> BaselineParams {
    let (n, g, k) = (12, 8, 2);
    let mut h0 = vec![0.0; k * g];
    for gene in 0..g {
        let (a, b) = if gene < 4 { (0.85, 0.15) } else { (0.15, 0.85) };
        h0[gene] = a;
        h0[g + gene] = b;
    }
    let mut u = vec![0.0; n * k];
    for cell in 0..n {
        let (a, b) = if cell < 6 { (0.8, 0.2) } else { (0.25, 0.75) };
        u[cell * k] = a;
        u[cell * k + 1] = b;
    }
    BaselineParams {
        h0,
        u,
        gamma: vec![1.5, -1.5, -1.5, 1.5],
        zeta: vec![0.1, -0.1],
        mu0: vec![0.0, 0.0],
        phi0: vec![0.0, 0.0],
        psi0: vec![],
        eps0: vec![0.0; k * g],
        phi: 8.0,
    }
}

fn simulated() -> (BaselineModel<NoAnnotation>, BaselineParams) {
    let params = planted();
    let template = BaselineModel::new(
        dummy_data(vec![0.0; 12 * 8]),
        NoAnnotation,
        BaselinePrior::default(),
    )
    .unwrap();
    let counts = template.simulate_counts(&params, 42);
    let model =
        BaselineModel::new(dummy_data(counts), NoAnnotation, BaselinePrior::default()).unwrap();
    (model, params)
}

fn settings() -> dag_core::sampler::SampleSettings {
    dag_core::sampler::SampleSettings {
        draws: 300,
        warmup: 300,
        seed: 0,
        maxdepth: 6,
        target_accept: 0.8,
    }
}

#[test]
fn sampling_is_reproducible() {
    let (model, _) = simulated();
    let settings = settings();
    let a = model.sample(&settings).unwrap();
    let b = model.sample(&settings).unwrap();
    assert_eq!(a.draws.len(), settings.draws);
    assert_eq!(a.draws[0], b.draws[0]);
    assert_eq!(a.step_size, b.step_size);
}

#[test]
fn recovers_the_planted_loading_matrix() {
    let (model, planted) = simulated();
    let out = model.sample(&settings()).unwrap();
    let k = 2;
    let g = 8;
    for prog in 0..k {
        let mut post = vec![0.0; g];
        for draw in &out.draws {
            for (gene, value) in post.iter_mut().enumerate() {
                *value += draw.h0[prog * g + gene] / out.draws.len() as f64;
            }
        }
        let planted_row: Vec<f64> = (0..g).map(|gene| planted.h0[prog * g + gene]).collect();
        let cos = cosine(&post, &planted_row);
        assert!(cos > 0.8, "programme {prog}: cosine = {cos}");
    }
}

#[test]
fn recovers_the_cell_type_effect_with_a_tight_usage_prior() {
    // gamma only enters through the Dirichlet mean of U, so it is weakly
    // identified when U is free per cell (alpha0 small). With a tight usage
    // prior the planted cell-type effect must be recovered.
    use dag_core::params::BaselinePrior;

    let prior = BaselinePrior {
        alpha0: 20.0,
        ..BaselinePrior::default()
    };
    let template =
        BaselineModel::new(dummy_data(vec![0.0; 12 * 8]), NoAnnotation, prior.clone()).unwrap();
    let planted = template.sample_prior(9);
    let counts = template.simulate_counts(&planted, 42);
    let model = BaselineModel::new(dummy_data(counts), NoAnnotation, prior).unwrap();
    let out = model.sample(&settings()).unwrap();
    let k = 2;
    let t = 2;
    let mut post = vec![0.0; k * t];
    for draw in &out.draws {
        for (i, value) in post.iter_mut().enumerate().take(k * t) {
            *value += draw.gamma[i] / out.draws.len() as f64;
        }
    }
    let post = double_centre(&post, k, t);
    let truth = double_centre(&planted.gamma, k, t);
    // Programme labels are exchangeable: score the best of the two orders.
    let swapped: Vec<f64> = (0..k * t)
        .map(|i| post[((k - 1 - i / t) * t) + i % t])
        .collect();
    let score = cosine(&post, &truth).max(cosine(&swapped, &truth));
    assert!(score > 0.7, "gamma contrast cosine = {score}");
}

fn double_centre(values: &[f64], k: usize, t: usize) -> Vec<f64> {
    let row_mean: Vec<f64> = (0..k)
        .map(|j| (0..t).map(|ct| values[j * t + ct]).sum::<f64>() / t as f64)
        .collect();
    let col_mean: Vec<f64> = (0..t)
        .map(|ct| (0..k).map(|j| values[j * t + ct]).sum::<f64>() / k as f64)
        .collect();
    let total: f64 = values.iter().sum::<f64>() / (k * t) as f64;
    (0..k * t)
        .map(|i| values[i] - row_mean[i / t] - col_mean[i % t] + total)
        .collect()
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / (na * nb)
}
