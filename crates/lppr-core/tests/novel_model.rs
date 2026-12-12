//! The novel-programme model: negative-binomial residual likelihood,
//! Dirichlet usage prior, orthogonal loading parameterisation and the
//! novelty spike-and-slab.  Every analytic gradient is checked against
//! central finite differences.

use lppr_core::novel::{NovelData, NovelError, NovelGradient, NovelModel, NovelPriors, NovelState};

const N_GENES: usize = 5;
const N_CELLS: usize = 4;
const N_BASELINE: usize = 2;
const N_NOVEL: usize = 2;
const N_TYPES: usize = 2;

fn priors() -> NovelPriors {
    NovelPriors {
        dirichlet_concentration: 4.0,
        novelty_pi0: 0.4,
        novelty_slab: 1.5,
        novelty_kappa: 1.0,
        phi_log_mean: 0.0,
        phi_log_sd: 1.0,
    }
}

fn h0() -> Vec<f64> {
    // Two baseline programmes that load only on the first two genes, so the
    // orthogonal complement contains the positive directions on genes 2-4
    // and the negative-binomial mean can stay positive.
    vec![
        1.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, 0.0,
    ]
}

fn model() -> NovelModel {
    // Genes 0-1 lie in the row space of H0, so dH is zero there and the
    // residual must be zero too (a positive count with zero mean has
    // density zero).
    let residual = vec![
        0.0, 0.0, 0.0, 3.0, 1.0, //
        0.0, 0.0, 1.0, 0.0, 2.0, //
        0.0, 0.0, 2.0, 2.0, 0.0, //
        9.0, 9.0, 9.0, 9.0, 9.0, // untreated: ignored
    ];
    let data = NovelData {
        residual,
        n_genes: N_GENES,
        size_factor: vec![1.0, 1.2, 0.8, 5.0],
        treated: vec![true, true, true, false],
        h0: h0(),
        n_baseline: N_BASELINE,
    };
    NovelModel::new(data, priors(), N_NOVEL, N_TYPES).unwrap()
}

fn state() -> NovelState {
    NovelState {
        a: vec![
            0.0, 0.0, 0.5, 0.2, 0.3, //
            0.0, 0.0, 0.2, 0.4, 0.1,
        ],
        v: vec![
            0.4, 0.6, //
            0.7, 0.3, //
            0.2, 0.8, //
            0.0, 0.0,
        ],
        phi: 2.5,
        nu0: vec![0.1, -0.2],
        gamma1: vec![0.3, -0.1, -0.2, 0.4], // types x novel
        beta: vec![0.2, -0.3, 0.1, 0.5],    // baseline x novel
    }
}

fn included() -> Vec<bool> {
    vec![
        true, false, true, true, false, true, true, false, true, true,
    ]
}

fn baseline_usage() -> Vec<f64> {
    vec![
        0.5, 0.2, //
        0.1, 0.7, //
        0.4, 0.4, //
        0.0, 0.0,
    ]
}

fn cell_type() -> Vec<usize> {
    vec![0, 1, 0, 1]
}

fn logp(m: &NovelModel, s: &NovelState) -> f64 {
    m.logp(s, &cell_type(), &baseline_usage(), &included())
        .unwrap()
}

fn check_fd(name: &str, analytic: f64, fd: f64) {
    let scale = analytic.abs().max(fd.abs()).max(1.0);
    assert!(
        (analytic - fd).abs() < 1e-5 * scale,
        "{name}: analytic {analytic}, finite difference {fd}"
    );
}

#[test]
fn d_h_is_orthogonal_to_h0_by_construction() {
    let m = model();
    let s = state();
    let dh = m.d_h(&s.a, &[true; 10]).unwrap();
    let h = h0();
    for l in 0..N_NOVEL {
        for k in 0..N_BASELINE {
            let inner: f64 = (0..N_GENES)
                .map(|g| dh[l * N_GENES + g] * h[k * N_GENES + g])
                .sum();
            assert!(inner.abs() < 1e-12, "programme {l} baseline {k}: {inner}");
        }
    }
}

#[test]
fn excluded_entries_are_identically_zero() {
    let m = model();
    let s = state();
    let mask = included();
    let dh = m.d_h(&s.a, &mask).unwrap();
    for (i, keep) in mask.iter().enumerate() {
        if !keep {
            assert_eq!(dh[i], 0.0, "entry {i} should be pinned at zero");
        }
    }
    let h = h0();
    for l in 0..N_NOVEL {
        for k in 0..N_BASELINE {
            let inner: f64 = (0..N_GENES)
                .map(|g| dh[l * N_GENES + g] * h[k * N_GENES + g])
                .sum();
            assert!(inner.abs() < 1e-12);
        }
    }

    // An excluded raw coordinate cannot influence the density at all: the
    // spike is a point mass, not a flat density.
    let before = m.logp(&s, &cell_type(), &baseline_usage(), &mask).unwrap();
    let mut moved = s.clone();
    for (i, keep) in mask.iter().enumerate() {
        if !keep {
            moved.a[i] += 10.0;
        }
    }
    let after = m
        .logp(&moved, &cell_type(), &baseline_usage(), &mask)
        .unwrap();
    assert!((before - after).abs() < 1e-12);
}

#[test]
fn negative_binomial_likelihood_matches_a_hand_computed_value() {
    // One treated cell, one gene with mu = 2 * 0.6 * 0.8 = 0.96 and r = 1,
    // phi = 3; scipy.stats.nbinom.logpmf(1, 3, 3 / (3 + 0.96)) =
    // -1.1513489409133733.  The other gene has mu = r = 0 and contributes 0.
    let data = NovelData {
        residual: vec![0.0, 1.0, 0.0, 0.0],
        n_genes: 2,
        size_factor: vec![2.0, 1.0],
        treated: vec![true, false],
        h0: vec![1.0, 0.0],
        n_baseline: 1,
    };
    let m = NovelModel::new(data, priors(), 1, 1).unwrap();
    let s = NovelState {
        a: vec![0.5, 0.8],
        v: vec![0.6, 0.0],
        phi: 3.0,
        nu0: vec![0.0],
        gamma1: vec![0.0],
        beta: vec![0.0],
    };
    let parts = m
        .logp_parts(&s, &[0, 0], &[1.0, 0.0], &[true, true])
        .unwrap();
    assert!((parts.likelihood - (-1.1513489409133733)).abs() < 1e-12);
}

#[test]
fn untreated_cells_do_not_enter_the_likelihood() {
    let m = model();
    let s = state();
    let mut changed = s.clone();
    // The untreated cell's residual is ignored, so changing it changes
    // nothing.
    let other = NovelModel::new(
        NovelData {
            residual: vec![
                0.0, 0.0, 0.0, 3.0, 1.0, //
                0.0, 0.0, 1.0, 0.0, 2.0, //
                0.0, 0.0, 2.0, 2.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            n_genes: N_GENES,
            size_factor: vec![1.0, 1.2, 0.8, 5.0],
            treated: vec![true, true, true, false],
            h0: h0(),
            n_baseline: N_BASELINE,
        },
        priors(),
        N_NOVEL,
        N_TYPES,
    )
    .unwrap();
    assert_eq!(logp(&m, &s), logp(&other, &s));
    changed.phi = 2.5;
    assert_eq!(logp(&m, &changed), logp(&other, &changed));
}

#[test]
fn non_zero_usage_for_untreated_cells_is_rejected() {
    let m = model();
    let mut s = state();
    s.v[6] = 0.1; // untreated cell 3, programme 0
    assert!(matches!(
        m.logp(&s, &cell_type(), &baseline_usage(), &included()),
        Err(NovelError::UntreatedUsage { cell: 3 })
    ));
}

#[test]
fn novelty_prior_favours_genes_that_do_not_load_on_h0() {
    let m = model();
    // Gene 0 loads on H0, gene 2 does not.
    assert!(m.inclusion_probability(0) < m.inclusion_probability(2));
}

#[test]
fn dirichlet_mean_is_a_softmax() {
    let m = model();
    let s = state();
    let mean = m
        .dirichlet_mean(&s.nu0, &s.gamma1, &s.beta, &baseline_usage(), &cell_type())
        .unwrap();
    for c in 0..N_CELLS {
        let total: f64 = mean[c * N_NOVEL..(c + 1) * N_NOVEL].iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
    }
    // Cell 0, type 0: eta = nu0 + gamma1[0] + u . beta.
    let u = &baseline_usage()[..N_BASELINE];
    let eta0 = s.nu0[0] + s.gamma1[0] + u[0] * s.beta[0] + u[1] * s.beta[2];
    let eta1 = s.nu0[1] + s.gamma1[1] + u[0] * s.beta[1] + u[1] * s.beta[3];
    let denom = eta0.exp() + eta1.exp();
    assert!((mean[0] - eta0.exp() / denom).abs() < 1e-12);
    assert!((mean[1] - eta1.exp() / denom).abs() < 1e-12);
}

#[test]
fn gradient_matches_finite_differences() {
    let m = model();
    let s = state();
    let mut g = NovelGradient::zeros(&m);
    m.logp_grad(&s, &cell_type(), &baseline_usage(), &included(), &mut g)
        .unwrap();

    let eps = 1e-6;

    // Raw loading coordinates A.
    for i in 0..s.a.len() {
        let mut plus = s.clone();
        plus.a[i] += eps;
        let mut minus = s.clone();
        minus.a[i] -= eps;
        let fd = (logp(&m, &plus) - logp(&m, &minus)) / (2.0 * eps);
        check_fd(&format!("a[{i}]"), g.a[i], fd);
    }

    // Usage V (only treated rows can move).
    for c in 0..N_CELLS {
        for l in 0..N_NOVEL {
            let i = c * N_NOVEL + l;
            if !matches!(c, 0..=2) {
                assert_eq!(g.v[i], 0.0);
                continue;
            }
            let mut plus = s.clone();
            plus.v[i] += eps;
            let mut minus = s.clone();
            minus.v[i] -= eps;
            let fd = (logp(&m, &plus) - logp(&m, &minus)) / (2.0 * eps);
            check_fd(&format!("v[{i}]"), g.v[i], fd);
        }
    }

    // Dispersion.
    let mut plus = s.clone();
    plus.phi += eps;
    let mut minus = s.clone();
    minus.phi -= eps;
    check_fd(
        "phi",
        g.phi,
        (logp(&m, &plus) - logp(&m, &minus)) / (2.0 * eps),
    );

    // Softmax linear predictor: nu0, gamma1, beta.
    for i in 0..s.nu0.len() {
        let mut plus = s.clone();
        plus.nu0[i] += eps;
        let mut minus = s.clone();
        minus.nu0[i] -= eps;
        check_fd(
            &format!("nu0[{i}]"),
            g.nu0[i],
            (logp(&m, &plus) - logp(&m, &minus)) / (2.0 * eps),
        );
    }
    for i in 0..s.gamma1.len() {
        let mut plus = s.clone();
        plus.gamma1[i] += eps;
        let mut minus = s.clone();
        minus.gamma1[i] -= eps;
        check_fd(
            &format!("gamma1[{i}]"),
            g.gamma1[i],
            (logp(&m, &plus) - logp(&m, &minus)) / (2.0 * eps),
        );
    }
    for i in 0..s.beta.len() {
        let mut plus = s.clone();
        plus.beta[i] += eps;
        let mut minus = s.clone();
        minus.beta[i] -= eps;
        check_fd(
            &format!("beta[{i}]"),
            g.beta[i],
            (logp(&m, &plus) - logp(&m, &minus)) / (2.0 * eps),
        );
    }
}

#[test]
fn logp_is_the_sum_of_its_parts() {
    let m = model();
    let s = state();
    let parts = m
        .logp_parts(&s, &cell_type(), &baseline_usage(), &included())
        .unwrap();
    let total = parts.likelihood + parts.dirichlet + parts.novelty + parts.phi;
    assert!((logp(&m, &s) - total).abs() < 1e-12);
}

#[test]
fn a_non_positive_mean_with_positive_count_has_zero_density() {
    // dH = [0, -0.8] gives mu = -0.96 at the gene with a count of one.
    let data = NovelData {
        residual: vec![0.0, 1.0, 0.0, 0.0],
        n_genes: 2,
        size_factor: vec![2.0, 1.0],
        treated: vec![true, false],
        h0: vec![1.0, 0.0],
        n_baseline: 1,
    };
    let m = NovelModel::new(data, priors(), 1, 1).unwrap();
    let s = NovelState {
        a: vec![0.5, -0.8],
        v: vec![0.6, 0.0],
        phi: 3.0,
        nu0: vec![0.0],
        gamma1: vec![0.0],
        beta: vec![0.0],
    };
    assert_eq!(
        m.logp(&s, &[0, 0], &[1.0, 0.0], &[true, true]).unwrap(),
        f64::NEG_INFINITY
    );
    let mut g = NovelGradient::zeros(&m);
    let value = m
        .logp_grad(&s, &[0, 0], &[1.0, 0.0], &[true, true], &mut g)
        .unwrap();
    assert_eq!(value, f64::NEG_INFINITY);
    assert!(g.a.iter().all(|x| x.is_finite()));
}

#[test]
fn invalid_dimensions_and_parameters_are_rejected() {
    let data = NovelData {
        residual: vec![1.0, 2.0],
        n_genes: 2,
        size_factor: vec![1.0],
        treated: vec![true],
        h0: vec![1.0, 0.0],
        n_baseline: 1,
    };
    assert!(NovelModel::new(data, priors(), 1, 1).is_ok());

    let bad = NovelData {
        residual: vec![1.0],
        n_genes: 2,
        size_factor: vec![1.0],
        treated: vec![true],
        h0: vec![1.0, 0.0],
        n_baseline: 1,
    };
    assert!(matches!(
        NovelModel::new(bad, priors(), 1, 1),
        Err(NovelError::DimensionMismatch { .. })
    ));

    let mut bad_prior = priors();
    bad_prior.novelty_pi0 = 1.5;
    let data = NovelData {
        residual: vec![1.0, 2.0],
        n_genes: 2,
        size_factor: vec![1.0],
        treated: vec![true],
        h0: vec![1.0, 0.0],
        n_baseline: 1,
    };
    assert!(matches!(
        NovelModel::new(data, bad_prior, 1, 1),
        Err(NovelError::InvalidParameter { .. })
    ));
}
