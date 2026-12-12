//! The orthogonal complement of the baseline programme matrix must be a
//! genuine projection: orthogonal to `H0`, idempotent, and with the chain-rule
//! gradient used by the novel-programme kernel.

use lppr_core::linalg::OrthogonalBasis;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn row(m: &[f64], width: usize, i: usize) -> &[f64] {
    &m[i * width..(i + 1) * width]
}

#[test]
fn projection_is_orthogonal_to_h0() {
    // Three baseline programmes on five genes.
    let h0 = [
        1.0, 2.0, 0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, 1.0, 0.0, //
        1.0, 0.0, 1.0, 0.0, 2.0,
    ];
    let basis = OrthogonalBasis::from_loadings(&h0, 3, 5, 1e-12).unwrap();
    assert_eq!(basis.rank(), 3);

    let a = [0.5, -1.0, 2.0, 0.3, 0.7, 1.1, 0.2, -0.4, 0.9, 0.0];
    let dh = basis.project(&a, 2);
    for r in 0..2 {
        for k in 0..3 {
            let inner = dot(row(&dh, 5, r), row(&h0, 5, k));
            assert!(inner.abs() < 1e-10, "row {r} programme {k}: {inner}");
        }
    }
}

#[test]
fn projection_is_idempotent_and_keeps_complement() {
    let h0 = [1.0, 1.0, 0.0, 0.0];
    let basis = OrthogonalBasis::from_loadings(&h0, 1, 4, 1e-12).unwrap();
    // A vector already in the complement is unchanged.
    let complement = [1.0, -1.0, 2.0, 3.0];
    let projected = basis.project(&complement, 1);
    for (p, c) in projected.iter().zip(&complement) {
        assert!((p - c).abs() < 1e-12);
    }
    let twice = basis.project(&projected, 1);
    for (t, p) in twice.iter().zip(&projected) {
        assert!((t - p).abs() < 1e-12);
    }
}

#[test]
fn rank_deficient_h0_keeps_full_rank_basis() {
    // Second programme is twice the first: rank one.
    let h0 = [1.0, 2.0, 0.0, 2.0, 4.0, 0.0];
    let basis = OrthogonalBasis::from_loadings(&h0, 2, 3, 1e-10).unwrap();
    assert_eq!(basis.rank(), 1);
    let a = [1.0, 2.0, 3.0];
    let dh = basis.project(&a, 1);
    assert!(dot(&dh, &h0[..3]).abs() < 1e-10);
}

#[test]
fn project_grad_matches_finite_difference() {
    let h0 = [0.3, -1.0, 0.7, 2.0, 0.0, 0.4];
    let basis = OrthogonalBasis::from_loadings(&h0, 2, 3, 1e-12).unwrap();
    let a = [0.2, -0.5, 1.0, 0.4, 0.9, -0.3];
    let g = [1.0, -2.0, 0.5, 0.7, 0.1, -1.5];

    let objective = |x: &[f64]| dot(&basis.project(x, 2), &g);

    let mut analytic = g.to_vec();
    basis.project_grad(&mut analytic, 2);

    let eps = 1e-6;
    for i in 0..a.len() {
        let mut plus = a;
        plus[i] += eps;
        let mut minus = a;
        minus[i] -= eps;
        let fd = (objective(&plus) - objective(&minus)) / (2.0 * eps);
        assert!(
            (fd - analytic[i]).abs() < 1e-6,
            "entry {i}: fd {fd} analytic {}",
            analytic[i]
        );
    }
}

#[test]
fn dimension_mismatch_is_an_error() {
    let h0 = [1.0, 0.0, 0.0];
    assert!(OrthogonalBasis::from_loadings(&h0, 2, 3, 1e-12).is_err());
}

#[test]
fn masked_projection_is_zero_on_excluded_genes() {
    use lppr_core::linalg::MaskedProjector;

    let h0 = [
        1.0, 2.0, 0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, 1.0, 0.0,
    ];
    let basis = OrthogonalBasis::from_loadings(&h0, 2, 5, 1e-12).unwrap();
    let included = [true, false, true, true, false];
    let projector = MaskedProjector::new(&basis, &included).unwrap();
    assert_eq!(projector.n_genes(), 5);
    assert!(projector.dimension() >= 1);

    let a = [0.5, -1.0, 2.0, 0.3, 0.7];
    let out = projector.project(&a);
    assert_eq!(out[1], 0.0);
    assert_eq!(out[4], 0.0);
    for k in 0..2 {
        assert!(dot(&out, row(&h0, 5, k)).abs() < 1e-12);
    }
    let twice = projector.project(&out);
    for (t, o) in twice.iter().zip(&out) {
        assert!((t - o).abs() < 1e-12);
    }
}

#[test]
fn masked_project_grad_matches_finite_difference() {
    use lppr_core::linalg::MaskedProjector;

    let h0 = [0.3, -1.0, 0.7, 2.0, 0.0, 0.4];
    let basis = OrthogonalBasis::from_loadings(&h0, 2, 3, 1e-12).unwrap();
    let included = [true, false, true];
    let projector = MaskedProjector::new(&basis, &included).unwrap();
    let a = [0.2, -0.5, 1.0];
    let g = [1.0, -2.0, 0.5];

    let objective = |x: &[f64]| dot(&projector.project(x), &g);
    let mut analytic = g.to_vec();
    projector.project_grad(&mut analytic);

    let eps = 1e-6;
    for i in 0..a.len() {
        let mut plus = a;
        plus[i] += eps;
        let mut minus = a;
        minus[i] -= eps;
        let fd = (objective(&plus) - objective(&minus)) / (2.0 * eps);
        assert!(
            (fd - analytic[i]).abs() < 1e-6,
            "entry {i}: fd {fd} vs {analytic:?}"
        );
    }
}

#[test]
fn masking_every_gene_leaves_a_zero_dimensional_space() {
    use lppr_core::linalg::MaskedProjector;

    let h0 = [1.0, 0.0];
    let basis = OrthogonalBasis::from_loadings(&h0, 1, 2, 1e-12).unwrap();
    let projector = MaskedProjector::new(&basis, &[false, false]).unwrap();
    assert_eq!(projector.dimension(), 0);
    assert_eq!(projector.project(&[1.0, 2.0]), vec![0.0, 0.0]);
}

#[test]
fn masked_projection_without_exclusions_is_the_plain_projection() {
    use lppr_core::linalg::MaskedProjector;

    let h0 = [1.0, 2.0, 0.0, 0.0, 1.0];
    let basis = OrthogonalBasis::from_loadings(&h0, 1, 5, 1e-12).unwrap();
    let projector = MaskedProjector::new(&basis, &[true; 5]).unwrap();
    let a = [0.5, -1.0, 2.0, 0.3, 0.7];
    let plain = basis.project(&a, 1);
    let masked = projector.project(&a);
    for (p, m) in plain.iter().zip(&masked) {
        assert!((p - m).abs() < 1e-12);
    }
}

#[test]
fn masked_projection_validates_the_mask_length() {
    use lppr_core::linalg::MaskedProjector;

    let h0 = [1.0, 0.0];
    let basis = OrthogonalBasis::from_loadings(&h0, 1, 2, 1e-12).unwrap();
    assert!(MaskedProjector::new(&basis, &[true]).is_err());
}

#[test]
fn masked_projection_matches_the_independent_pinv_reference() {
    use lppr_core::linalg::MaskedProjector;

    // Overlapping baseline support: every pair of programmes shares genes.
    let h0 = [
        1.0, 2.0, 0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, 1.0, 0.0, //
        0.5, 0.0, 0.0, 1.0, 1.0,
    ];
    let basis = OrthogonalBasis::from_loadings(&h0, 3, 5, 1e-12).unwrap();
    let included = [true, true, false, true, true];
    let projector = MaskedProjector::new(&basis, &included).unwrap();
    let a = [0.5, -1.0, 2.0, 0.3, 0.7];
    let out = projector.project(&a);

    // Reference from numpy: Z - Z Q^T (Q Z Q^T)^+ Q Z applied to a.
    let reference = [
        0.304_761_904_761_904_8,
        -0.076_190_476_190_476_18,
        0.0,
        0.0,
        -0.152_380_952_380_952_34,
    ];
    for (o, e) in out.iter().zip(&reference) {
        assert!(
            (o - e).abs() < 1e-10,
            "out {out:?}, reference {reference:?}"
        );
    }
    for k in 0..3 {
        assert!(
            dot(&out, row(&h0, 5, k)).abs() < 1e-10,
            "programme {k}: {}",
            dot(&out, row(&h0, 5, k))
        );
    }
    let twice = projector.project(&out);
    for (t, o) in twice.iter().zip(&out) {
        assert!((t - o).abs() < 1e-10, "idempotency: {t} vs {o}");
    }
}
