//! The pluggable annotation term of the baseline loading prior.

use dag_core::annotation::{AnnotationTerm, DenseAnnotation, NoAnnotation};

fn dense() -> DenseAnnotation {
    // 3 genes x 2 terms, column-major gene-major layout: gene0 -> a0=1, a1=0;
    // gene1 -> a0=0.5, a1=2; gene2 -> a0=0, a1=1.
    DenseAnnotation::new(vec![1.0, 0.0, 0.5, 2.0, 0.0, 1.0], 3, 2, 1.5).unwrap()
}

#[test]
fn empty_annotation_is_a_no_op() {
    let ann = NoAnnotation;
    assert_eq!(ann.n_terms(), 0);
    assert_eq!(ann.n_genes(), 0);
    let mut logits = vec![0.1, -0.2, 0.3];
    ann.add_to_logits(&[], 1, &mut logits);
    assert_eq!(logits, vec![0.1, -0.2, 0.3]);
    assert_eq!(ann.log_prior(&[]), 0.0);
    let mut grad: Vec<f64> = vec![];
    ann.grad_prior(&[], &mut grad);
    assert!(grad.is_empty());
}

#[test]
fn dense_annotation_adds_psi_times_a_to_the_logits() {
    let ann = dense();
    assert_eq!(ann.n_terms(), 2);
    assert_eq!(ann.n_genes(), 3);
    // 2 programmes, psi = [[0.5, -1.0], [2.0, 0.25]].
    let psi = vec![0.5, -1.0, 2.0, 0.25];
    let mut logits = vec![0.0; 2 * 3];
    ann.add_to_logits(&psi, 2, &mut logits);
    // programme 0, gene 0: 0.5*1 + -1*0 = 0.5
    assert!((logits[0] - 0.5).abs() < 1e-12);
    // programme 0, gene 1: 0.5*0.5 + -1*2 = -1.75
    assert!((logits[1] + 1.75).abs() < 1e-12);
    // programme 1, gene 2: 2*0 + 0.25*1 = 0.25
    assert!((logits[5] - 0.25).abs() < 1e-12);
}

#[test]
fn dense_annotation_accumulates_the_psi_gradient() {
    let ann = dense();
    // dlogits for programme 0 = [1, 2, 3], programme 1 = [0, -1, 0.5].
    let dlogits = vec![1.0, 2.0, 3.0, 0.0, -1.0, 0.5];
    let mut grad = vec![0.0; 2 * 2];
    ann.accumulate_grad(&dlogits, 2, &mut grad);
    // psi[0,0] = 1*1 + 2*0.5 + 3*0 = 2
    assert!((grad[0] - 2.0).abs() < 1e-12);
    // psi[0,1] = 1*0 + 2*2 + 3*1 = 7
    assert!((grad[1] - 7.0).abs() < 1e-12);
    // psi[1,0] = 0*1 + -1*0.5 + 0.5*0 = -0.5
    assert!((grad[2] + 0.5).abs() < 1e-12);
    // psi[1,1] = 0*0 + -1*2 + 0.5*1 = -1.5
    assert!((grad[3] + 1.5).abs() < 1e-12);
}

#[test]
fn dense_annotation_prior_matches_finite_differences() {
    let ann = dense();
    let psi = vec![0.3, -1.2, 0.7, 0.1];
    let h = 1e-6;
    let mut grad = vec![0.0; psi.len()];
    ann.grad_prior(&psi, &mut grad);
    for i in 0..psi.len() {
        let mut plus = psi.clone();
        let mut minus = psi.clone();
        plus[i] += h;
        minus[i] -= h;
        let fd = (ann.log_prior(&plus) - ann.log_prior(&minus)) / (2.0 * h);
        assert!(
            (fd - grad[i]).abs() < 1e-6,
            "entry {i}: fd={fd} analytic={}",
            grad[i]
        );
    }
}

#[test]
fn dense_annotation_rejects_wrong_dimensions() {
    assert!(DenseAnnotation::new(vec![1.0, 0.0], 3, 2, 1.0).is_err());
    assert!(DenseAnnotation::new(vec![1.0; 6], 3, 2, 0.0).is_err());
}

#[test]
fn any_annotation_dispatches_between_variants() {
    use dag_core::annotation::AnyAnnotation;
    let mut dense = AnyAnnotation::Dense(dense());
    assert_eq!(dense.n_terms(), 2);
    assert_eq!(dense.n_genes(), 3);
    let mut logits = vec![0.0; 3];
    dense.add_to_logits(&[1.0, 0.5], 1, &mut logits);
    assert!((logits[0] - 1.0).abs() < 1e-12);

    let mut none = AnyAnnotation::None(NoAnnotation);
    assert_eq!(none.n_terms(), 0);
    none.add_to_logits(&[], 1, &mut logits);
    assert_eq!(logits, vec![1.0, 1.5, 0.5]);
}
