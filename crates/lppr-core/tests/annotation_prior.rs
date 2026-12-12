//! Behavioural tests for the spike-and-slab annotation prior.

use lppr_core::annotation_prior::SpikeSlabPrior;

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "expected {b}, got {a} (tol {tol})");
}

#[test]
fn logp_included_matches_closed_form() {
    let prior = SpikeSlabPrior::new(0.25, 2.0).unwrap();
    let psi = [1.5];
    let included = [true];

    let expected = 0.25_f64.ln()
        - 0.5 * (2.0 * std::f64::consts::PI * 4.0).ln()
        - 1.5_f64.powi(2) / (2.0 * 4.0);
    approx(prior.logp(&psi, &included).unwrap(), expected, 1e-12);
}

#[test]
fn logp_excluded_uses_spike_mass_regardless_of_value() {
    let prior = SpikeSlabPrior::new(0.25, 2.0).unwrap();

    let a = prior.logp(&[0.0], &[false]).unwrap();
    let b = prior.logp(&[123.0], &[false]).unwrap();

    approx(a, 0.75_f64.ln(), 1e-12);
    approx(a, b, 1e-12);
}

#[test]
fn logp_sums_over_entries() {
    let prior = SpikeSlabPrior::new(0.3, 1.25).unwrap();
    let psi = [0.5, -2.0, 7.0];
    let included = [true, true, false];

    let total = prior.logp(&psi, &included).unwrap();
    let first = SpikeSlabPrior::new(0.3, 1.25)
        .unwrap()
        .logp(&psi[..2], &included[..2])
        .unwrap();
    let last = SpikeSlabPrior::new(0.3, 1.25)
        .unwrap()
        .logp(&psi[2..], &included[2..])
        .unwrap();

    approx(total, first + last, 1e-12);
}

#[test]
fn logp_is_symmetric_in_psi() {
    let prior = SpikeSlabPrior::new(0.4, 0.75).unwrap();
    let psi = [0.1, -3.2, 0.0];
    let included = [true, true, false];

    approx(
        prior.logp(&psi, &included).unwrap(),
        prior.logp(&[-psi[0], -psi[1], -psi[2]], &included).unwrap(),
        1e-12,
    );
}

#[test]
fn grad_matches_finite_differences() {
    let prior = SpikeSlabPrior::new(0.2, 1.5).unwrap();
    let psi = [0.3, -1.1, 2.0, 0.0];
    let included = [true, true, true, false];

    let (_, grad) = prior.logp_grad(&psi, &included).unwrap();

    let h = 1e-6;
    for i in 0..psi.len() {
        let mut plus = psi;
        let mut minus = psi;
        plus[i] += h;
        minus[i] -= h;
        let numeric = (prior.logp(&plus, &included).unwrap()
            - prior.logp(&minus, &included).unwrap())
            / (2.0 * h);
        approx(grad[i], numeric, 1e-6);
    }
}

#[test]
fn grad_is_zero_for_excluded_entries() {
    let prior = SpikeSlabPrior::new(0.2, 1.5).unwrap();
    let psi = [0.3, -1.1];
    let included = [false, true];

    let (_, grad) = prior.logp_grad(&psi, &included).unwrap();

    approx(grad[0], 0.0, 0.0);
    assert!(grad[1] != 0.0);
}

#[test]
fn grad_rejects_wrong_output_length() {
    let prior = SpikeSlabPrior::new(0.2, 1.5).unwrap();
    let mut out = [0.0; 1];

    assert!(prior.grad(&[0.0, 1.0], &[true, false], &mut out).is_err());
}

#[test]
fn rejects_invalid_parameters() {
    for (pi, tau) in [
        (0.0, 1.0),
        (1.0, 1.0),
        (-0.1, 1.0),
        (1.1, 1.0),
        (f64::NAN, 1.0),
        (0.5, 0.0),
        (0.5, -1.0),
        (0.5, f64::INFINITY),
        (0.5, f64::NAN),
    ] {
        assert!(
            SpikeSlabPrior::new(pi, tau).is_err(),
            "accepted pi={pi} tau={tau}"
        );
    }
}

#[test]
fn rejects_length_mismatch() {
    let prior = SpikeSlabPrior::new(0.5, 1.0).unwrap();

    assert!(prior.logp(&[0.0, 1.0], &[true]).is_err());
    assert!(prior.logp_grad(&[0.0], &[true, false]).is_err());
}
