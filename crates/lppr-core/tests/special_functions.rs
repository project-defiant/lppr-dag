//! Log-gamma and digamma are the only transcendental functions the
//! negative-binomial and Dirichlet kernels need; they must be accurate to
//! near machine precision without pulling in a dependency.

use lppr_core::special::{digamma, lgamma};

const EULER: f64 = 0.577_215_664_901_532_9;

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol * expected.abs().max(1.0),
        "actual {actual}, expected {expected}"
    );
}

#[test]
fn lgamma_matches_exact_values() {
    close(lgamma(1.0), 0.0, 1e-14);
    close(lgamma(2.0), 0.0, 1e-14);
    close(lgamma(5.0), 24.0_f64.ln(), 1e-13);
    close(lgamma(0.5), std::f64::consts::PI.sqrt().ln(), 1e-13);
    // Known large value: Gamma(171) overflows but its log does not.
    close(lgamma(171.0), 706.573_062_245_787_5, 1e-13);
}

#[test]
fn lgamma_satisfies_the_recurrence() {
    for x in [0.25_f64, 0.5, 1.5, 3.7, 12.0, 80.0] {
        close(lgamma(x + 1.0), lgamma(x) + x.ln(), 1e-12);
    }
}

#[test]
fn digamma_matches_exact_values() {
    close(digamma(1.0), -EULER, 1e-13);
    close(digamma(2.0), 1.0 - EULER, 1e-13);
    close(digamma(0.5), -EULER - 2.0 * 2.0_f64.ln(), 1e-13);
    // digamma(n) = H_{n-1} - Euler.
    close(digamma(5.0), 25.0 / 12.0 - EULER, 1e-13);
}

#[test]
fn digamma_satisfies_the_recurrence() {
    for x in [0.3_f64, 1.0, 2.5, 7.25, 40.0] {
        close(digamma(x + 1.0), digamma(x) + 1.0 / x, 1e-12);
    }
}
