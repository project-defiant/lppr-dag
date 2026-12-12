//! Negative-binomial log likelihood and its analytic derivatives.

use dag_core::likelihood::{dlogp_dconcentration, dlogp_dmean, log_pmf};
use statrs::distribution::{Discrete, NegativeBinomial};

fn statrs_logpmf(y: f64, mean: f64, concentration: f64) -> f64 {
    let p = concentration / (concentration + mean);
    NegativeBinomial::new(concentration, p)
        .unwrap()
        .ln_pmf(y as u64)
}

#[test]
fn matches_the_statrs_negative_binomial() {
    for &y in &[0.0, 1.0, 4.0, 17.0] {
        for &mean in &[0.5, 3.0, 12.0] {
            for &phi in &[0.4, 2.0, 9.0] {
                let got = log_pmf(y, mean, phi);
                let want = statrs_logpmf(y, mean, phi);
                assert!(
                    (got - want).abs() < 1e-10,
                    "y={y} mean={mean} phi={phi}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn mean_derivative_matches_finite_differences() {
    let h = 1e-6;
    for &y in &[0.0, 2.0, 11.0] {
        for &mean in &[0.7, 4.0] {
            for &phi in &[0.5, 3.0] {
                let fd = (log_pmf(y, mean + h, phi) - log_pmf(y, mean - h, phi)) / (2.0 * h);
                let analytic = dlogp_dmean(y, mean, phi);
                assert!(
                    (fd - analytic).abs() < 1e-6,
                    "y={y} mean={mean} phi={phi}: fd={fd} analytic={analytic}"
                );
            }
        }
    }
}

#[test]
fn concentration_derivative_matches_finite_differences() {
    let h = 1e-6;
    for &y in &[0.0, 3.0, 9.0] {
        for &mean in &[1.2, 6.0] {
            for &phi in &[0.8, 4.0] {
                let fd = (log_pmf(y, mean, phi + h) - log_pmf(y, mean, phi - h)) / (2.0 * h);
                let analytic = dlogp_dconcentration(y, mean, phi);
                assert!(
                    (fd - analytic).abs() < 1e-6,
                    "y={y} mean={mean} phi={phi}: fd={fd} analytic={analytic}"
                );
            }
        }
    }
}
