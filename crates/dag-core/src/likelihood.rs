//! Negative-binomial log likelihood and its analytic derivatives.
//!
//! The count model is `Y ~ NegBinomial(mean = s * mu, concentration = phi)`,
//! parameterised by its mean so the gradient chains directly onto `mu`.

use statrs::function::gamma::ln_gamma;

/// Log pmf of a negative binomial with the given mean and concentration
/// (shape) parameter.
///
/// `y` must be a non-negative count, `mean` and `concentration` positive.
pub fn log_pmf(y: f64, mean: f64, concentration: f64) -> f64 {
    if concentration <= 0.0 || mean <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let y_term = if y > 0.0 {
        y * (mean.ln() - (concentration + mean).ln())
    } else {
        0.0
    };
    ln_gamma(y + concentration) - ln_gamma(concentration) - ln_gamma(y + 1.0)
        + concentration * (concentration.ln() - (concentration + mean).ln())
        + y_term
}

/// Derivative of [`log_pmf`] with respect to the mean.
pub fn dlogp_dmean(y: f64, mean: f64, concentration: f64) -> f64 {
    concentration * (y - mean) / (mean * (concentration + mean))
}

/// Derivative of [`log_pmf`] with respect to the concentration.
pub fn dlogp_dconcentration(y: f64, mean: f64, concentration: f64) -> f64 {
    use statrs::function::gamma::digamma;
    digamma(y + concentration) - digamma(concentration)
        + (concentration / (concentration + mean)).ln()
        + 1.0
        - (concentration + y) / (concentration + mean)
}
