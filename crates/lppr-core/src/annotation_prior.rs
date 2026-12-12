//! Annotation prior on programme loadings.
//!
//! The model ties programme loadings to gene annotations through
//!
//! ```text
//! log H[k, g] = phi[k] + sum_a psi[k, a] A[g, a] + eps[k, g],
//! ```
//!
//! with a sparse weight matrix `psi`.  This module implements the
//! spike-and-slab prior on one programme's weights:
//!
//! ```text
//! psi[a] | z[a] = 1 ~ Normal(0, tau^2)
//! psi[a] | z[a] = 0 = 0
//! z[a] ~ Bernoulli(pi)
//! ```
//!
//! so the log density is a sum of a slab term for included annotations and a
//! point mass at zero for excluded ones.  The gradient with respect to `psi`
//! is zero for excluded entries; the inclusion indicators `z` are sampled or
//! optimised elsewhere.

use std::fmt;

/// Errors raised by the annotation prior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PriorError {
    /// A hyper-parameter is outside its support.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable description of the violation.
        reason: &'static str,
    },
    /// `psi` and the inclusion indicators have different lengths.
    LengthMismatch {
        /// Length of `psi`.
        psi: usize,
        /// Length of the inclusion indicators.
        included: usize,
    },
    /// The gradient output buffer has the wrong length.
    OutputLengthMismatch {
        /// Length of `psi`.
        psi: usize,
        /// Length of the output buffer.
        out: usize,
    },
}

impl fmt::Display for PriorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid prior parameter {name}: {reason}")
            }
            Self::LengthMismatch { psi, included } => write!(
                f,
                "psi has length {psi} but the inclusion vector has length {included}"
            ),
            Self::OutputLengthMismatch { psi, out } => {
                write!(
                    f,
                    "psi has length {psi} but the gradient buffer has length {out}"
                )
            }
        }
    }
}

impl std::error::Error for PriorError {}

/// Spike-and-slab prior on the annotation weights of one programme.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpikeSlabPrior {
    log_pi: f64,
    log_1m_pi: f64,
    slab_scale: f64,
    inv_var: f64,
    log_norm: f64,
}

impl SpikeSlabPrior {
    /// Build a prior with inclusion probability `pi` and slab scale `tau`.
    ///
    /// # Errors
    ///
    /// Returns [`PriorError::InvalidParameter`] unless `0 < pi < 1` and
    /// `tau` is finite and positive.
    pub fn new(pi: f64, slab_scale: f64) -> Result<Self, PriorError> {
        if !pi.is_finite() || !(0.0 < pi && pi < 1.0) {
            return Err(PriorError::InvalidParameter {
                name: "pi",
                reason: "must be finite and strictly between 0 and 1",
            });
        }
        if !slab_scale.is_finite() || slab_scale <= 0.0 {
            return Err(PriorError::InvalidParameter {
                name: "slab_scale",
                reason: "must be finite and strictly positive",
            });
        }
        let inv_var = 1.0 / (slab_scale * slab_scale);
        Ok(Self {
            log_pi: pi.ln(),
            log_1m_pi: (1.0 - pi).ln(),
            slab_scale,
            inv_var,
            log_norm: -0.5 * (2.0 * std::f64::consts::PI / inv_var).ln(),
        })
    }

    /// Inclusion probability `pi`.
    #[must_use]
    pub fn pi(&self) -> f64 {
        self.log_pi.exp()
    }

    /// Slab scale `tau`.
    #[must_use]
    pub fn slab_scale(&self) -> f64 {
        self.slab_scale
    }

    /// Log prior density of `psi` given the inclusion indicators.
    ///
    /// # Errors
    ///
    /// Returns [`PriorError::LengthMismatch`] if the two slices differ in
    /// length.
    pub fn logp(&self, psi: &[f64], included: &[bool]) -> Result<f64, PriorError> {
        self.check_lengths(psi, included)?;
        let mut total = 0.0;
        for (&value, &is_in) in psi.iter().zip(included) {
            if is_in {
                total += self.log_pi + self.log_norm - 0.5 * self.inv_var * value * value;
            } else {
                total += self.log_1m_pi;
            }
        }
        Ok(total)
    }

    /// Log prior density and its gradient with respect to `psi`.
    ///
    /// # Errors
    ///
    /// Returns [`PriorError::LengthMismatch`] if the two slices differ in
    /// length.
    pub fn logp_grad(&self, psi: &[f64], included: &[bool]) -> Result<(f64, Vec<f64>), PriorError> {
        self.check_lengths(psi, included)?;
        let mut total = 0.0;
        let mut grad = Vec::with_capacity(psi.len());
        for (&value, &is_in) in psi.iter().zip(included) {
            if is_in {
                total += self.log_pi + self.log_norm - 0.5 * self.inv_var * value * value;
                grad.push(-self.inv_var * value);
            } else {
                total += self.log_1m_pi;
                grad.push(0.0);
            }
        }
        Ok((total, grad))
    }

    /// Write the gradient with respect to `psi` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`PriorError::LengthMismatch`] if `psi` and `included` differ
    /// in length, or [`PriorError::OutputLengthMismatch`] if `out` does not
    /// match `psi`.
    pub fn grad(&self, psi: &[f64], included: &[bool], out: &mut [f64]) -> Result<(), PriorError> {
        self.check_lengths(psi, included)?;
        if out.len() != psi.len() {
            return Err(PriorError::OutputLengthMismatch {
                psi: psi.len(),
                out: out.len(),
            });
        }
        for ((slot, &value), &is_in) in out.iter_mut().zip(psi).zip(included) {
            *slot = if is_in { -self.inv_var * value } else { 0.0 };
        }
        Ok(())
    }

    fn check_lengths(&self, psi: &[f64], included: &[bool]) -> Result<(), PriorError> {
        if psi.len() == included.len() {
            Ok(())
        } else {
            Err(PriorError::LengthMismatch {
                psi: psi.len(),
                included: included.len(),
            })
        }
    }
}
