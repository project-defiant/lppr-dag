use thiserror::Error;

/// Errors returned by the LPPR-DAG core.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum LpprError {
    /// Input arrays have inconsistent shapes or lengths.
    #[error("invalid shape: {0}")]
    Shape(String),
    /// Input values violate the model domain (simplex, positivity, finiteness).
    #[error("invalid value: {0}")]
    Value(String),
    /// A parameter vector has the wrong length.
    #[error("invalid parameter dimension: expected {expected}, got {got}")]
    ParamDim { expected: usize, got: usize },
    /// A positive parameter was not positive.
    #[error("parameter {0} must be positive, got {1}")]
    NotPositive(&'static str, f64),
    /// The NUTS sampler failed.
    #[error("sampler error: {0}")]
    Sampler(String),
}
