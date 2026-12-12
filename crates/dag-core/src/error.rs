use thiserror::Error;

/// Errors raised while building or evaluating the baseline programme model.
#[derive(Debug, Error)]
pub enum DagError {
    /// A data buffer, label or hyper-parameter is invalid.
    #[error("invalid data: {0}")]
    Data(String),
    /// A parameter vector has the wrong length for the model.
    #[error("invalid parameter vector: {0}")]
    Param(String),
    /// The sampler could not run.
    #[error("sampler: {0}")]
    Sampler(String),
}
