//! Core numerical kernels for the LPPR-DAG model.
//!
//! Stage 3 of the DAG is the structured effect of perturbation, donor and cell
//! type on programme usage (see [`structural`] and [`identifiability`]).

pub mod error;
pub mod identifiability;
pub mod sampler;
pub mod structural;

pub use error::LpprError;
pub use identifiability::{Component, IdentifiabilityReport, identifiability};
pub use sampler::{SampleOutput, SampleSettings};
pub use structural::{
    MapOutput, MapSettings, StructuralData, StructuralModel, StructuralParams, StructuralPrior,
};
