//! Core numerical kernels for the LPPR-DAG model.
//!
//! LPPR-DAG core: the sparse annotation prior on programme loadings
//! ([`annotation_prior`]) and the structured perturbation/donor/cell-type
//! model for programme usage ([`structural`], [`identifiability`]).

pub mod annotation_prior;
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
