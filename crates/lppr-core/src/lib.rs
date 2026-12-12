//! Core numerical kernels for the LPPR-DAG model.
//!
//! The crate is split into small, testable modules:
//!
//! - [`annotation_prior`]: the sparse annotation prior on programme loadings;
//! - [`error`], [`identifiability`], [`sampler`], [`structural`]: the structured
//!   perturbation/donor/cell-type model for programme usage;
//! - [`linalg`]: the orthogonal complement of the baseline programme matrix;
//! - [`special`]: log-gamma and digamma;
//! - [`novel`]: the novel-programme model for perturbed cells.

pub mod annotation_prior;
pub mod error;
pub mod identifiability;
pub mod linalg;
pub mod novel;
pub mod sampler;
pub mod special;
pub mod structural;

pub use error::LpprError;
pub use identifiability::{Component, IdentifiabilityReport, identifiability};
pub use sampler::{SampleOutput, SampleSettings};
pub use structural::{
    MapOutput, MapSettings, StructuralData, StructuralModel, StructuralParams, StructuralPrior,
};
