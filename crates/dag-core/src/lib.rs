//! Core of the LPPR-DAG baseline programme model.

pub mod annotation;
pub mod data;
pub mod error;
pub mod likelihood;
pub mod model;
pub mod params;
pub mod sampler;
pub mod simulate;

pub use annotation::{AnnotationTerm, AnyAnnotation, DenseAnnotation, NoAnnotation};
pub use data::BaselineData;
pub use error::DagError;
pub use model::BaselineModel;
pub use params::{BaselineOptions, BaselineParams, BaselinePrior, Dispersion, Eps0Prior, MeanLink};
pub use sampler::{BaselineSampleOutput, SampleSettings};
