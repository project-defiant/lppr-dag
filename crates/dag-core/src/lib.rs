//! Core of the LPPR-DAG baseline programme model.

pub mod annotation;
pub mod data;
pub mod error;
pub mod likelihood;
pub mod model;
pub mod params;

pub use annotation::{AnnotationTerm, DenseAnnotation, NoAnnotation};
pub use data::BaselineData;
pub use error::DagError;
pub use model::BaselineModel;
pub use params::{BaselineParams, BaselinePrior};
