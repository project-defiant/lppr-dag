//! Core of the LPPR-DAG baseline programme model.

pub mod annotation;
pub mod data;
pub mod error;
pub mod likelihood;

pub use data::BaselineData;
pub use error::DagError;
