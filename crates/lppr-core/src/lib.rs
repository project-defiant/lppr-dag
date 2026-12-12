//! Density and gradient kernels for the LPPR-DAG Bayesian model.
//!
//! The crate is split into small, testable modules:
//!
//! - [`linalg`]: the orthogonal complement of the baseline programme matrix;
//! - [`special`]: the log-gamma and digamma functions used by the
//!   negative-binomial and Dirichlet densities;
//! - [`novel`]: the novel-programme model for perturbed cells.

pub mod linalg;
pub mod novel;
pub mod special;
