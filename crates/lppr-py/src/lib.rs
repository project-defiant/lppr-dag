//! Python bindings for the LPPR-DAG Rust core.

use pyo3::prelude::*;

/// The `lppr_py` extension module.
#[pymodule]
fn lppr_py(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
