//! PyO3 bindings for `lppr-core`.

use pyo3::prelude::*;

/// Native extension module of the `lppr_dag` package.
#[pymodule]
fn _core(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
