//! PyO3 bindings for the LPPR-DAG baseline programme model.
//!
//! The extension module is built with `maturin` and imported as
//! `lppr_dag._core`. It is intentionally excluded from the Rust unit-test
//! workspace (`cargo test --workspace --exclude lppr-py`) because it needs a
//! Python interpreter; its behaviour is covered by `uv run pytest`.

use dag_core::{
    AnnotationTerm, AnyAnnotation, BaselineData, BaselineModel, BaselinePrior, DenseAnnotation,
    NoAnnotation, SampleSettings,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn to_vec1(array: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    Ok(array.as_slice()?.to_vec())
}

fn to_vec2(array: PyReadonlyArray2<'_, f64>) -> PyResult<(Vec<f64>, usize, usize)> {
    let shape = array.shape();
    Ok((array.as_slice()?.to_vec(), shape[0], shape[1]))
}

fn to_labels(array: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    Ok(array
        .as_slice()?
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("labels must be >= 0")))
        .collect::<PyResult<Vec<usize>>>()?)
}

fn matrix<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    values: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let array = Array2::from_shape_vec((rows, cols), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// The baseline programme model, exposed to Python.
#[pyclass(name = "BaselineModel")]
pub struct PyBaselineModel {
    inner: BaselineModel<AnyAnnotation>,
}

#[pymethods]
impl PyBaselineModel {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        counts, size_factors, donor, cell_type, n_cell_type, k,
        batch=None, annotations=None, annotation_sd=1.0,
        alpha0=1.0, eps0_pi=0.1, eps0_spike=0.05, eps0_slab=0.5,
        log_phi_mean=std::f64::consts::LN_2, log_phi_sd=1.0,
    ))]
    fn new(
        counts: PyReadonlyArray2<'_, f64>,
        size_factors: PyReadonlyArray1<'_, f64>,
        donor: PyReadonlyArray1<'_, i64>,
        cell_type: PyReadonlyArray1<'_, i64>,
        n_cell_type: usize,
        k: usize,
        batch: Option<PyReadonlyArray2<'_, f64>>,
        annotations: Option<PyReadonlyArray2<'_, f64>>,
        annotation_sd: f64,
        alpha0: f64,
        eps0_pi: f64,
        eps0_spike: f64,
        eps0_slab: f64,
        log_phi_mean: f64,
        log_phi_sd: f64,
    ) -> PyResult<Self> {
        let (counts, n_cells, n_genes) = to_vec2(counts)?;
        let size_factors = to_vec1(size_factors)?;
        let donor = to_labels(donor)?;
        let cell_type = to_labels(cell_type)?;
        let n_donor = donor.iter().copied().max().map_or(0, |d| d + 1);
        let (batch, n_batch) = match batch {
            Some(b) => {
                let (values, _, cols) = to_vec2(b)?;
                (values, cols)
            }
            None => (Vec::new(), 0),
        };
        let data = BaselineData::new(
            counts,
            size_factors,
            donor,
            n_donor,
            cell_type,
            n_cell_type,
            batch,
            n_batch,
            n_cells,
            n_genes,
            k,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let annotation = match annotations {
            Some(a) => {
                let (values, genes, terms) = to_vec2(a)?;
                AnyAnnotation::Dense(
                    DenseAnnotation::new(values, genes, terms, annotation_sd)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                )
            }
            None => AnyAnnotation::None(NoAnnotation),
        };
        let prior = BaselinePrior {
            alpha0,
            eps0_pi,
            eps0_spike,
            eps0_slab,
            log_phi_mean,
            log_phi_sd,
            ..BaselinePrior::default()
        };
        let inner = BaselineModel::new(data, annotation, prior)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Dimension of the unconstrained parameter vector.
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Unnormalised log posterior at `theta`.
    fn logp(&self, theta: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let theta = to_vec1(theta)?;
        self.inner
            .logp(&theta)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Gradient of the unnormalised log posterior at `theta`.
    fn grad<'py>(
        &self,
        py: Python<'py>,
        theta: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let theta = to_vec1(theta)?;
        let grad = self
            .inner
            .grad(&theta)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(grad.into_pyarray(py))
    }

    /// Log posterior and gradient in one call.
    fn logp_and_grad<'py>(
        &self,
        py: Python<'py>,
        theta: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let theta = to_vec1(theta)?;
        let (lp, grad) = self
            .inner
            .logp_and_grad(&theta)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((lp, grad.into_pyarray(py)))
    }

    /// A deterministic starting point with a non-zero gradient everywhere.
    fn init<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.init().into_pyarray(py)
    }

    /// Map unconstrained coordinates to the constrained parameters.
    fn constrain<'py>(
        &self,
        py: Python<'py>,
        theta: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let theta = to_vec1(theta)?;
        let params = self
            .inner
            .constrain(&theta)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = PyDict::new(py);
        let k = self.inner.data().n_programmes();
        let g = self.inner.data().n_genes();
        let n = self.inner.data().n_cells();
        let t = self.inner.data().n_cell_type();
        let b = self.inner.data().n_batch();
        let a = self.inner.annotation().n_terms();
        out.set_item("h0", matrix(py, k, g, params.h0)?)?;
        out.set_item("u", matrix(py, n, k, params.u)?)?;
        out.set_item("gamma", matrix(py, k, t, params.gamma)?)?;
        out.set_item("zeta", matrix(py, k, b, params.zeta)?)?;
        out.set_item("mu0", params.mu0.into_pyarray(py))?;
        out.set_item("phi0", params.phi0.into_pyarray(py))?;
        out.set_item("psi0", matrix(py, k, a, params.psi0)?)?;
        out.set_item("eps0", matrix(py, k, g, params.eps0)?)?;
        out.set_item("phi", params.phi)?;
        Ok(out)
    }

    /// Draw a parameter set from the prior.
    fn sample_prior<'py>(&self, py: Python<'py>, seed: u64) -> PyResult<Bound<'py, PyDict>> {
        let params = self.inner.sample_prior(seed);
        let out = PyDict::new(py);
        let k = self.inner.data().n_programmes();
        let g = self.inner.data().n_genes();
        let n = self.inner.data().n_cells();
        let t = self.inner.data().n_cell_type();
        let b = self.inner.data().n_batch();
        let a = self.inner.annotation().n_terms();
        out.set_item("h0", matrix(py, k, g, params.h0)?)?;
        out.set_item("u", matrix(py, n, k, params.u)?)?;
        out.set_item("gamma", matrix(py, k, t, params.gamma)?)?;
        out.set_item("zeta", matrix(py, k, b, params.zeta)?)?;
        out.set_item("mu0", params.mu0.into_pyarray(py))?;
        out.set_item("phi0", params.phi0.into_pyarray(py))?;
        out.set_item("psi0", matrix(py, k, a, params.psi0)?)?;
        out.set_item("eps0", matrix(py, k, g, params.eps0)?)?;
        out.set_item("phi", params.phi)?;
        Ok(out)
    }

    /// Likelihood mean `s * U H0` (`n_cells x n_genes`).
    fn predictive_mean<'py>(
        &self,
        py: Python<'py>,
        theta: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let theta = to_vec1(theta)?;
        let params = self
            .inner
            .constrain(&theta)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mean = self.inner.predictive_mean(&params);
        matrix(
            py,
            self.inner.data().n_cells(),
            self.inner.data().n_genes(),
            mean,
        )
    }

    /// Simulate a count matrix at `theta`.
    fn simulate_counts<'py>(
        &self,
        py: Python<'py>,
        theta: PyReadonlyArray1<'_, f64>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let theta = to_vec1(theta)?;
        let params = self
            .inner
            .constrain(&theta)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let counts = self.inner.simulate_counts(&params, seed);
        matrix(
            py,
            self.inner.data().n_cells(),
            self.inner.data().n_genes(),
            counts,
        )
    }

    /// Run NUTS and return the posterior draws in the constrained space.
    #[pyo3(signature = (draws=500, warmup=500, seed=0, maxdepth=8, target_accept=0.8))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        draws: usize,
        warmup: usize,
        seed: u64,
        maxdepth: u64,
        target_accept: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let settings = SampleSettings {
            draws,
            warmup,
            seed,
            maxdepth,
            target_accept,
        };
        let out = self
            .inner
            .sample(&settings)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let k = self.inner.data().n_programmes();
        let g = self.inner.data().n_genes();
        let n = self.inner.data().n_cells();
        let t = self.inner.data().n_cell_type();
        let b = self.inner.data().n_batch();
        let a = self.inner.annotation().n_terms();
        let nd = out.draws.len();
        let dict = PyDict::new(py);
        let mut h0 = Vec::with_capacity(nd * k * g);
        let mut u = Vec::with_capacity(nd * n * k);
        let mut gamma = Vec::with_capacity(nd * k * t);
        let mut zeta = Vec::with_capacity(nd * k * b);
        let mut mu0 = Vec::with_capacity(nd * k);
        let mut phi0 = Vec::with_capacity(nd * k);
        let mut psi0 = Vec::with_capacity(nd * k * a);
        let mut eps0 = Vec::with_capacity(nd * k * g);
        let mut phi = Vec::with_capacity(nd);
        for d in &out.draws {
            h0.extend_from_slice(&d.h0);
            u.extend_from_slice(&d.u);
            gamma.extend_from_slice(&d.gamma);
            zeta.extend_from_slice(&d.zeta);
            mu0.extend_from_slice(&d.mu0);
            phi0.extend_from_slice(&d.phi0);
            psi0.extend_from_slice(&d.psi0);
            eps0.extend_from_slice(&d.eps0);
            phi.push(d.phi);
        }
        dict.set_item("h0", matrix(py, nd, k * g, h0)?)?;
        dict.set_item("u", matrix(py, nd, n * k, u)?)?;
        dict.set_item("gamma", matrix(py, nd, k * t, gamma)?)?;
        dict.set_item("zeta", matrix(py, nd, k * b, zeta)?)?;
        dict.set_item("mu0", matrix(py, nd, k, mu0)?)?;
        dict.set_item("phi0", matrix(py, nd, k, phi0)?)?;
        dict.set_item("psi0", matrix(py, nd, k * a, psi0)?)?;
        dict.set_item("eps0", matrix(py, nd, k * g, eps0)?)?;
        dict.set_item("phi", phi.into_pyarray(py))?;
        dict.set_item("diverging", out.diverging.into_pyarray(py))?;
        dict.set_item("divergences", out.divergences)?;
        dict.set_item("step_size", out.step_size)?;
        Ok(dict)
    }
}

/// The `lppr_dag._core` extension module.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBaselineModel>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
