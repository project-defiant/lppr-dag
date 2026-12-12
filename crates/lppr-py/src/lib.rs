//! Python bindings for the LPPR-DAG Rust core.
//!
//! The bindings are intentionally thin: they forward to
//! [`lppr_core::novel::NovelModel`] and convert Rust errors into
//! `ValueError`.  Vectors cross the boundary as Python lists; the numpy
//! wrappers live on the Python side.

use lppr_core::novel::{
    NovelData, NovelError, NovelGradient as CoreGradient, NovelModel as CoreModel, NovelPriors,
    NovelState as CoreState,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn to_py_err(err: NovelError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Latent parameters of the novel-programme model.
#[pyclass]
#[derive(Clone)]
pub struct NovelState {
    /// Raw loading coordinates, `n_novel x n_genes`.
    #[pyo3(get, set)]
    pub a: Vec<f64>,
    /// Usage, `n_cells x n_novel`.
    #[pyo3(get, set)]
    pub v: Vec<f64>,
    /// Negative-binomial dispersion.
    #[pyo3(get, set)]
    pub phi: f64,
    /// Softmax intercept.
    #[pyo3(get, set)]
    pub nu0: Vec<f64>,
    /// Cell-type effects, `n_types x n_novel`.
    #[pyo3(get, set)]
    pub gamma1: Vec<f64>,
    /// Baseline-usage effects, `n_baseline x n_novel`.
    #[pyo3(get, set)]
    pub beta: Vec<f64>,
}

#[pymethods]
impl NovelState {
    #[new]
    #[pyo3(signature = (a, v, phi, nu0, gamma1, beta))]
    fn new(
        a: Vec<f64>,
        v: Vec<f64>,
        phi: f64,
        nu0: Vec<f64>,
        gamma1: Vec<f64>,
        beta: Vec<f64>,
    ) -> Self {
        Self {
            a,
            v,
            phi,
            nu0,
            gamma1,
            beta,
        }
    }
}

impl NovelState {
    fn to_core(&self) -> CoreState {
        CoreState {
            a: self.a.clone(),
            v: self.v.clone(),
            phi: self.phi,
            nu0: self.nu0.clone(),
            gamma1: self.gamma1.clone(),
            beta: self.beta.clone(),
        }
    }
}

/// Gradient of the joint density with respect to [`NovelState`].
#[pyclass]
#[derive(Clone)]
pub struct NovelGradient {
    #[pyo3(get)]
    pub a: Vec<f64>,
    #[pyo3(get)]
    pub v: Vec<f64>,
    #[pyo3(get)]
    pub phi: f64,
    #[pyo3(get)]
    pub nu0: Vec<f64>,
    #[pyo3(get)]
    pub gamma1: Vec<f64>,
    #[pyo3(get)]
    pub beta: Vec<f64>,
}

/// The novel-programme model.
#[pyclass]
pub struct NovelModel {
    inner: CoreModel,
}

#[pymethods]
impl NovelModel {
    #[new]
    #[pyo3(signature = (
        residual, n_genes, size_factor, treated, h0, n_baseline, n_novel, n_types,
        dirichlet_concentration, novelty_pi0, novelty_slab, novelty_kappa,
        phi_log_mean, phi_log_sd
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        residual: Vec<f64>,
        n_genes: usize,
        size_factor: Vec<f64>,
        treated: Vec<bool>,
        h0: Vec<f64>,
        n_baseline: usize,
        n_novel: usize,
        n_types: usize,
        dirichlet_concentration: f64,
        novelty_pi0: f64,
        novelty_slab: f64,
        novelty_kappa: f64,
        phi_log_mean: f64,
        phi_log_sd: f64,
    ) -> PyResult<Self> {
        let data = NovelData {
            residual,
            n_genes,
            size_factor,
            treated,
            h0,
            n_baseline,
        };
        let priors = NovelPriors {
            dirichlet_concentration,
            novelty_pi0,
            novelty_slab,
            novelty_kappa,
            phi_log_mean,
            phi_log_sd,
        };
        let inner = CoreModel::new(data, priors, n_novel, n_types).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_cells(&self) -> usize {
        self.inner.n_cells()
    }

    #[getter]
    fn n_genes(&self) -> usize {
        self.inner.n_genes()
    }

    #[getter]
    fn n_novel(&self) -> usize {
        self.inner.n_novel()
    }

    #[getter]
    fn n_baseline(&self) -> usize {
        self.inner.n_baseline()
    }

    #[getter]
    fn n_types(&self) -> usize {
        self.inner.n_types()
    }

    #[getter]
    fn baseline_rank(&self) -> usize {
        self.inner.baseline_rank()
    }

    fn inclusion_probability(&self, gene: usize) -> f64 {
        self.inner.inclusion_probability(gene)
    }

    fn d_h(&self, a: Vec<f64>, included: Vec<bool>) -> PyResult<Vec<f64>> {
        self.inner.d_h(&a, &included).map_err(to_py_err)
    }

    fn novelty_slab(&self) -> f64 {
        self.inner.novelty_slab()
    }

    fn inclusion_probabilities(&self) -> Vec<f64> {
        (0..self.inner.n_genes())
            .map(|gene| self.inner.inclusion_probability(gene))
            .collect()
    }

    fn dirichlet_mean(
        &self,
        nu0: Vec<f64>,
        gamma1: Vec<f64>,
        beta: Vec<f64>,
        baseline_usage: Vec<f64>,
        cell_type: Vec<usize>,
    ) -> PyResult<Vec<f64>> {
        self.inner
            .dirichlet_mean(&nu0, &gamma1, &beta, &baseline_usage, &cell_type)
            .map_err(to_py_err)
    }

    fn logp(
        &self,
        state: &NovelState,
        cell_type: Vec<usize>,
        baseline_usage: Vec<f64>,
        included: Vec<bool>,
    ) -> PyResult<f64> {
        self.inner
            .logp(&state.to_core(), &cell_type, &baseline_usage, &included)
            .map_err(to_py_err)
    }

    fn logp_grad(
        &self,
        state: &NovelState,
        cell_type: Vec<usize>,
        baseline_usage: Vec<f64>,
        included: Vec<bool>,
    ) -> PyResult<(f64, NovelGradient)> {
        let core_state = state.to_core();
        let mut grad = CoreGradient::zeros(&self.inner);
        let value = self
            .inner
            .logp_grad(
                &core_state,
                &cell_type,
                &baseline_usage,
                &included,
                &mut grad,
            )
            .map_err(to_py_err)?;
        Ok((
            value,
            NovelGradient {
                a: grad.a,
                v: grad.v,
                phi: grad.phi,
                nu0: grad.nu0,
                gamma1: grad.gamma1,
                beta: grad.beta,
            },
        ))
    }
}

/// The `lppr_py` extension module.
#[pymodule]
fn lppr_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NovelState>()?;
    module.add_class::<NovelGradient>()?;
    module.add_class::<NovelModel>()?;
    Ok(())
}
