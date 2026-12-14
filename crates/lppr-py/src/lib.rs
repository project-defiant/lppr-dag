//! PyO3 bindings for `lppr-core`.

use dag_core::{
    AnnotationTerm, AnyAnnotation, BaselineData, BaselineModel, BaselineOptions, BaselinePrior,
    DenseAnnotation, Dispersion, Eps0Prior, MeanLink, NoAnnotation,
    SampleSettings as BaselineSampleSettings,
};
use lppr_core::identifiability::identifiability;
use lppr_core::novel::{
    NovelData, NovelError, NovelGradient as CoreGradient, NovelModel as CoreModel, NovelPriors,
    NovelState as CoreState,
};
use lppr_core::sampler::SampleSettings;
use lppr_core::structural::{
    MapSettings, StructuralData, StructuralModel, StructuralParams, StructuralPrior,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Extract a flat vector from either a flat sequence or a nested sequence.
fn extract_flat(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(flat) = obj.extract::<Vec<f64>>() {
        return Ok(flat);
    }
    let rows: Vec<Vec<f64>> = obj.extract()?;
    Ok(rows.into_iter().flatten().collect())
}

fn item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing key '{key}'")))
}

fn optional_flat(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    match dict.get_item(key)? {
        Some(v) => extract_flat(&v),
        None => Ok(Vec::new()),
    }
}

fn data_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<StructuralData> {
    let y = extract_flat(&item(dict, "y")?)?;
    let k: usize = item(dict, "k")?.extract()?;
    let donor: Vec<usize> = item(dict, "donor")?.extract()?;
    let n_donor: usize = item(dict, "n_donor")?.extract()?;
    let pert: Vec<usize> = item(dict, "pert")?.extract()?;
    let n_pert: usize = item(dict, "n_pert")?.extract()?;
    let cell_type: Vec<usize> = item(dict, "cell_type")?.extract()?;
    let n_cell_type: usize = item(dict, "n_cell_type")?.extract()?;
    let covariates = optional_flat(dict, "covariates")?;
    let n_covariate: usize = match dict.get_item("n_covariate")? {
        Some(v) => v.extract()?,
        None => 0,
    };
    let marker_mask: Vec<bool> = item(dict, "marker_mask")?.extract()?;
    StructuralData::new(
        y,
        k,
        donor,
        n_donor,
        pert,
        n_pert,
        cell_type,
        n_cell_type,
        covariates,
        n_covariate,
        marker_mask,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn params_from_dict(dict: &Bound<'_, PyDict>, data: &StructuralData) -> PyResult<StructuralParams> {
    let mu0: Vec<f64> = item(dict, "mu0")?.extract()?;
    let gamma = extract_flat(&item(dict, "gamma")?)?;
    let delta = extract_flat(&item(dict, "delta")?)?;
    let log_tau_d: f64 = item(dict, "log_tau_d")?.extract()?;
    let zeta = optional_flat(dict, "zeta")?;
    let log_alpha0: f64 = item(dict, "log_alpha0")?.extract()?;
    if mu0.len() != data.k {
        return Err(PyValueError::new_err(format!(
            "expected 'mu0' of length {}, got {}",
            data.k,
            mu0.len()
        )));
    }
    if gamma.len() != data.k * data.n_cell_type {
        return Err(PyValueError::new_err(format!(
            "expected 'gamma' with k x n_cell_type = {} entries, got {}",
            data.k * data.n_cell_type,
            gamma.len()
        )));
    }
    if delta.len() != data.n_group() * data.k {
        return Err(PyValueError::new_err(format!(
            "expected 'delta' with n_group x k = {} entries, got {}",
            data.n_group() * data.k,
            delta.len()
        )));
    }
    if zeta.len() != data.n_covariate * data.k {
        return Err(PyValueError::new_err(format!(
            "expected 'zeta' with n_covariate x k = {} entries, got {}",
            data.n_covariate * data.k,
            zeta.len()
        )));
    }
    Ok(StructuralParams {
        mu0,
        gamma,
        delta,
        log_tau_d,
        zeta,
        log_alpha0,
    })
}

fn params_to_dict<'py>(py: Python<'py>, params: &StructuralParams) -> Bound<'py, PyDict> {
    let dict = PyDict::new(py);
    dict.set_item("mu0", params.mu0.clone()).unwrap();
    dict.set_item("gamma", params.gamma.clone()).unwrap();
    dict.set_item("delta", params.delta.clone()).unwrap();
    dict.set_item("log_tau_d", params.log_tau_d).unwrap();
    dict.set_item("zeta", params.zeta.clone()).unwrap();
    dict.set_item("log_alpha0", params.log_alpha0).unwrap();
    dict
}

/// Build the structural prior from an optional dictionary.
///
/// Every hyper-parameter of the structural target is a runtime value.
/// Missing keys keep their default and unknown keys are an error, so a
/// typo cannot silently leave a default in place:
///
/// | key | meaning | default |
/// | --- | --- | --- |
/// | `tau_mu0` | sd of the Normal prior on the programme intercepts `mu0` | 1.0 |
/// | `tau_gamma` | sd of the Normal prior on the marker-masked cell-type effects `gamma` | 0.5 |
/// | `tau_zeta` | sd of the Normal prior on the batch effects `zeta` | 0.5 |
/// | `tau_d_scale` | scale of the half-Normal prior on the donor-heterogeneity scale `tau_d` (`tau_delta`) | 0.5 |
/// | `log_alpha0_mean` | mean of the Normal prior on `log alpha0` | ln 20 |
/// | `log_alpha0_sd` | sd of the Normal prior on `log alpha0` | 1.0 |
fn structural_prior(dict: Option<&Bound<'_, PyDict>>) -> PyResult<StructuralPrior> {
    let mut prior = StructuralPrior::default();
    let Some(dict) = dict else {
        return Ok(prior);
    };
    for (key, value) in dict.iter() {
        let key: String = key.extract()?;
        let value: f64 = value.extract()?;
        match key.as_str() {
            "tau_mu0" => prior.tau_mu0 = value,
            "tau_gamma" => prior.tau_gamma = value,
            "tau_zeta" => prior.tau_zeta = value,
            "tau_d_scale" => prior.tau_d_scale = value,
            "log_alpha0_mean" => prior.log_alpha0_mean = value,
            "log_alpha0_sd" => prior.log_alpha0_sd = value,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown prior hyper-parameter '{other}'"
                )));
            }
        }
    }
    prior
        .validate()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(prior)
}

/// Every structural hyperprior with its default value.
///
/// With `overrides`, the dictionary is validated and the resolved prior is
/// returned: unknown names and values outside their domain raise.
#[pyfunction]
#[pyo3(signature = (overrides=None))]
fn structural_prior_defaults<'py>(
    py: Python<'py>,
    overrides: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let prior = structural_prior(overrides)?;
    let dict = PyDict::new(py);
    dict.set_item("tau_mu0", prior.tau_mu0).unwrap();
    dict.set_item("tau_gamma", prior.tau_gamma).unwrap();
    dict.set_item("tau_zeta", prior.tau_zeta).unwrap();
    dict.set_item("tau_d_scale", prior.tau_d_scale).unwrap();
    dict.set_item("log_alpha0_mean", prior.log_alpha0_mean)
        .unwrap();
    dict.set_item("log_alpha0_sd", prior.log_alpha0_sd).unwrap();
    Ok(dict)
}

/// Number of free parameters of the structural model.
#[pyfunction]
fn param_dim(data: &Bound<'_, PyDict>) -> PyResult<usize> {
    Ok(StructuralModel::new(data_from_dict(data)?).param_dim())
}

/// Identifiability report of the structural design.
#[pyfunction]
fn identifiability_report<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let report = identifiability(&data_from_dict(data)?);
    let out = PyDict::new(py);
    out.set_item("n_cells", report.n_cells)?;
    out.set_item("n_group_observed", report.n_group_observed)?;
    out.set_item("n_cell_type_observed", report.n_cell_type_observed)?;
    out.set_item("n_columns", report.n_columns)?;
    out.set_item("rank", report.rank)?;
    out.set_item("n_components", report.n_components)?;
    out.set_item("null_dim_unanchored", report.null_dim_unanchored)?;
    out.set_item("null_dim_anchored", report.null_dim_anchored)?;
    let components: Vec<(Vec<usize>, Vec<usize>)> = report
        .components
        .iter()
        .map(|c| (c.groups.clone(), c.cell_types.clone()))
        .collect();
    out.set_item("components", components)?;
    Ok(out)
}

/// Joint log density and gradient of the structural model.
///
/// `prior` is the optional structural-prior dictionary documented at
/// [`structural_prior`]; omitted keys keep their default.
#[pyfunction]
#[pyo3(signature = (data, params, prior=None))]
fn logp_grad(
    data: &Bound<'_, PyDict>,
    params: &Bound<'_, PyDict>,
    prior: Option<&Bound<'_, PyDict>>,
) -> PyResult<(f64, Vec<f64>)> {
    let data = data_from_dict(data)?;
    let params = params_from_dict(params, &data)?;
    let model = StructuralModel::new(data).with_prior(structural_prior(prior)?);
    Ok(model.logp_grad(&params))
}

/// Map a parameter dictionary to the unconstrained vector.
#[pyfunction]
fn pack(data: &Bound<'_, PyDict>, params: &Bound<'_, PyDict>) -> PyResult<Vec<f64>> {
    let data = data_from_dict(data)?;
    let params = params_from_dict(params, &data)?;
    StructuralModel::new(data)
        .unconstrain(&params)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Map an unconstrained vector to a parameter dictionary.
#[pyfunction]
fn unpack<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
    vector: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = data_from_dict(data)?;
    let params = StructuralModel::new(data)
        .constrain(&vector)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(params_to_dict(py, &params))
}

/// Maximum a posteriori fit; returns the parameters and the log density.
///
/// `prior` is the optional structural-prior dictionary documented at
/// [`structural_prior`].
#[pyfunction]
#[pyo3(signature = (data, init, steps=2000, learning_rate=0.05, prior=None))]
fn map_fit<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
    init: &Bound<'_, PyDict>,
    steps: usize,
    learning_rate: f64,
    prior: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = data_from_dict(data)?;
    let init = params_from_dict(init, &data)?;
    let model = StructuralModel::new(data).with_prior(structural_prior(prior)?);
    let out = model
        .map_fit(
            &init,
            &MapSettings {
                steps,
                learning_rate,
                ..MapSettings::default()
            },
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dict = params_to_dict(py, &out.params);
    dict.set_item("logp", out.logp)?;
    Ok(dict)
}

/// Draw from the structural posterior with NUTS.
///
/// `prior` is the optional structural-prior dictionary documented at
/// [`structural_prior`].
#[pyfunction]
#[pyo3(signature = (data, init, draws=100, warmup=100, seed=0, target_accept=0.8, prior=None))]
#[allow(clippy::too_many_arguments)]
fn sample<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
    init: &Bound<'_, PyDict>,
    draws: usize,
    warmup: usize,
    seed: u64,
    target_accept: f64,
    prior: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = data_from_dict(data)?;
    let init = params_from_dict(init, &data)?;
    let model = StructuralModel::new(data).with_prior(structural_prior(prior)?);
    let settings = SampleSettings {
        draws,
        warmup,
        seed,
        maxdepth: 8,
        target_accept,
        init: Some(
            model
                .unconstrain(&init)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        ),
    };
    let out = model
        .sample(&settings)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dict = PyDict::new(py);
    let k = model.data().k;
    let n_ct = model.data().n_cell_type;
    let n_delta = model.data().n_group() * k;
    let n_zeta = model.data().n_covariate * k;
    let mut mu0 = Vec::with_capacity(out.draws.len() * k);
    let mut gamma = Vec::with_capacity(out.draws.len() * k * n_ct);
    let mut delta = Vec::with_capacity(out.draws.len() * n_delta);
    let mut log_tau_d = Vec::with_capacity(out.draws.len());
    let mut zeta = Vec::with_capacity(out.draws.len() * n_zeta);
    let mut log_alpha0 = Vec::with_capacity(out.draws.len());
    for d in &out.draws {
        mu0.extend_from_slice(&d.mu0);
        gamma.extend_from_slice(&d.gamma);
        delta.extend_from_slice(&d.delta);
        log_tau_d.push(d.log_tau_d);
        zeta.extend_from_slice(&d.zeta);
        log_alpha0.push(d.log_alpha0);
    }
    dict.set_item("k", k)?;
    dict.set_item("n_cell_type", n_ct)?;
    dict.set_item("n_draws", out.draws.len())?;
    dict.set_item("mu0", mu0)?;
    dict.set_item("gamma", gamma)?;
    dict.set_item("delta", delta)?;
    dict.set_item("log_tau_d", log_tau_d)?;
    dict.set_item("zeta", zeta)?;
    dict.set_item("log_alpha0", log_alpha0)?;
    dict.set_item("divergences", out.divergences)?;
    dict.set_item("step_size", out.step_size)?;
    Ok(dict)
}

/// Draw a parameter set from the structural prior.
///
/// `prior` is the optional structural-prior dictionary documented at
/// [`structural_prior`]; `tau_d` is drawn half-Normal at `tau_d_scale` and
/// `log alpha0` Normal at `log_alpha0_mean` / `log_alpha0_sd`.
#[pyfunction]
#[pyo3(signature = (data, seed, prior=None))]
fn sample_prior<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
    seed: u64,
    prior: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = data_from_dict(data)?;
    let model = StructuralModel::new(data).with_prior(structural_prior(prior)?);
    Ok(params_to_dict(py, &model.sample_prior(seed)))
}

/// Draw usage compositions from the Dirichlet likelihood at `params`.
#[pyfunction]
fn simulate_usage<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
    params: &Bound<'_, PyDict>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let data = data_from_dict(data)?;
    let params = params_from_dict(params, &data)?;
    let model = StructuralModel::new(data);
    let usage = model.simulate_usage(&params, seed);
    let array = Array2::from_shape_vec((model.data().n, model.data().k), usage)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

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
    /// Log of the hierarchical scale of `gamma1`.
    #[pyo3(get, set)]
    pub log_tau_gamma1: f64,
    /// Log of the hierarchical scale of `beta`.
    #[pyo3(get, set)]
    pub log_tau_beta: f64,
}

#[pymethods]
impl NovelState {
    #[new]
    #[pyo3(signature = (a, v, phi, nu0, gamma1, beta, log_tau_gamma1, log_tau_beta))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        a: Vec<f64>,
        v: Vec<f64>,
        phi: f64,
        nu0: Vec<f64>,
        gamma1: Vec<f64>,
        beta: Vec<f64>,
        log_tau_gamma1: f64,
        log_tau_beta: f64,
    ) -> Self {
        Self {
            a,
            v,
            phi,
            nu0,
            gamma1,
            beta,
            log_tau_gamma1,
            log_tau_beta,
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
            log_tau_gamma1: self.log_tau_gamma1,
            log_tau_beta: self.log_tau_beta,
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
    #[pyo3(get)]
    pub log_tau_gamma1: f64,
    #[pyo3(get)]
    pub log_tau_beta: f64,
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
        phi_log_mean, phi_log_sd, nu0_sd, nu0_shift_sd, tau_shape, tau_rate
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
        nu0_sd: f64,
        nu0_shift_sd: f64,
        tau_shape: f64,
        tau_rate: f64,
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
            nu0_sd,
            nu0_shift_sd,
            tau_shape,
            tau_rate,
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
                log_tau_gamma1: grad.log_tau_gamma1,
                log_tau_beta: grad.log_tau_beta,
            },
        ))
    }
}

/// Native extension module of the `lppr_dag` package.
#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(param_dim, module)?)?;
    module.add_function(wrap_pyfunction!(identifiability_report, module)?)?;
    module.add_function(wrap_pyfunction!(logp_grad, module)?)?;
    module.add_function(wrap_pyfunction!(pack, module)?)?;
    module.add_function(wrap_pyfunction!(unpack, module)?)?;
    module.add_function(wrap_pyfunction!(map_fit, module)?)?;
    module.add_function(wrap_pyfunction!(sample, module)?)?;
    module.add_function(wrap_pyfunction!(sample_prior, module)?)?;
    module.add_function(wrap_pyfunction!(simulate_usage, module)?)?;
    module.add_function(wrap_pyfunction!(structural_prior_defaults, module)?)?;
    module.add_class::<NovelState>()?;
    module.add_class::<NovelGradient>()?;
    module.add_class::<NovelModel>()?;
    module.add_class::<PyBaselineModel>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;

    fn to_vec1(array: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
        Ok(array.as_slice()?.to_vec())
    }

    fn to_vec2(array: PyReadonlyArray2<'_, f64>) -> PyResult<(Vec<f64>, usize, usize)> {
        let shape = array.shape();
        Ok((array.as_slice()?.to_vec(), shape[0], shape[1]))
    }

    fn to_labels(array: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
        array
            .as_slice()?
            .iter()
            .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("labels must be >= 0")))
            .collect()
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
        /// Create the baseline programme model.
        ///
        /// Every hyperprior of the target is a runtime keyword with a
        /// documented default:
        ///
        /// | keyword | prior | default |
        /// | --- | --- | --- |
        /// | `alpha0` | Dirichlet concentration of `U` | 1.0 |
        /// | `eps0_pi`, `eps0_spike`, `eps0_slab` | spike-and-slab mixture on `eps0` | 0.1, 0.05, 0.5 |
        /// | `annotation_sd` | sd of the Normal prior on `psi0` (`tau_a`) | 1.0 |
        /// | `mu0_sd`, `gamma_sd`, `zeta_sd`, `phi0_sd` | Normal prior sds of the usage effects | 1.0 |
        /// | `log_phi_mean`, `log_phi_sd` | Normal prior on `log phi` | ln 2, 1.0 |
        /// | `h0_pi`, `h0_spike`, `h0_slab` | Bernoulli prior of the hard `H0` mask | 0.5, 0.01, 0.25 |
        /// | `phi_programme_sd` | prior sd of the per-programme dispersion contrasts | 0.5 |
        ///
        /// `link`, `dispersion`, `fixed_u` and `h0_mask` are geometry options
        /// with `softmax`, `scalar`, `None` and `None` as defaults.
        #[new]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (
        counts, size_factors, donor, cell_type, n_cell_type, k,
        batch=None, annotations=None, annotation_sd=1.0,
        alpha0=1.0, eps0_pi=0.1, eps0_spike=0.05, eps0_slab=0.5,
        eps0_prior="spike-slab", eps0_tau0=0.5, eps0_slab_cap=1.0, eps0_slab_sd=1.0,
        log_phi_mean=std::f64::consts::LN_2, log_phi_sd=1.0,
        mu0_sd=1.0, gamma_sd=1.0, zeta_sd=1.0, phi0_sd=1.0,
        link="softmax", dispersion="scalar", fixed_u=None,
        phi_programme_sd=0.5,
        h0_mask=None, h0_pi=0.5, h0_spike=0.01, h0_slab=0.25,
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
            eps0_prior: &str,
            eps0_tau0: f64,
            eps0_slab_cap: f64,
            eps0_slab_sd: f64,
            log_phi_mean: f64,
            log_phi_sd: f64,
            mu0_sd: f64,
            gamma_sd: f64,
            zeta_sd: f64,
            phi0_sd: f64,
            link: &str,
            dispersion: &str,
            fixed_u: Option<PyReadonlyArray2<'_, f64>>,
            phi_programme_sd: f64,
            h0_mask: Option<Vec<bool>>,
            h0_pi: f64,
            h0_spike: f64,
            h0_slab: f64,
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
                mu0_sd,
                gamma_sd,
                zeta_sd,
                phi0_sd,
                eps0_pi,
                eps0_spike,
                eps0_slab,
                eps0_tau0,
                eps0_slab_cap,
                eps0_slab_sd,
                log_phi_mean,
                log_phi_sd,
                h0_pi,
                h0_spike,
                h0_slab,
            };
            let link = match link {
                "softmax" => MeanLink::Softmax,
                "softplus" => MeanLink::Softplus,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown link '{other}', expected 'softmax' or 'softplus'"
                    )));
                }
            };
            let dispersion = match dispersion {
                "scalar" => Dispersion::Scalar,
                "per-programme" => Dispersion::PerProgramme,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown dispersion '{other}', expected 'scalar' or 'per-programme'"
                    )));
                }
            };
            let eps0_prior = match eps0_prior {
                "spike-slab" => Eps0Prior::SpikeSlab,
                "regularised-horseshoe" => Eps0Prior::RegularisedHorseshoe,
                "marginalised-indicator" => Eps0Prior::MarginalisedIndicator,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown eps0_prior '{other}', expected 'spike-slab', \
                         'regularised-horseshoe' or 'marginalised-indicator'"
                    )));
                }
            };
            let fixed_u = match fixed_u {
                Some(u) => Some(to_vec2(u)?.0),
                None => None,
            };
            let options = BaselineOptions {
                link,
                dispersion,
                fixed_u,
                phi_programme_sd,
                eps0_prior,
            };
            let mut inner = BaselineModel::new_with_options(data, annotation, prior, options)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if let Some(mask) = h0_mask {
                inner = inner
                    .with_h0_mask(mask)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
            Ok(Self { inner })
        }

        /// The `H0` inclusion mask, or `None` for the dense model.
        fn h0_mask(&self) -> Option<Vec<bool>> {
            self.inner.h0_mask().map(<[bool]>::to_vec)
        }

        /// Posterior inclusion probability of every `H0` entry at `h0`.
        fn h0_inclusion_probabilities(&self, h0: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<f64>> {
            let (values, _, _) = to_vec2(h0)?;
            Ok(self.inner.h0_inclusion_probabilities(&values))
        }

        /// Hard-EM update of the `H0` mask from the posterior mean `H0`;
        /// returns the number of entries that changed.
        fn update_h0_mask(&mut self, h0: PyReadonlyArray2<'_, f64>) -> PyResult<usize> {
            let (values, _, _) = to_vec2(h0)?;
            Ok(self.inner.update_h0_mask(&values))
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

        /// Draw the full unconstrained prior vector (auxiliary shrinkage
        /// coordinates included).
        fn sample_prior_unconstrained<'py>(
            &self,
            py: Python<'py>,
            seed: u64,
        ) -> Bound<'py, PyArray1<f64>> {
            self.inner.sample_prior_theta(seed).into_pyarray(py)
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
            let settings = BaselineSampleSettings {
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
            let mut phi_programme = Vec::with_capacity(nd * k);
            for (d, phis) in out.draws.iter().zip(out.phi_programme.iter()) {
                h0.extend_from_slice(&d.h0);
                u.extend_from_slice(&d.u);
                gamma.extend_from_slice(&d.gamma);
                zeta.extend_from_slice(&d.zeta);
                mu0.extend_from_slice(&d.mu0);
                phi0.extend_from_slice(&d.phi0);
                psi0.extend_from_slice(&d.psi0);
                eps0.extend_from_slice(&d.eps0);
                phi.push(d.phi);
                phi_programme.extend_from_slice(phis);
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
            dict.set_item("phi_programme", matrix(py, nd, k, phi_programme)?)?;
            dict.set_item("diverging", out.diverging.into_pyarray(py))?;
            dict.set_item("divergences", out.divergences)?;
            dict.set_item("step_size", out.step_size)?;
            Ok(dict)
        }
    }
    Ok(())
}
