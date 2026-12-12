//! PyO3 bindings for `lppr-core`.

use lppr_core::identifiability::identifiability;
use lppr_core::sampler::SampleSettings;
use lppr_core::structural::{MapSettings, StructuralData, StructuralModel, StructuralParams};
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
#[pyfunction]
fn logp_grad(data: &Bound<'_, PyDict>, params: &Bound<'_, PyDict>) -> PyResult<(f64, Vec<f64>)> {
    let data = data_from_dict(data)?;
    let params = params_from_dict(params, &data)?;
    let model = StructuralModel::new(data);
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
#[pyfunction]
#[pyo3(signature = (data, init, steps=2000, learning_rate=0.05))]
fn map_fit<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
    init: &Bound<'_, PyDict>,
    steps: usize,
    learning_rate: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let data = data_from_dict(data)?;
    let init = params_from_dict(init, &data)?;
    let model = StructuralModel::new(data);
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
#[pyfunction]
#[pyo3(signature = (data, init, draws=100, warmup=100, seed=0, target_accept=0.8))]
fn sample<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyDict>,
    init: &Bound<'_, PyDict>,
    draws: usize,
    warmup: usize,
    seed: u64,
    target_accept: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let data = data_from_dict(data)?;
    let init = params_from_dict(init, &data)?;
    let model = StructuralModel::new(data);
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
    Ok(())
}
