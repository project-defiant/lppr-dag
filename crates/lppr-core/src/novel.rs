//! Novel-programme model for perturbed cells.
//!
//! After the baseline stage has learned `H0`, treated cells carry expression
//! that the baseline programmes cannot explain.  The novel stage models the
//! residual counts
//!
//! ```text
//! R[c, g] ~ NegBinomial(s[c] * sum_l V[c, l] dH[l, g], phi),
//! ```
//!
//! with `V[c, :] = 0` for unperturbed cells (a structural zero: they never
//! enter this stage's likelihood) and, for treated cells,
//!
//! ```text
//! V[c, :] ~ Dirichlet(alpha1 * softmax(nu0 + gamma1[t[c], :] + U[c, :] Beta)).
//! nu0 ~ Normal(0, nu0_sd^2) on its sum-zero contrast
//!       x Normal(0, nu0_shift_sd^2) on its mean (the softmax shift gauge),
//! gamma1 | tau_g ~ Normal(0, tau_g^2),  tau_g^2 ~ InverseGamma(tau_shape, tau_rate),
//! beta   | tau_b ~ Normal(0, tau_b^2),  tau_b^2 ~ InverseGamma(tau_shape, tau_rate).
//! ```
//!
//! The regression priors are proper, which makes the joint density
//! normalisable: the softmax shift is a gauge of the likelihood, so without
//! them the density would be flat along it.
//!
//! `dH` is constrained to be orthogonal to `H0`.  Instead of a penalty the
//! kernel works with raw coordinates `A` and returns `dH = A P_z`, where
//! `P_z` projects onto the orthogonal complement of the row space of `H0`
//! (see [`crate::linalg`]) intersected with the coordinate subspace of the
//! entries the spike-and-slab has included.  The orthogonality constraint and
//! the spike both hold by construction, and the gradient chain rule is
//! another application of the same projector.
//!
//! The novelty prior is a spike-and-slab on the entries of `dH`.  The
//! inclusion probability of a gene decreases with its baseline loading, so a
//! gene that already belongs to `H0` is a priori unlikely to appear again in
//! a novel programme:
//!
//! ```text
//! z[l, g] ~ Bernoulli(pi_g),  pi_g = sigmoid(logit(pi0) + kappa * novelty_g)
//! dH[l, g] | z[l, g] = 1 ~ Normal(0, tau^2),   dH[l, g] | z[l, g] = 0 = 0.
//! ```

use std::fmt;

use crate::linalg::{BasisError, MaskedProjector, OrthogonalBasis};
use crate::special::{digamma, lgamma};

/// Errors raised by the novel-programme model.
#[derive(Debug, Clone, PartialEq)]
pub enum NovelError {
    /// A vector does not have the length its dimensions imply.
    DimensionMismatch {
        /// Name of the offending quantity.
        name: &'static str,
        /// Length implied by the dimensions.
        expected: usize,
        /// Length supplied.
        actual: usize,
    },
    /// A hyper-parameter is outside its support.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable description of the violation.
        reason: &'static str,
    },
    /// An unperturbed cell has non-zero novel usage; `V` is a structural zero.
    UntreatedUsage {
        /// Cell index.
        cell: usize,
    },
    /// A treated cell has non-positive usage, which the Dirichlet density
    /// does not allow.
    NonPositiveUsage {
        /// Cell index.
        cell: usize,
        /// Offending value.
        value: f64,
    },
    /// A cell type index is outside `0..n_types`.
    CellTypeOutOfRange {
        /// Cell index.
        cell: usize,
        /// Supplied type index.
        value: usize,
        /// Number of types.
        n_types: usize,
    },
    /// The baseline loading matrix could not be orthogonalised.
    Basis(BasisError),
}

impl fmt::Display for NovelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                name,
                expected,
                actual,
            } => write!(f, "{name} has length {actual}, expected {expected}"),
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter {name}: {reason}")
            }
            Self::UntreatedUsage { cell } => {
                write!(f, "cell {cell} is unperturbed but has non-zero novel usage")
            }
            Self::NonPositiveUsage { cell, value } => {
                write!(f, "cell {cell} has non-positive novel usage {value}")
            }
            Self::CellTypeOutOfRange {
                cell,
                value,
                n_types,
            } => write!(
                f,
                "cell {cell} has type {value}, but only {n_types} types exist"
            ),
            Self::Basis(err) => write!(f, "baseline basis: {err}"),
        }
    }
}

impl std::error::Error for NovelError {}

impl From<BasisError> for NovelError {
    fn from(err: BasisError) -> Self {
        Self::Basis(err)
    }
}

/// Observed data of the novel-programme stage.
#[derive(Debug, Clone, PartialEq)]
pub struct NovelData {
    /// Residual counts, `n_cells x n_genes`, row-major.
    pub residual: Vec<f64>,
    /// Number of genes.
    pub n_genes: usize,
    /// Size factors, one per cell.
    pub size_factor: Vec<f64>,
    /// Whether each cell was perturbed.
    pub treated: Vec<bool>,
    /// Baseline programme loadings, `n_baseline x n_genes`, row-major.
    pub h0: Vec<f64>,
    /// Number of baseline programmes.
    pub n_baseline: usize,
}

/// Priors and hyper-parameters of the novel-programme model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovelPriors {
    /// Dirichlet concentration scale `alpha1`.
    pub dirichlet_concentration: f64,
    /// Prior inclusion probability of a gene with no baseline loading.
    pub novelty_pi0: f64,
    /// Slab scale `tau` of the novelty prior.
    pub novelty_slab: f64,
    /// Strength with which baseline loading lowers inclusion.
    pub novelty_kappa: f64,
    /// Mean of `log(phi)` under its log-normal prior.
    pub phi_log_mean: f64,
    /// Standard deviation of `log(phi)`.
    pub phi_log_sd: f64,
    /// Scale of the sum-zero Normal prior on the identified (contrast) part
    /// of `nu0`.
    pub nu0_sd: f64,
    /// Scale of the Normal prior on the softmax shift coordinate of `nu0`.
    ///
    /// The shift `eta -> eta + c` is an exact gauge of the softmax; the
    /// contrast prior above is flat along it, so this broad proper prior on
    /// the mean makes the joint density normalisable without a hard
    /// constraint.
    pub nu0_shift_sd: f64,
    /// Shape of the inverse-gamma prior on the hierarchical variances.
    pub tau_shape: f64,
    /// Rate of the inverse-gamma prior on the hierarchical variances.
    pub tau_rate: f64,
}

/// Latent parameters of the novel-programme model.
#[derive(Debug, Clone, PartialEq)]
pub struct NovelState {
    /// Raw loading coordinates `A`, `n_novel x n_genes`, row-major.
    pub a: Vec<f64>,
    /// Novel usage `V`, `n_cells x n_novel`, row-major.
    pub v: Vec<f64>,
    /// Negative-binomial dispersion `phi`.
    pub phi: f64,
    /// Softmax intercept `nu0`, length `n_novel`.
    pub nu0: Vec<f64>,
    /// Cell-type effects `gamma1`, `n_types x n_novel`, row-major.
    pub gamma1: Vec<f64>,
    /// Baseline-usage effects `Beta`, `n_baseline x n_novel`, row-major.
    pub beta: Vec<f64>,
    /// Log of the hierarchical scale of `gamma1`.
    pub log_tau_gamma1: f64,
    /// Log of the hierarchical scale of `beta`.
    pub log_tau_beta: f64,
}

/// Gradient of the joint density with respect to [`NovelState`].
#[derive(Debug, Clone, PartialEq)]
pub struct NovelGradient {
    /// Gradient with respect to the raw coordinates `A`.
    pub a: Vec<f64>,
    /// Gradient with respect to `V`.
    pub v: Vec<f64>,
    /// Gradient with respect to `phi`.
    pub phi: f64,
    /// Gradient with respect to `nu0`.
    pub nu0: Vec<f64>,
    /// Gradient with respect to `gamma1`.
    pub gamma1: Vec<f64>,
    /// Gradient with respect to `beta`.
    pub beta: Vec<f64>,
    /// Gradient with respect to `log_tau_gamma1`.
    pub log_tau_gamma1: f64,
    /// Gradient with respect to `log_tau_beta`.
    pub log_tau_beta: f64,
}

impl NovelGradient {
    /// Allocate a zero gradient matching `model`.
    #[must_use]
    pub fn zeros(model: &NovelModel) -> Self {
        Self {
            a: vec![0.0; model.n_novel * model.n_genes],
            v: vec![0.0; model.n_cells * model.n_novel],
            phi: 0.0,
            nu0: vec![0.0; model.n_novel],
            gamma1: vec![0.0; model.n_types * model.n_novel],
            beta: vec![0.0; model.n_baseline * model.n_novel],
            log_tau_gamma1: 0.0,
            log_tau_beta: 0.0,
        }
    }
}

/// Additive components of the joint log density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogpParts {
    /// Negative-binomial likelihood of the residual counts.
    pub likelihood: f64,
    /// Dirichlet prior on the usage rows.
    pub dirichlet: f64,
    /// Novelty spike-and-slab prior on the novel loadings.
    pub novelty: f64,
    /// Log-normal prior on the dispersion.
    pub phi: f64,
    /// Priors on the usage-regression block `(nu0, gamma1, beta)` and on
    /// their hierarchical scales.
    pub regression: f64,
}

/// The novel-programme model: data, priors and the fixed baseline basis.
#[derive(Debug, Clone, PartialEq)]
pub struct NovelModel {
    n_cells: usize,
    n_genes: usize,
    n_novel: usize,
    n_baseline: usize,
    n_types: usize,
    residual: Vec<f64>,
    size_factor: Vec<f64>,
    treated: Vec<bool>,
    basis: OrthogonalBasis,
    priors: NovelPriors,
    gene_novelty: Vec<f64>,
}

impl NovelModel {
    /// Build the model and validate every dimension and hyper-parameter.
    ///
    /// # Errors
    ///
    /// Returns a [`NovelError`] for length mismatches, non-positive size
    /// factors, priors outside their support, or a baseline matrix that
    /// cannot be orthogonalised.
    pub fn new(
        data: NovelData,
        priors: NovelPriors,
        n_novel: usize,
        n_types: usize,
    ) -> Result<Self, NovelError> {
        let n_cells = data.size_factor.len();
        let n_genes = data.n_genes;
        if n_genes == 0 {
            return Err(NovelError::InvalidParameter {
                name: "n_genes",
                reason: "must be positive",
            });
        }
        if n_novel == 0 || n_types == 0 {
            return Err(NovelError::InvalidParameter {
                name: if n_novel == 0 { "n_novel" } else { "n_types" },
                reason: "must be positive",
            });
        }
        check_len("residual", data.residual.len(), n_cells * n_genes)?;
        check_len("treated", data.treated.len(), n_cells)?;
        check_len("h0", data.h0.len(), data.n_baseline * n_genes)?;
        for &s in &data.size_factor {
            if !s.is_finite() || s <= 0.0 {
                return Err(NovelError::InvalidParameter {
                    name: "size_factor",
                    reason: "must be finite and positive",
                });
            }
        }
        if data.residual.iter().any(|r| !r.is_finite() || *r < 0.0) {
            return Err(NovelError::InvalidParameter {
                name: "residual",
                reason: "must be finite and non-negative",
            });
        }
        if data.h0.iter().any(|h| !h.is_finite()) {
            return Err(NovelError::InvalidParameter {
                name: "h0",
                reason: "must be finite",
            });
        }
        if !priors.dirichlet_concentration.is_finite() || priors.dirichlet_concentration <= 0.0 {
            return Err(NovelError::InvalidParameter {
                name: "dirichlet_concentration",
                reason: "must be finite and positive",
            });
        }
        if !priors.novelty_pi0.is_finite()
            || !(0.0 < priors.novelty_pi0 && priors.novelty_pi0 < 1.0)
        {
            return Err(NovelError::InvalidParameter {
                name: "novelty_pi0",
                reason: "must be strictly between 0 and 1",
            });
        }
        if !priors.novelty_slab.is_finite() || priors.novelty_slab <= 0.0 {
            return Err(NovelError::InvalidParameter {
                name: "novelty_slab",
                reason: "must be finite and positive",
            });
        }
        if !priors.novelty_kappa.is_finite() || priors.novelty_kappa < 0.0 {
            return Err(NovelError::InvalidParameter {
                name: "novelty_kappa",
                reason: "must be finite and non-negative",
            });
        }
        if !priors.phi_log_sd.is_finite() || priors.phi_log_sd <= 0.0 {
            return Err(NovelError::InvalidParameter {
                name: "phi_log_sd",
                reason: "must be finite and positive",
            });
        }
        for (name, value) in [
            ("nu0_sd", priors.nu0_sd),
            ("nu0_shift_sd", priors.nu0_shift_sd),
            ("tau_shape", priors.tau_shape),
            ("tau_rate", priors.tau_rate),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(NovelError::InvalidParameter {
                    name,
                    reason: "must be finite and positive",
                });
            }
        }
        let basis = OrthogonalBasis::from_loadings(&data.h0, data.n_baseline, n_genes, 1e-10)?;
        let mut column_norm = vec![0.0; n_genes];
        for k in 0..data.n_baseline {
            for (g, slot) in column_norm.iter_mut().enumerate() {
                let h = data.h0[k * n_genes + g];
                *slot += h * h;
            }
        }
        for value in &mut column_norm {
            *value = value.sqrt();
        }
        let max = column_norm.iter().cloned().fold(0.0, f64::max);
        let gene_novelty = if max > 0.0 {
            column_norm.iter().map(|h| 1.0 - h / max).collect()
        } else {
            vec![1.0; n_genes]
        };
        Ok(Self {
            n_cells,
            n_genes,
            n_novel,
            n_baseline: data.n_baseline,
            n_types,
            residual: data.residual,
            size_factor: data.size_factor,
            treated: data.treated,
            basis,
            priors,
            gene_novelty,
        })
    }

    /// Number of cells.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Number of genes.
    #[must_use]
    pub fn n_genes(&self) -> usize {
        self.n_genes
    }

    /// Number of novel programmes.
    #[must_use]
    pub fn n_novel(&self) -> usize {
        self.n_novel
    }

    /// Number of baseline programmes.
    #[must_use]
    pub fn n_baseline(&self) -> usize {
        self.n_baseline
    }

    /// Number of cell types.
    #[must_use]
    pub fn n_types(&self) -> usize {
        self.n_types
    }

    /// Rank of `H0`, i.e. the codimension removed by the constraint.
    #[must_use]
    pub fn baseline_rank(&self) -> usize {
        self.basis.rank()
    }

    /// Slab scale `tau` of the novelty prior.
    #[must_use]
    pub fn novelty_slab(&self) -> f64 {
        self.priors.novelty_slab
    }

    /// Prior inclusion probability of programme entries on `gene`.
    ///
    /// Genes that already load on `H0` get a lower probability, by
    /// `sigmoid(logit(pi0) + kappa * novelty_g)` with `novelty_g` in `[0, 1]`.
    #[must_use]
    pub fn inclusion_probability(&self, gene: usize) -> f64 {
        let logit = self.priors.novelty_pi0.ln() - (1.0 - self.priors.novelty_pi0).ln();
        let x = logit + self.priors.novelty_kappa * self.gene_novelty[gene];
        1.0 / (1.0 + (-x).exp())
    }

    /// Novel loadings `dH = A P_z`, `n_novel x n_genes`, row-major.
    ///
    /// `included` is the `n_novel x n_genes` spike-and-slab mask.  Excluded
    /// entries are identically zero: the projection is onto the orthogonal
    /// complement of `H0` intersected with the coordinate subspace of
    /// included genes, so the spike is a point mass rather than a flat
    /// density.
    ///
    /// # Errors
    ///
    /// Returns [`NovelError::DimensionMismatch`] if `a` or `included` has
    /// the wrong length.
    pub fn d_h(&self, a: &[f64], included: &[bool]) -> Result<Vec<f64>, NovelError> {
        check_len("a", a.len(), self.n_novel * self.n_genes)?;
        check_len("included", included.len(), self.n_novel * self.n_genes)?;
        let projectors = self.projectors(included)?;
        Ok(self.project_loadings(a, &projectors))
    }

    fn projectors(&self, included: &[bool]) -> Result<Vec<MaskedProjector>, NovelError> {
        (0..self.n_novel)
            .map(|l| {
                MaskedProjector::new(
                    &self.basis,
                    &included[l * self.n_genes..(l + 1) * self.n_genes],
                )
                .map_err(NovelError::Basis)
            })
            .collect()
    }

    fn project_loadings(&self, a: &[f64], projectors: &[MaskedProjector]) -> Vec<f64> {
        let mut out = vec![0.0; a.len()];
        for (l, projector) in projectors.iter().enumerate() {
            let row = projector.project(&a[l * self.n_genes..(l + 1) * self.n_genes]);
            out[l * self.n_genes..(l + 1) * self.n_genes].copy_from_slice(&row);
        }
        out
    }

    /// Dirichlet mean `softmax(nu0 + gamma1[t] + U Beta)`, `n_cells x n_novel`.
    ///
    /// # Errors
    ///
    /// Returns a [`NovelError`] for length mismatches or an out-of-range cell
    /// type.
    pub fn dirichlet_mean(
        &self,
        nu0: &[f64],
        gamma1: &[f64],
        beta: &[f64],
        baseline_usage: &[f64],
        cell_type: &[usize],
    ) -> Result<Vec<f64>, NovelError> {
        self.check_hyperparameters(nu0, gamma1, beta, baseline_usage, cell_type)?;
        let mut mean = vec![0.0; self.n_cells * self.n_novel];
        let mut eta = vec![0.0; self.n_novel];
        for c in 0..self.n_cells {
            for l in 0..self.n_novel {
                let mut value = nu0[l] + gamma1[cell_type[c] * self.n_novel + l];
                for k in 0..self.n_baseline {
                    value += baseline_usage[c * self.n_baseline + k] * beta[k * self.n_novel + l];
                }
                eta[l] = value;
            }
            softmax_into(
                &mut eta,
                &mut mean[c * self.n_novel..(c + 1) * self.n_novel],
            );
        }
        Ok(mean)
    }

    /// Joint log density of the model.
    ///
    /// `included` holds the `n_novel x n_genes` spike-and-slab indicators,
    /// row-major.
    ///
    /// # Errors
    ///
    /// Returns a [`NovelError`] if the state or inputs are inconsistent.
    pub fn logp(
        &self,
        state: &NovelState,
        cell_type: &[usize],
        baseline_usage: &[f64],
        included: &[bool],
    ) -> Result<f64, NovelError> {
        let parts = self.logp_parts(state, cell_type, baseline_usage, included)?;
        Ok(parts.likelihood + parts.dirichlet + parts.novelty + parts.phi + parts.regression)
    }

    /// Additive components of the joint log density.
    ///
    /// # Errors
    ///
    /// Returns a [`NovelError`] if the state or inputs are inconsistent.
    pub fn logp_parts(
        &self,
        state: &NovelState,
        cell_type: &[usize],
        baseline_usage: &[f64],
        included: &[bool],
    ) -> Result<LogpParts, NovelError> {
        self.check_state(state, cell_type, baseline_usage, included)?;
        let dh = self.d_h(&state.a, included)?;
        Ok(LogpParts {
            likelihood: self.likelihood(&dh, &state.v, state.phi),
            dirichlet: self.dirichlet(state, cell_type, baseline_usage)?,
            novelty: self.novelty(&dh, included),
            phi: self.phi_prior(state.phi),
            regression: self.regression_prior(state),
        })
    }

    /// Joint log density and its gradient.
    ///
    /// The gradient is written into `grad`, whose buffers must match the
    /// model dimensions (use [`NovelGradient::zeros`]).
    ///
    /// # Errors
    ///
    /// Returns a [`NovelError`] if the state, inputs or gradient buffers are
    /// inconsistent.
    pub fn logp_grad(
        &self,
        state: &NovelState,
        cell_type: &[usize],
        baseline_usage: &[f64],
        included: &[bool],
        grad: &mut NovelGradient,
    ) -> Result<f64, NovelError> {
        self.check_state(state, cell_type, baseline_usage, included)?;
        check_len("grad.a", grad.a.len(), self.n_novel * self.n_genes)?;
        check_len("grad.v", grad.v.len(), self.n_cells * self.n_novel)?;
        check_len("grad.nu0", grad.nu0.len(), self.n_novel)?;
        check_len(
            "grad.gamma1",
            grad.gamma1.len(),
            self.n_types * self.n_novel,
        )?;
        check_len("grad.beta", grad.beta.len(), self.n_baseline * self.n_novel)?;

        let projectors = self.projectors(included)?;
        let dh = self.project_loadings(&state.a, &projectors);
        let mut grad_dh = vec![0.0; dh.len()];

        // A negative-binomial mean must be positive.  If the loadings push
        // it to zero or below where a count was observed, the density is
        // zero; the gradient is reported as zero there because the density
        // is not differentiable at the boundary.
        let feasible = (0..self.n_cells).all(|c| {
            !self.treated[c]
                || (0..self.n_genes).all(|g| {
                    let mut mu = 0.0;
                    for l in 0..self.n_novel {
                        mu += state.v[c * self.n_novel + l] * dh[l * self.n_genes + g];
                    }
                    mu *= self.size_factor[c];
                    let r = self.residual[c * self.n_genes + g];
                    mu > 0.0 || (mu == 0.0 && r == 0.0)
                })
        });
        if !feasible {
            grad.a.fill(0.0);
            grad.v.fill(0.0);
            grad.phi = 0.0;
            grad.nu0.fill(0.0);
            grad.gamma1.fill(0.0);
            grad.beta.fill(0.0);
            grad.log_tau_gamma1 = 0.0;
            grad.log_tau_beta = 0.0;
            return Ok(f64::NEG_INFINITY);
        }

        // Negative-binomial likelihood.
        let mut likelihood = 0.0;
        let mut grad_phi = 0.0;
        let phi = state.phi;
        for c in 0..self.n_cells {
            if !self.treated[c] {
                continue;
            }
            for g in 0..self.n_genes {
                let r = self.residual[c * self.n_genes + g];
                let mut mu = 0.0;
                for l in 0..self.n_novel {
                    mu += state.v[c * self.n_novel + l] * dh[l * self.n_genes + g];
                }
                mu *= self.size_factor[c];
                if mu == 0.0 {
                    if r > 0.0 {
                        likelihood = f64::NEG_INFINITY;
                    }
                    continue;
                }
                likelihood += lgamma(r + phi) - lgamma(phi) - lgamma(r + 1.0)
                    + phi * (phi / (phi + mu)).ln()
                    + r * (mu / (phi + mu)).ln();
                let grad_mu = phi * (r - mu) / (mu * (phi + mu));
                for l in 0..self.n_novel {
                    grad_dh[l * self.n_genes + g] +=
                        grad_mu * self.size_factor[c] * state.v[c * self.n_novel + l];
                    grad.v[c * self.n_novel + l] +=
                        grad_mu * self.size_factor[c] * dh[l * self.n_genes + g];
                }
                grad_phi += digamma(r + phi) - digamma(phi) + (phi / (phi + mu)).ln() + 1.0
                    - (phi + r) / (phi + mu);
            }
        }

        // Dirichlet prior on V, with its gradient flowing into the softmax
        // linear predictor.
        let mean = self.dirichlet_mean(
            &state.nu0,
            &state.gamma1,
            &state.beta,
            baseline_usage,
            cell_type,
        )?;
        let mut grad_eta = vec![0.0; self.n_novel];
        let mut grad_a_dirichlet = vec![0.0; self.n_novel];
        let alpha1 = self.priors.dirichlet_concentration;
        let mut dirichlet = 0.0;
        for c in 0..self.n_cells {
            if !self.treated[c] {
                continue;
            }
            let m = &mean[c * self.n_novel..(c + 1) * self.n_novel];
            let a: Vec<f64> = m.iter().map(|x| alpha1 * x).collect();
            let sum_a: f64 = a.iter().sum();
            dirichlet += lgamma(sum_a) - a.iter().map(|x| lgamma(*x)).sum::<f64>();
            for l in 0..self.n_novel {
                let v = state.v[c * self.n_novel + l];
                dirichlet += (a[l] - 1.0) * v.ln();
                grad.v[c * self.n_novel + l] += (a[l] - 1.0) / v;
                grad_a_dirichlet[l] = digamma(sum_a) - digamma(a[l]) + v.ln();
            }
            let weighted: f64 = (0..self.n_novel).map(|l| m[l] * grad_a_dirichlet[l]).sum();
            for l in 0..self.n_novel {
                grad_eta[l] = alpha1 * m[l] * (grad_a_dirichlet[l] - weighted);
                grad.nu0[l] += grad_eta[l];
                grad.gamma1[cell_type[c] * self.n_novel + l] += grad_eta[l];
                for k in 0..self.n_baseline {
                    grad.beta[k * self.n_novel + l] +=
                        baseline_usage[c * self.n_baseline + k] * grad_eta[l];
                }
            }
        }

        // Novelty spike-and-slab on dH.
        let mut novelty = 0.0;
        let tau2 = self.priors.novelty_slab * self.priors.novelty_slab;
        let log_norm = -0.5 * (2.0 * std::f64::consts::PI * tau2).ln();
        for l in 0..self.n_novel {
            for g in 0..self.n_genes {
                let pi = self.inclusion_probability(g);
                let i = l * self.n_genes + g;
                if included[i] {
                    novelty += pi.ln() + log_norm - 0.5 * dh[i] * dh[i] / tau2;
                    grad_dh[i] -= dh[i] / tau2;
                } else {
                    novelty += (1.0 - pi).ln();
                }
            }
        }

        // Log-normal prior on phi.
        let log_phi = phi.ln();
        let z = (log_phi - self.priors.phi_log_mean) / self.priors.phi_log_sd;
        let phi_prior = -log_phi
            - (self.priors.phi_log_sd * (2.0 * std::f64::consts::PI).sqrt()).ln()
            - 0.5 * z * z;
        grad_phi += -1.0 / phi - z / (self.priors.phi_log_sd * phi);

        // Priors on the usage-regression block.  The softmax shift
        // `eta -> eta + c` is a gauge, so `nu0` is split into its sum-zero
        // contrast (scale `nu0_sd`) and its mean (scale `nu0_shift_sd`);
        // `gamma1` and `beta` are hierarchical Normals with sampled scales.
        let regression = self.regression_prior(state);
        self.regression_grad(state, &mut grad.nu0, &mut grad.gamma1, &mut grad.beta);
        let shape = self.priors.tau_shape;
        let rate = self.priors.tau_rate;
        let variance_gamma1 = (2.0 * state.log_tau_gamma1).exp();
        let variance_beta = (2.0 * state.log_tau_beta).exp();
        let sum_gamma1_sq: f64 = state.gamma1.iter().map(|x| x * x).sum();
        let sum_beta_sq: f64 = state.beta.iter().map(|x| x * x).sum();
        grad.log_tau_gamma1 = sum_gamma1_sq / variance_gamma1 - state.gamma1.len() as f64
            + 2.0 * rate / variance_gamma1
            - 2.0 * shape;
        grad.log_tau_beta = sum_beta_sq / variance_beta - state.beta.len() as f64
            + 2.0 * rate / variance_beta
            - 2.0 * shape;

        // dH = A P_z, so dL/dA = (dL/ddH) P_z, row by row.
        grad.a.copy_from_slice(&grad_dh);
        for (l, projector) in projectors.iter().enumerate() {
            projector.project_grad(&mut grad.a[l * self.n_genes..(l + 1) * self.n_genes]);
        }
        grad.phi = grad_phi;

        Ok(likelihood + dirichlet + novelty + phi_prior + regression)
    }

    fn check_hyperparameters(
        &self,
        nu0: &[f64],
        gamma1: &[f64],
        beta: &[f64],
        baseline_usage: &[f64],
        cell_type: &[usize],
    ) -> Result<(), NovelError> {
        check_len("nu0", nu0.len(), self.n_novel)?;
        check_len("gamma1", gamma1.len(), self.n_types * self.n_novel)?;
        check_len("beta", beta.len(), self.n_baseline * self.n_novel)?;
        check_len(
            "baseline_usage",
            baseline_usage.len(),
            self.n_cells * self.n_baseline,
        )?;
        check_len("cell_type", cell_type.len(), self.n_cells)?;
        for (c, &t) in cell_type.iter().enumerate() {
            if t >= self.n_types {
                return Err(NovelError::CellTypeOutOfRange {
                    cell: c,
                    value: t,
                    n_types: self.n_types,
                });
            }
        }
        Ok(())
    }

    fn check_state(
        &self,
        state: &NovelState,
        cell_type: &[usize],
        baseline_usage: &[f64],
        included: &[bool],
    ) -> Result<(), NovelError> {
        check_len("a", state.a.len(), self.n_novel * self.n_genes)?;
        check_len("v", state.v.len(), self.n_cells * self.n_novel)?;
        check_len("included", included.len(), self.n_novel * self.n_genes)?;
        self.check_hyperparameters(
            &state.nu0,
            &state.gamma1,
            &state.beta,
            baseline_usage,
            cell_type,
        )?;
        if !state.phi.is_finite() || state.phi <= 0.0 {
            return Err(NovelError::InvalidParameter {
                name: "phi",
                reason: "must be finite and positive",
            });
        }
        if !state.log_tau_gamma1.is_finite() || !state.log_tau_beta.is_finite() {
            return Err(NovelError::InvalidParameter {
                name: "log_tau",
                reason: "must be finite",
            });
        }
        for c in 0..self.n_cells {
            for l in 0..self.n_novel {
                let value = state.v[c * self.n_novel + l];
                if self.treated[c] {
                    if !value.is_finite() || value <= 0.0 {
                        return Err(NovelError::NonPositiveUsage { cell: c, value });
                    }
                } else if value != 0.0 {
                    return Err(NovelError::UntreatedUsage { cell: c });
                }
            }
        }
        Ok(())
    }

    fn likelihood(&self, dh: &[f64], v: &[f64], phi: f64) -> f64 {
        let mut total = 0.0;
        for c in 0..self.n_cells {
            if !self.treated[c] {
                continue;
            }
            for g in 0..self.n_genes {
                let r = self.residual[c * self.n_genes + g];
                let mut mu = 0.0;
                for l in 0..self.n_novel {
                    mu += v[c * self.n_novel + l] * dh[l * self.n_genes + g];
                }
                mu *= self.size_factor[c];
                if mu < 0.0 || (mu == 0.0 && r > 0.0) {
                    return f64::NEG_INFINITY;
                }
                if mu == 0.0 {
                    continue;
                }
                total += lgamma(r + phi) - lgamma(phi) - lgamma(r + 1.0)
                    + phi * (phi / (phi + mu)).ln()
                    + r * (mu / (phi + mu)).ln();
            }
        }
        total
    }

    fn dirichlet(
        &self,
        state: &NovelState,
        cell_type: &[usize],
        baseline_usage: &[f64],
    ) -> Result<f64, NovelError> {
        let mean = self.dirichlet_mean(
            &state.nu0,
            &state.gamma1,
            &state.beta,
            baseline_usage,
            cell_type,
        )?;
        let alpha1 = self.priors.dirichlet_concentration;
        let mut total = 0.0;
        for c in 0..self.n_cells {
            if !self.treated[c] {
                continue;
            }
            let a: Vec<f64> = mean[c * self.n_novel..(c + 1) * self.n_novel]
                .iter()
                .map(|x| alpha1 * x)
                .collect();
            let sum_a: f64 = a.iter().sum();
            total += lgamma(sum_a) - a.iter().map(|x| lgamma(*x)).sum::<f64>();
            for (l, &a_l) in a.iter().enumerate() {
                total += (a_l - 1.0) * state.v[c * self.n_novel + l].ln();
            }
        }
        Ok(total)
    }

    fn novelty(&self, dh: &[f64], included: &[bool]) -> f64 {
        let tau2 = self.priors.novelty_slab * self.priors.novelty_slab;
        let log_norm = -0.5 * (2.0 * std::f64::consts::PI * tau2).ln();
        let mut total = 0.0;
        for l in 0..self.n_novel {
            for g in 0..self.n_genes {
                let pi = self.inclusion_probability(g);
                let i = l * self.n_genes + g;
                if included[i] {
                    total += pi.ln() + log_norm - 0.5 * dh[i] * dh[i] / tau2;
                } else {
                    total += (1.0 - pi).ln();
                }
            }
        }
        total
    }

    fn phi_prior(&self, phi: f64) -> f64 {
        let z = (phi.ln() - self.priors.phi_log_mean) / self.priors.phi_log_sd;
        -phi.ln()
            - (self.priors.phi_log_sd * (2.0 * std::f64::consts::PI).sqrt()).ln()
            - 0.5 * z * z
    }

    /// Log prior density of the usage regression and its hierarchical scales.
    ///
    /// `nu0` is split into its sum-zero contrast and its mean: the contrast
    /// is the identified part and the mean is the softmax shift gauge.  Both
    /// get proper Normals, so the density is normalisable on all of `R^L`
    /// even though the likelihood only sees the contrast.  `gamma1` and
    /// `beta` are hierarchical Normals, `theta | tau ~ Normal(0, tau^2)`,
    /// with `tau^2 ~ InverseGamma(tau_shape, tau_rate)` sampled through
    /// `log tau` (the Jacobian is included).  The conjugate inverse-gamma,
    /// rather than the half-Normal of the structural stage, keeps the joint
    /// MAP finite: a half-Normal leaves `tau^{1-n} -> infinity` as
    /// `tau -> 0` when all `n` coefficients are zero.
    fn regression_prior(&self, state: &NovelState) -> f64 {
        const LOG_2PI: f64 = 1.837_877_066_409_345_3;
        let l = self.n_novel as f64;
        let mean_nu0 = state.nu0.iter().sum::<f64>() / l;
        let contrast: f64 = state.nu0.iter().map(|x| (x - mean_nu0).powi(2)).sum();
        let nu0_var = self.priors.nu0_sd.powi(2);
        let shift_var = self.priors.nu0_shift_sd.powi(2);
        let mut total = -0.5 * contrast / nu0_var
            - 0.5 * mean_nu0 * mean_nu0 / shift_var
            - 0.5 * (l - 1.0) * (LOG_2PI + nu0_var.ln())
            - 0.5 * (LOG_2PI + shift_var.ln());
        let shape = self.priors.tau_shape;
        let rate = self.priors.tau_rate;
        for (values, log_tau) in [
            (&state.gamma1, state.log_tau_gamma1),
            (&state.beta, state.log_tau_beta),
        ] {
            let variance = (2.0 * log_tau).exp();
            let n = values.len() as f64;
            let sum_sq: f64 = values.iter().map(|x| x * x).sum();
            total += -0.5 * sum_sq / variance
                - 0.5 * n * (LOG_2PI + variance.ln())
                - shape * variance.ln()
                - rate / variance
                + std::f64::consts::LN_2
                + shape * rate.ln()
                - lgamma(shape);
        }
        total
    }

    /// Add the gradient of [`Self::regression_prior`] to the regression
    /// blocks.  The `log tau` coordinates are handled by the caller.
    fn regression_grad(
        &self,
        state: &NovelState,
        grad_nu0: &mut [f64],
        grad_gamma1: &mut [f64],
        grad_beta: &mut [f64],
    ) {
        let l = self.n_novel as f64;
        let mean_nu0 = state.nu0.iter().sum::<f64>() / l;
        let nu0_var = self.priors.nu0_sd.powi(2);
        let shift_var = self.priors.nu0_shift_sd.powi(2);
        for (slot, value) in grad_nu0.iter_mut().zip(&state.nu0) {
            *slot += -(value - mean_nu0) / nu0_var - mean_nu0 / (l * shift_var);
        }
        let tau_gamma1 = state.log_tau_gamma1.exp();
        for (slot, value) in grad_gamma1.iter_mut().zip(&state.gamma1) {
            *slot += -value / (tau_gamma1 * tau_gamma1);
        }
        let tau_beta = state.log_tau_beta.exp();
        for (slot, value) in grad_beta.iter_mut().zip(&state.beta) {
            *slot += -value / (tau_beta * tau_beta);
        }
    }
}

fn check_len(name: &'static str, actual: usize, expected: usize) -> Result<(), NovelError> {
    if actual == expected {
        Ok(())
    } else {
        Err(NovelError::DimensionMismatch {
            name,
            expected,
            actual,
        })
    }
}

fn softmax_into(eta: &mut [f64], out: &mut [f64]) {
    let max = eta.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for value in eta.iter_mut() {
        *value = (*value - max).exp();
        total += *value;
    }
    for (slot, value) in out.iter_mut().zip(eta.iter()) {
        *slot = value / total;
    }
}
