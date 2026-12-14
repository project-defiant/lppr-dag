//! Pluggable annotation term for the baseline loading prior.
//!
//! The loading logits are
//! `log H0[k,g] = phi0_k + sum_a psi0[k,a] A[g,a] + eps0[k,g]` (before the
//! column-softmax normalisation), so the annotation contribution is any
//! object that can add `psi A` to the logits, back-propagate a gradient to
//! `psi`, and supply the prior on `psi`. The dense implementation is used for
//! the synthetic tests and for real gene-set matrices; the empty one switches
//! the annotation term off without changing the model code.

use crate::error::DagError;

/// A pluggable annotation term `A[g,a]` with its prior on `psi[k,a]`.
pub trait AnnotationTerm {
    /// Number of annotation columns `a`.
    fn n_terms(&self) -> usize;
    /// Number of genes the term is aligned to (0 when empty).
    fn n_genes(&self) -> usize;
    /// Add `sum_a psi[k,a] A[g,a]` to `logits` (`n_programmes x n_genes`).
    fn add_to_logits(&self, psi: &[f64], n_programmes: usize, logits: &mut [f64]);
    /// Add `sum_g dlogits[k,g] A[g,a]` to `grad` (`n_programmes x n_terms`).
    fn accumulate_grad(&self, dlogits: &[f64], n_programmes: usize, grad: &mut [f64]);
    /// Prior log density of `psi` (`n_programmes x n_terms`).
    fn log_prior(&self, psi: &[f64]) -> f64;
    /// Add the prior gradient to `grad` (`n_programmes x n_terms`).
    fn grad_prior(&self, psi: &[f64], grad: &mut [f64]);
    /// Prior sd of a `psi` entry, used by prior sampling.
    ///
    /// The default is the unit scale of [`NoAnnotation`]; an annotation with
    /// its own slab scale (such as [`DenseAnnotation`]) overrides it, so a
    /// prior draw and the density it is drawn from agree.
    fn prior_sd(&self) -> f64 {
        1.0
    }
}

/// No annotation: the loading prior is just the intercept and the
/// spike-and-slab residual.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoAnnotation;

impl AnnotationTerm for NoAnnotation {
    fn n_terms(&self) -> usize {
        0
    }
    fn n_genes(&self) -> usize {
        0
    }
    fn add_to_logits(&self, _psi: &[f64], _n_programmes: usize, _logits: &mut [f64]) {}
    fn accumulate_grad(&self, _dlogits: &[f64], _n_programmes: usize, _grad: &mut [f64]) {}
    fn log_prior(&self, _psi: &[f64]) -> f64 {
        0.0
    }
    fn grad_prior(&self, _psi: &[f64], _grad: &mut [f64]) {}
}

/// Either annotation variant, for bindings and configuration-driven models.
#[derive(Clone, Debug, PartialEq)]
pub enum AnyAnnotation {
    /// No annotation term.
    None(NoAnnotation),
    /// Dense gene x term matrix.
    Dense(DenseAnnotation),
}

impl AnnotationTerm for AnyAnnotation {
    fn n_terms(&self) -> usize {
        match self {
            Self::None(a) => a.n_terms(),
            Self::Dense(a) => a.n_terms(),
        }
    }
    fn n_genes(&self) -> usize {
        match self {
            Self::None(a) => a.n_genes(),
            Self::Dense(a) => a.n_genes(),
        }
    }
    fn add_to_logits(&self, psi: &[f64], n_programmes: usize, logits: &mut [f64]) {
        match self {
            Self::None(a) => a.add_to_logits(psi, n_programmes, logits),
            Self::Dense(a) => a.add_to_logits(psi, n_programmes, logits),
        }
    }
    fn accumulate_grad(&self, dlogits: &[f64], n_programmes: usize, grad: &mut [f64]) {
        match self {
            Self::None(a) => a.accumulate_grad(dlogits, n_programmes, grad),
            Self::Dense(a) => a.accumulate_grad(dlogits, n_programmes, grad),
        }
    }
    fn log_prior(&self, psi: &[f64]) -> f64 {
        match self {
            Self::None(a) => a.log_prior(psi),
            Self::Dense(a) => a.log_prior(psi),
        }
    }
    fn grad_prior(&self, psi: &[f64], grad: &mut [f64]) {
        match self {
            Self::None(a) => a.grad_prior(psi, grad),
            Self::Dense(a) => a.grad_prior(psi, grad),
        }
    }
    fn prior_sd(&self) -> f64 {
        match self {
            Self::None(a) => a.prior_sd(),
            Self::Dense(a) => a.prior_sd(),
        }
    }
}

/// Dense gene x term annotation matrix with an independent Normal prior on
/// `psi`.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseAnnotation {
    a: Vec<f64>,
    n_genes: usize,
    n_terms: usize,
    sd: f64,
}

impl DenseAnnotation {
    /// Build a dense annotation term from a gene-major `n_genes x n_terms`
    /// matrix and the prior standard deviation of `psi`.
    pub fn new(a: Vec<f64>, n_genes: usize, n_terms: usize, sd: f64) -> Result<Self, DagError> {
        if n_genes == 0 || n_terms == 0 {
            return Err(DagError::Data(
                "a dense annotation needs at least one gene and one term".to_string(),
            ));
        }
        if a.len() != n_genes * n_terms {
            return Err(DagError::Data(format!(
                "annotation matrix has {} entries, expected {}",
                a.len(),
                n_genes * n_terms
            )));
        }
        if a.iter().any(|v| !v.is_finite()) {
            return Err(DagError::Data(
                "annotation entries must be finite".to_string(),
            ));
        }
        if !(sd.is_finite() && sd > 0.0) {
            return Err(DagError::Data(
                "annotation prior sd must be positive and finite".to_string(),
            ));
        }
        Ok(Self {
            a,
            n_genes,
            n_terms,
            sd,
        })
    }
}

impl AnnotationTerm for DenseAnnotation {
    fn n_terms(&self) -> usize {
        self.n_terms
    }
    fn n_genes(&self) -> usize {
        self.n_genes
    }

    fn add_to_logits(&self, psi: &[f64], n_programmes: usize, logits: &mut [f64]) {
        assert_eq!(psi.len(), n_programmes * self.n_terms);
        assert_eq!(logits.len(), n_programmes * self.n_genes);
        for k in 0..n_programmes {
            for g in 0..self.n_genes {
                let mut acc = 0.0;
                for a in 0..self.n_terms {
                    acc += psi[k * self.n_terms + a] * self.a[g * self.n_terms + a];
                }
                logits[k * self.n_genes + g] += acc;
            }
        }
    }

    fn accumulate_grad(&self, dlogits: &[f64], n_programmes: usize, grad: &mut [f64]) {
        assert_eq!(dlogits.len(), n_programmes * self.n_genes);
        assert_eq!(grad.len(), n_programmes * self.n_terms);
        for k in 0..n_programmes {
            for a in 0..self.n_terms {
                let mut acc = 0.0;
                for g in 0..self.n_genes {
                    acc += dlogits[k * self.n_genes + g] * self.a[g * self.n_terms + a];
                }
                grad[k * self.n_terms + a] += acc;
            }
        }
    }

    fn log_prior(&self, psi: &[f64]) -> f64 {
        assert_eq!(psi.len() % self.n_terms, 0);
        let var = self.sd * self.sd;
        psi.iter()
            .map(|&p| -0.5 * (p * p / var + (2.0 * std::f64::consts::PI * var).ln()))
            .sum()
    }

    fn grad_prior(&self, psi: &[f64], grad: &mut [f64]) {
        assert_eq!(psi.len(), grad.len());
        let var = self.sd * self.sd;
        for (g, &p) in grad.iter_mut().zip(psi) {
            *g += -p / var;
        }
    }

    fn prior_sd(&self) -> f64 {
        self.sd
    }
}
