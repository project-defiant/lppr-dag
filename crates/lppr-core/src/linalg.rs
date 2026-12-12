//! Orthogonal complement of the baseline programme matrix.
//!
//! Novel programmes are constrained to be orthogonal to the baseline
//! programmes, `dH H0^T = 0`.  Rather than imposing that constraint with a
//! penalty, the kernel parameterises `dH = A P` where `P = I - Q Q^T` is the
//! orthogonal projector onto the complement of the row space of `H0` and the
//! rows of `Q` form an orthonormal basis of that row space.  The constraint
//! then holds by construction, and the chain rule for the gradient is just
//! another application of `P`.

use std::fmt;

/// Errors raised when building the orthogonal basis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BasisError {
    /// `h0` does not hold `n_programmes * n_genes` entries.
    DimensionMismatch {
        /// Number of entries implied by the dimensions.
        expected: usize,
        /// Number of entries supplied.
        actual: usize,
    },
    /// A basis of the complement needs at least one gene.
    NoGenes,
}

impl fmt::Display for BasisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, actual } => write!(
                f,
                "H0 dimensions imply {expected} entries but {} were supplied",
                actual
            ),
            Self::NoGenes => write!(f, "the orthogonal basis needs at least one gene"),
        }
    }
}

impl std::error::Error for BasisError {}

/// Orthonormal basis of the row space of `H0`.
///
/// The basis is stored row-wise: `q` holds `rank` orthonormal vectors of
/// length `n_genes` back to back.
#[derive(Debug, Clone, PartialEq)]
pub struct OrthogonalBasis {
    n_genes: usize,
    rank: usize,
    q: Vec<f64>,
}

impl OrthogonalBasis {
    /// Build the basis from `H0` (`n_programmes x n_genes`, row-major).
    ///
    /// Rows are orthogonalised with modified Gram-Schmidt and a second pass
    /// for numerical stability.  A row whose residual norm is below
    /// `tolerance` times its original norm is treated as linearly dependent
    /// and dropped, so a rank-deficient `H0` yields a full-rank basis.
    ///
    /// # Errors
    ///
    /// Returns [`BasisError::DimensionMismatch`] if `h0` has the wrong
    /// length and [`BasisError::NoGenes`] if `n_genes` is zero.
    pub fn from_loadings(
        h0: &[f64],
        n_programmes: usize,
        n_genes: usize,
        tolerance: f64,
    ) -> Result<Self, BasisError> {
        if n_genes == 0 {
            return Err(BasisError::NoGenes);
        }
        let expected = n_programmes * n_genes;
        if h0.len() != expected {
            return Err(BasisError::DimensionMismatch {
                expected,
                actual: h0.len(),
            });
        }
        let mut q: Vec<f64> = Vec::with_capacity(n_programmes * n_genes);
        let mut rank = 0;
        for k in 0..n_programmes {
            let mut v = h0[k * n_genes..(k + 1) * n_genes].to_vec();
            let original = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if original == 0.0 {
                continue;
            }
            // Two Gram-Schmidt passes keep the basis orthogonal to machine
            // precision even when H0 is badly conditioned.
            for _ in 0..2 {
                for j in 0..rank {
                    let basis = &q[j * n_genes..(j + 1) * n_genes];
                    let coeff: f64 = v.iter().zip(basis).map(|(a, b)| a * b).sum();
                    for (slot, b) in v.iter_mut().zip(basis) {
                        *slot -= coeff * b;
                    }
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > tolerance * original {
                for slot in &mut v {
                    *slot /= norm;
                }
                q.extend_from_slice(&v);
                rank += 1;
            }
        }
        Ok(Self { n_genes, rank, q })
    }

    /// Number of genes the basis spans.
    #[must_use]
    pub fn n_genes(&self) -> usize {
        self.n_genes
    }

    /// Rank of `H0`, i.e. the number of basis vectors.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Project `n_rows` rows of `a` onto the orthogonal complement of `H0`.
    ///
    /// `a` is row-major with `n_rows * n_genes` entries; the returned matrix
    /// has the same shape and satisfies `out H0^T = 0`.
    #[must_use]
    pub fn project(&self, a: &[f64], n_rows: usize) -> Vec<f64> {
        assert_eq!(a.len(), n_rows * self.n_genes);
        let mut out = a.to_vec();
        for r in 0..n_rows {
            let row = &mut out[r * self.n_genes..(r + 1) * self.n_genes];
            for j in 0..self.rank {
                let basis = &self.q[j * self.n_genes..(j + 1) * self.n_genes];
                let coeff: f64 = row.iter().zip(basis).map(|(x, y)| x * y).sum();
                for (slot, b) in row.iter_mut().zip(basis) {
                    *slot -= coeff * b;
                }
            }
        }
        out
    }

    /// Apply the projection to a gradient in place.
    ///
    /// If a scalar objective depends on `dH = A P`, then
    /// `dL/dA = (dL/ddH) P`, and `P` is symmetric and idempotent, so the
    /// gradient transformation is the same as the projection itself.
    pub fn project_grad(&self, grad: &mut [f64], n_rows: usize) {
        assert_eq!(grad.len(), n_rows * self.n_genes);
        for r in 0..n_rows {
            let row = &mut grad[r * self.n_genes..(r + 1) * self.n_genes];
            for j in 0..self.rank {
                let basis = &self.q[j * self.n_genes..(j + 1) * self.n_genes];
                let coeff: f64 = row.iter().zip(basis).map(|(x, y)| x * y).sum();
                for (slot, b) in row.iter_mut().zip(basis) {
                    *slot -= coeff * b;
                }
            }
        }
    }
}
