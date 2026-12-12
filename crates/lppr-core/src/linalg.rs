//! Orthogonal complement of the baseline programme matrix.
//!
//! Novel programmes are constrained to be orthogonal to the baseline
//! programmes, `dH H0^T = 0`.  Rather than imposing that constraint with a
//! penalty, the kernel parameterises `dH = A P` where `P = I - Q Q^T` is the
//! orthogonal projector onto the complement of the row space of `H0` and the
//! rows of `Q` form an orthonormal basis of that row space.  The constraint
//! then holds by construction, and the chain rule for the gradient is just
//! another application of `P`.
//!
//! [`MaskedProjector`] adds the spike of the spike-and-slab: entries that are
//! excluded are identically zero, so the projection is onto
//! `row(H0)^perp` intersected with the coordinate subspace of included genes.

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
    /// The inclusion mask does not have one entry per gene.
    MaskMismatch {
        /// Number of genes.
        expected: usize,
        /// Length of the mask.
        actual: usize,
    },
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
            Self::MaskMismatch { expected, actual } => write!(
                f,
                "the inclusion mask has length {actual} but there are {expected} genes"
            ),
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
        for k in 0..n_programmes {
            let mut candidate = h0[k * n_genes..(k + 1) * n_genes].to_vec();
            let _ = add_orthonormal(&mut q, n_genes, &mut candidate, tolerance);
        }
        let rank = q.len() / n_genes;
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

    /// One basis vector, length `n_genes`.
    #[must_use]
    pub fn vector(&self, index: usize) -> &[f64] {
        &self.q[index * self.n_genes..(index + 1) * self.n_genes]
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
                let basis = self.vector(j);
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
                let basis = self.vector(j);
                let coeff: f64 = row.iter().zip(basis).map(|(x, y)| x * y).sum();
                for (slot, b) in row.iter_mut().zip(basis) {
                    *slot -= coeff * b;
                }
            }
        }
    }
}

/// Orthogonal projector onto `row(H0)^perp` intersected with the coordinate
/// subspace of included genes.
///
/// This is the spike of the spike-and-slab made structural: an excluded entry
/// is identically zero for every raw coordinate, so its prior is a point mass
/// rather than a flat density.
///
/// Writing `Z` for the coordinate mask and `Q` for the row-space basis, the
/// projector is
///
/// ```text
/// P = Z - Z Q^T (Q Z Q^T)^+ Q Z,
/// ```
///
/// which is symmetric and idempotent.  The pseudo-inverse handles the case
/// where the included genes do not cover the full row space of `H0`.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskedProjector {
    n_genes: usize,
    included: Vec<bool>,
    rank: usize,
    q: Vec<f64>,
    eigenvalues: Vec<f64>,
    eigenvectors: Vec<f64>,
    dimension: usize,
}

impl MaskedProjector {
    /// Build the projector for one programme.
    ///
    /// # Errors
    ///
    /// Returns [`BasisError::MaskMismatch`] if `included` does not have one
    /// entry per gene.
    pub fn new(basis: &OrthogonalBasis, included: &[bool]) -> Result<Self, BasisError> {
        if included.len() != basis.n_genes {
            return Err(BasisError::MaskMismatch {
                expected: basis.n_genes,
                actual: included.len(),
            });
        }
        let n_genes = basis.n_genes;
        let rank = basis.rank();
        // H = Q Z Q^T.
        let mut h = vec![0.0; rank * rank];
        for (gene, &keep) in included.iter().enumerate() {
            if !keep {
                continue;
            }
            for p in 0..rank {
                let qp = basis.vector(p)[gene];
                for r in 0..rank {
                    h[p * rank + r] += qp * basis.vector(r)[gene];
                }
            }
        }
        let (eigenvalues, eigenvectors) = symmetric_eigen(h, rank);
        let tolerance = 1e-10 * eigenvalues.iter().cloned().fold(0.0, f64::max).max(1.0);
        let effective_rank = eigenvalues
            .iter()
            .filter(|lambda| **lambda > tolerance)
            .count();
        let n_included = included.iter().filter(|keep| **keep).count();
        Ok(Self {
            n_genes,
            included: included.to_vec(),
            rank,
            q: basis.q.clone(),
            eigenvalues,
            eigenvectors,
            dimension: n_included - effective_rank,
        })
    }

    /// Number of genes.
    #[must_use]
    pub fn n_genes(&self) -> usize {
        self.n_genes
    }

    /// Dimension of the projected space.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Project one row onto the space.
    #[must_use]
    pub fn project(&self, a: &[f64]) -> Vec<f64> {
        assert_eq!(a.len(), self.n_genes);
        let mut out = vec![0.0; self.n_genes];
        for (slot, (&value, &keep)) in out.iter_mut().zip(a.iter().zip(&self.included)) {
            if keep {
                *slot = value;
            }
        }
        if self.rank == 0 {
            return out;
        }
        // c = Q b.
        let mut c = vec![0.0; self.rank];
        for (k, coeff) in c.iter_mut().enumerate() {
            *coeff = dot(&self.q[k * self.n_genes..(k + 1) * self.n_genes], &out);
        }
        // u = H^+ c using the eigen-decomposition.
        let tolerance = 1e-10
            * self
                .eigenvalues
                .iter()
                .cloned()
                .fold(0.0, f64::max)
                .max(1.0);
        let mut u = vec![0.0; self.rank];
        for (eigenvalue, eigenvector) in self
            .eigenvalues
            .iter()
            .zip(self.eigenvectors.chunks(self.rank))
        {
            if *eigenvalue <= tolerance {
                continue;
            }
            let coeff = dot(eigenvector, &c) / eigenvalue;
            for (slot, v) in u.iter_mut().zip(eigenvector) {
                *slot += coeff * v;
            }
        }
        // out -= Z Q^T u.
        for (k, &weight) in u.iter().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let row = &self.q[k * self.n_genes..(k + 1) * self.n_genes];
            for (gene, keep) in self.included.iter().enumerate() {
                if *keep {
                    out[gene] -= weight * row[gene];
                }
            }
        }
        out
    }

    /// Apply the projection to a gradient in place.
    pub fn project_grad(&self, grad: &mut [f64]) {
        let projected = self.project(grad);
        grad.copy_from_slice(&projected);
    }
}

/// Symmetric Jacobi eigen-decomposition.
///
/// Returns the eigenvalues and the eigenvectors as rows of a row-major
/// matrix; `matrix` is not modified.
fn symmetric_eigen(matrix: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix;
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..100 {
        let mut off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    -1.0 / (-theta + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let eigenvalues = (0..n).map(|i| a[i * n + i]).collect();
    // Jacobi accumulates V J, whose columns are the eigenvectors.  The
    // caller wants one eigenvector per row, so transpose on the way out.
    let mut eigenvectors = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            eigenvectors[i * n + j] = v[j * n + i];
        }
    }
    (eigenvalues, eigenvectors)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add_orthonormal(
    rows: &mut Vec<f64>,
    width: usize,
    candidate: &mut [f64],
    tolerance: f64,
) -> bool {
    let original: f64 = candidate.iter().map(|x| x * x).sum::<f64>().sqrt();
    if original == 0.0 {
        return false;
    }
    let n_rows = rows.len().checked_div(width).unwrap_or(0);
    // Two Gram-Schmidt passes keep the basis orthogonal to machine
    // precision even when the input is badly conditioned.
    for _ in 0..2 {
        for j in 0..n_rows {
            let basis = &rows[j * width..(j + 1) * width];
            let coeff: f64 = candidate.iter().zip(basis).map(|(a, b)| a * b).sum();
            for (slot, b) in candidate.iter_mut().zip(basis) {
                *slot -= coeff * b;
            }
        }
    }
    let norm: f64 = candidate.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > tolerance * original {
        for slot in candidate.iter_mut() {
            *slot /= norm;
        }
        rows.extend_from_slice(candidate);
        true
    } else {
        false
    }
}
