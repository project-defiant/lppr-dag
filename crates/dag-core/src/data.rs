//! Control-cell data for the baseline programme model.
//!
//! Counts are UMI counts `n_cells x n_genes` row-major; the model consumes a
//! dense matrix because the baseline stage is run on a selected gene panel.

use crate::error::DagError;

/// Control cells with the covariates the baseline model needs.
///
/// All labels are dense integers in `0..n_*`; the batch design is a dense
/// `n_cells x n_batch` matrix whose columns are expected to be centred (the
/// preparation script centres them).
#[derive(Clone, Debug, PartialEq)]
pub struct BaselineData {
    n_cells: usize,
    n_genes: usize,
    n_programmes: usize,
    counts: Vec<f64>,
    size_factors: Vec<f64>,
    donor: Vec<usize>,
    n_donor: usize,
    cell_type: Vec<usize>,
    n_cell_type: usize,
    batch: Vec<f64>,
    n_batch: usize,
}

impl BaselineData {
    /// Build and validate a control-cell data set.
    ///
    /// Requirements:
    /// - `n_cells >= 1`, `n_genes >= 1`, `n_programmes >= 1`;
    /// - `counts` is `n_cells x n_genes`, finite and non-negative;
    /// - `size_factors` has `n_cells` entries, all finite and positive;
    /// - `donor` / `cell_type` have `n_cells` entries in `0..n_donor` /
    ///   `0..n_cell_type` with `n_donor >= 1`, `n_cell_type >= 1`;
    /// - `batch` is `n_cells x n_batch`, finite, with `n_batch >= 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        counts: Vec<f64>,
        size_factors: Vec<f64>,
        donor: Vec<usize>,
        n_donor: usize,
        cell_type: Vec<usize>,
        n_cell_type: usize,
        batch: Vec<f64>,
        n_batch: usize,
        n_cells: usize,
        n_genes: usize,
        n_programmes: usize,
    ) -> Result<Self, DagError> {
        if n_cells == 0 || n_genes == 0 || n_programmes == 0 {
            return Err(DagError::Data(
                "n_cells, n_genes and n_programmes must be positive".to_string(),
            ));
        }
        if counts.len() != n_cells * n_genes {
            return Err(DagError::Data(format!(
                "counts has {} entries, expected {} (n_cells x n_genes)",
                counts.len(),
                n_cells * n_genes
            )));
        }
        if counts.iter().any(|&y| !y.is_finite() || y < 0.0) {
            return Err(DagError::Data(
                "counts must be finite and non-negative".to_string(),
            ));
        }
        if size_factors.len() != n_cells {
            return Err(DagError::Data(format!(
                "size factors has {} entries, expected {n_cells}",
                size_factors.len()
            )));
        }
        if size_factors.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(DagError::Data(
                "size factors must be finite and positive".to_string(),
            ));
        }
        if n_donor == 0 || donor.len() != n_cells || donor.iter().any(|&d| d >= n_donor) {
            return Err(DagError::Data(
                "donor labels must have one entry per cell and lie in 0..n_donor".to_string(),
            ));
        }
        if n_cell_type == 0
            || cell_type.len() != n_cells
            || cell_type.iter().any(|&t| t >= n_cell_type)
        {
            return Err(DagError::Data(
                "cell type labels must have one entry per cell and lie in 0..n_cell_type"
                    .to_string(),
            ));
        }
        if batch.len() != n_cells * n_batch {
            return Err(DagError::Data(format!(
                "batch has {} entries, expected {} (n_cells x n_batch)",
                batch.len(),
                n_cells * n_batch
            )));
        }
        if batch.iter().any(|b| !b.is_finite()) {
            return Err(DagError::Data("batch entries must be finite".to_string()));
        }
        Ok(Self {
            n_cells,
            n_genes,
            n_programmes,
            counts,
            size_factors,
            donor,
            n_donor,
            cell_type,
            n_cell_type,
            batch,
            n_batch,
        })
    }

    pub fn n_cells(&self) -> usize {
        self.n_cells
    }
    pub fn n_genes(&self) -> usize {
        self.n_genes
    }
    pub fn n_programmes(&self) -> usize {
        self.n_programmes
    }
    pub fn n_donor(&self) -> usize {
        self.n_donor
    }
    pub fn n_cell_type(&self) -> usize {
        self.n_cell_type
    }
    pub fn n_batch(&self) -> usize {
        self.n_batch
    }

    /// Count of cell `c`, gene `g`.
    pub fn count(&self, c: usize, g: usize) -> f64 {
        self.counts[c * self.n_genes + g]
    }

    /// Counts slice, row-major `n_cells x n_genes`.
    pub fn counts(&self) -> &[f64] {
        &self.counts
    }

    /// Size factor (sequencing-depth offset) of cell `c`.
    pub fn size_factor(&self, c: usize) -> f64 {
        self.size_factors[c]
    }

    pub fn size_factors(&self) -> &[f64] {
        &self.size_factors
    }

    pub fn donor(&self, c: usize) -> usize {
        self.donor[c]
    }

    pub fn donor_labels(&self) -> &[usize] {
        &self.donor
    }

    pub fn cell_type(&self, c: usize) -> usize {
        self.cell_type[c]
    }

    pub fn cell_type_labels(&self) -> &[usize] {
        &self.cell_type
    }

    /// Batch covariate of cell `c`, column `b`.
    pub fn batch(&self, c: usize, b: usize) -> f64 {
        self.batch[c * self.n_batch + b]
    }

    pub fn batch_design(&self) -> &[f64] {
        &self.batch
    }
}
