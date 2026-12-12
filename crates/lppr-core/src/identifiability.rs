//! Identifiability of the structural effects.
//!
//! For one programme the cell-level linear predictor is
//!
//! ```text
//! eta_i = mu0 + delta[g_i] + gamma[t_i] (+ covariates),
//! ```
//!
//! with `g_i` the donor x perturbation group. The design matrix has an
//! intercept column, one column per observed group and one per observed cell
//! type; a cell is a row with a one in its group and its cell-type column.
//! Its null space is spanned by the intercept gauge (`mu0 += c`,
//! `delta -= c`) plus one `delta`/`gamma` split per connected component of
//! the bipartite group x cell-type graph: inside a component,
//! `delta += c` and `gamma -= c` leave every cell's predictor unchanged.
//!
//! When donors do not contain all cell types the graph splits, so `gamma`
//! and `delta` are only identified up to one shift per component. Marker
//! anchoring fixes `gamma[k, t] = 0` for non-marker pairs; a component that
//! contains at least one non-marker cell type then loses its split. The
//! remaining intercept gauge is harmless for predictions and is resolved by
//! the zero-centred priors.

use crate::structural::StructuralData;

/// One connected component of the observed group x cell-type graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    /// Donor x perturbation groups, `donor * n_pert + pert`, ascending.
    pub groups: Vec<usize>,
    /// Cell types, ascending.
    pub cell_types: Vec<usize>,
}

/// Identifiability report of a structural design.
#[derive(Clone, Debug, PartialEq)]
pub struct IdentifiabilityReport {
    pub n_cells: usize,
    pub n_group_observed: usize,
    pub n_cell_type_observed: usize,
    /// Design columns per programme: intercept + groups + cell types.
    pub n_columns: usize,
    /// Rank of that design, `groups + cell_types - components`.
    pub rank: usize,
    pub n_components: usize,
    pub components: Vec<Component>,
    /// Null-space dimension per programme without anchoring:
    /// `n_components + 1`.
    pub null_dim_unanchored: Vec<usize>,
    /// Null-space dimension per programme with marker anchoring:
    /// `1 +` the components whose cell types are all markers.
    pub null_dim_anchored: Vec<usize>,
}

/// Compute the identifiability report of `data`.
pub fn identifiability(data: &StructuralData) -> IdentifiabilityReport {
    let n_group = data.n_group();
    let n_ct = data.n_cell_type;
    let mut parent: Vec<usize> = (0..n_group + n_ct).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut group_seen = vec![false; n_group];
    let mut ct_seen = vec![false; n_ct];
    for i in 0..data.n {
        let g = data.group(i);
        let t = data.cell_type[i];
        group_seen[g] = true;
        ct_seen[t] = true;
        let a = find(&mut parent, g);
        let b = find(&mut parent, n_group + t);
        if a != b {
            parent[a] = b;
        }
    }
    // Collect the observed nodes per root.
    let mut roots: Vec<usize> = Vec::new();
    let mut components: Vec<Component> = Vec::new();
    for (g, seen) in group_seen.iter().enumerate() {
        if !seen {
            continue;
        }
        let r = find(&mut parent, g);
        match roots.iter().position(|x| *x == r) {
            Some(idx) => components[idx].groups.push(g),
            None => {
                roots.push(r);
                components.push(Component {
                    groups: vec![g],
                    cell_types: Vec::new(),
                });
            }
        }
    }
    for (t, seen) in ct_seen.iter().enumerate() {
        if !seen {
            continue;
        }
        let r = find(&mut parent, n_group + t);
        match roots.iter().position(|x| *x == r) {
            Some(idx) => components[idx].cell_types.push(t),
            None => {
                roots.push(r);
                components.push(Component {
                    groups: Vec::new(),
                    cell_types: vec![t],
                });
            }
        }
    }
    let n_components = components.len();
    let n_group_observed = group_seen.iter().filter(|s| **s).count();
    let n_cell_type_observed = ct_seen.iter().filter(|s| **s).count();
    let n_columns = 1 + n_group_observed + n_cell_type_observed;
    let rank = n_columns - (n_components + 1);
    let null_dim_unanchored = vec![n_components + 1; data.k];
    let null_dim_anchored = (0..data.k)
        .map(|j| {
            1 + components
                .iter()
                .filter(|c| c.cell_types.iter().all(|t| data.is_marker(j, *t)))
                .count()
        })
        .collect();
    IdentifiabilityReport {
        n_cells: data.n,
        n_group_observed,
        n_cell_type_observed,
        n_columns,
        rank,
        n_components,
        components,
        null_dim_unanchored,
        null_dim_anchored,
    }
}
