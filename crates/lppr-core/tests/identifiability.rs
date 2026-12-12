//! Identifiability of donor, cell-type and perturbation effects.

use lppr_core::identifiability::identifiability;
use lppr_core::structural::{StructuralData, StructuralModel, StructuralParams};

/// Two donors with disjoint cell types: donor 0 only cell type 0, donor 1
/// only cell type 1.
fn disconnected() -> StructuralData {
    StructuralData::new(
        vec![0.6, 0.4, 0.3, 0.7, 0.5, 0.5, 0.2, 0.8],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![],
        0,
        vec![true, false, false, true],
    )
    .unwrap()
}

/// Two donors that both contain both cell types: one connected component.
fn connected() -> StructuralData {
    StructuralData::new(
        vec![0.6, 0.4, 0.3, 0.7, 0.5, 0.5, 0.2, 0.8],
        2,
        vec![0, 1, 0, 1],
        2,
        vec![0, 0, 0, 0],
        1,
        vec![0, 0, 1, 1],
        2,
        vec![],
        0,
        vec![true, false, false, true],
    )
    .unwrap()
}

#[test]
fn a_balanced_design_has_one_component() {
    let report = identifiability(&connected());
    assert_eq!(report.n_components, 1);
    assert_eq!(report.components.len(), 1);
    assert_eq!(report.components[0].groups, vec![0, 1]);
    assert_eq!(report.components[0].cell_types, vec![0, 1]);
    // columns = intercept + 2 groups + 2 cell types; null = components + 1.
    assert_eq!(report.n_columns, 5);
    assert_eq!(report.rank, 3);
    assert_eq!(report.null_dim_unanchored, vec![2, 2]);
}

#[test]
fn donor_specific_cell_types_split_the_design() {
    let report = identifiability(&disconnected());
    assert_eq!(report.n_components, 2, "{report:?}");
    // Null space per programme: one split per component plus the intercept.
    assert_eq!(report.null_dim_unanchored, vec![3, 3]);
    // Nothing is anchored away when every cell type in the component is a
    // marker of the programme: programme 0 is a marker of type 0 (component
    // 0) but not of type 1 (component 1).
    assert_eq!(report.null_dim_anchored[0], 2);
    assert_eq!(report.null_dim_anchored[1], 2);
}

#[test]
fn marker_anchoring_removes_the_confounding_within_a_component() {
    // One component, programme 0 is a marker only of cell type 0: the
    // gamma/delta split is identified because gamma[0, 1] is pinned at zero.
    let report = identifiability(&connected());
    assert_eq!(report.null_dim_unanchored, vec![2, 2]);
    assert_eq!(report.null_dim_anchored, vec![1, 1]);
}

#[test]
fn a_fully_marker_component_keeps_its_split() {
    // Both programmes are markers of both cell types: anchoring cannot
    // separate gamma from delta inside the single component.
    let data = StructuralData::new(
        vec![0.6, 0.4, 0.3, 0.7, 0.5, 0.5, 0.2, 0.8],
        2,
        vec![0, 1, 0, 1],
        2,
        vec![0, 0, 0, 0],
        1,
        vec![0, 0, 1, 1],
        2,
        vec![],
        0,
        vec![true, true, true, true],
    )
    .unwrap();
    let report = identifiability(&data);
    assert_eq!(report.n_components, 1);
    assert_eq!(report.null_dim_anchored, vec![2, 2]);
}

#[test]
fn the_likelihood_is_invariant_along_the_confounding_direction() {
    // Without anchoring (every marker pair allowed) the shift is exact.
    let data = StructuralData::new(
        vec![0.6, 0.4, 0.3, 0.7, 0.5, 0.5, 0.2, 0.8],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![0, 0, 1, 1],
        2,
        vec![],
        0,
        vec![true, true, true, true],
    )
    .unwrap();
    let model = StructuralModel::new(data);
    let mut p = StructuralParams::zeros(model.data());
    p.mu0 = vec![0.1, -0.1];
    p.log_alpha0 = 10.0f64.ln();
    let base = model.log_likelihood(&p);
    // Component of donor 1 (group 3), cell type 1: shift delta by +eps and
    // gamma[0, 1] by -eps: eta is unchanged for every cell.
    let eps = 0.5;
    let mut q = p.clone();
    q.delta[3 * model.data().k + 0] += eps;
    q.gamma[0 * model.data().n_cell_type + 1] -= eps;
    let shifted = model.log_likelihood(&q);
    assert!((shifted - base).abs() < 1e-10, "base {base}, shifted {shifted}");
}

#[test]
fn anchoring_breaks_the_confounding_direction() {
    let data = disconnected();
    let model = StructuralModel::new(data);
    let mut p = StructuralParams::zeros(model.data());
    p.mu0 = vec![0.1, -0.1];
    p.log_alpha0 = 10.0f64.ln();
    let base = model.log_likelihood(&p);
    // gamma[0, 1] is a structural zero, so only the delta half of the shift
    // survives and the likelihood must move.
    let eps = 0.5;
    let mut q = p.clone();
    q.delta[3 * model.data().k + 0] += eps;
    let shifted = model.log_likelihood(&q);
    assert!(
        (shifted - base).abs() > 1e-3,
        "base {base}, shifted {shifted}"
    );
}
