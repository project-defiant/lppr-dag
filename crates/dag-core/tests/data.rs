//! Validation of the baseline control-cell data container.

use dag_core::BaselineData;

fn small() -> BaselineData {
    // 3 cells, 2 genes, 2 programmes, 2 donors, 2 cell types, 1 batch column.
    BaselineData::new(
        vec![1.0, 0.0, 0.0, 2.0, 3.0, 1.0],
        vec![1.0, 2.0, 0.5],
        vec![0, 1, 0],
        2,
        vec![0, 1, 0],
        2,
        vec![0.5, -0.5, 0.5],
        1,
        3,
        2,
        2,
    )
    .expect("valid data")
}

#[test]
fn exposes_dimensions_and_indexing() {
    let data = small();
    assert_eq!(data.n_cells(), 3);
    assert_eq!(data.n_genes(), 2);
    assert_eq!(data.n_programmes(), 2);
    assert_eq!(data.n_donor(), 2);
    assert_eq!(data.n_cell_type(), 2);
    assert_eq!(data.n_batch(), 1);
    assert_eq!(data.count(0, 0), 1.0);
    assert_eq!(data.count(1, 1), 2.0);
    assert_eq!(data.count(2, 0), 3.0);
    assert_eq!(data.size_factor(1), 2.0);
    assert_eq!(data.donor(2), 0);
    assert_eq!(data.cell_type(1), 1);
    assert_eq!(data.batch(2, 0), 0.5);
}

#[test]
fn rejects_negative_counts() {
    let err = BaselineData::new(
        vec![1.0, -1.0],
        vec![1.0],
        vec![0],
        1,
        vec![0],
        1,
        vec![],
        0,
        1,
        2,
        1,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("count"));
}

#[test]
fn rejects_non_positive_size_factor() {
    let err = BaselineData::new(
        vec![1.0],
        vec![0.0],
        vec![0],
        1,
        vec![0],
        1,
        vec![],
        0,
        1,
        1,
        1,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("size factor"));
}

#[test]
fn rejects_out_of_range_labels() {
    let err = BaselineData::new(
        vec![1.0],
        vec![1.0],
        vec![3],
        1,
        vec![0],
        1,
        vec![],
        0,
        1,
        1,
        1,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("donor"));
}

#[test]
fn rejects_wrong_buffer_lengths() {
    let err = BaselineData::new(
        vec![1.0],
        vec![1.0],
        vec![0],
        1,
        vec![0],
        1,
        vec![0.0],
        2,
        1,
        1,
        1,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("batch"));
}
