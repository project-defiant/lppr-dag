"""Tests of the comparator-benchmark helpers (split, pseudobulk, metrics)."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.comparator import (
    Split,
    calibration_bins,
    condition_samples,
    coverage,
    evaluate_prediction,
    group_mean,
    library_normalise,
    log1p_normalise,
    pearson,
    r2,
    rmse,
    sign_agreement,
    spearman,
    stratified_split,
)


def test_stratified_split_is_deterministic_and_disjoint():
    labels = np.repeat(["a", "b", "c"], [50, 30, 20])
    first = stratified_split(labels, fraction=0.3, seed=0)
    second = stratified_split(labels, fraction=0.3, seed=0)
    assert isinstance(first, Split)
    assert np.array_equal(first.fit, second.fit)
    assert np.array_equal(first.evaluate, second.evaluate)
    assert not np.any(first.fit & first.evaluate)
    assert first.fit.sum() + first.evaluate.sum() == labels.size


def test_stratified_split_keeps_every_stratum_represented():
    labels = np.array(["a"] * 10 + ["b"] * 2 + ["c"] * 5)
    split = stratified_split(labels, fraction=0.3, seed=1)
    for label in np.unique(labels):
        assert split.evaluate[labels == label].any()
        assert split.fit[labels == label].any()


def test_stratified_split_changes_with_seed():
    labels = np.repeat(["a", "b"], 100)
    first = stratified_split(labels, fraction=0.3, seed=0)
    second = stratified_split(labels, fraction=0.3, seed=1)
    assert not np.array_equal(first.evaluate, second.evaluate)


def test_stratified_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stratified_split(np.array(["a", "b"]), fraction=1.5)


def test_group_mean_returns_levels_and_means():
    x = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]])
    groups = np.array(["a", "a", "b"])
    means, levels = group_mean(x, groups)
    assert levels.tolist() == ["a", "b"]
    np.testing.assert_allclose(means, [[2.0, 3.0], [10.0, 20.0]])


def test_library_normalisation_and_log1p():
    counts = np.array([[1.0, 1.0], [2.0, 6.0]])
    normalised = library_normalise(counts, target=1e4)
    np.testing.assert_allclose(normalised.sum(axis=1), [1e4, 1e4])
    np.testing.assert_allclose(log1p_normalise(counts), np.log1p(normalised))


def test_metrics_have_known_values():
    observed = np.array([1.0, 2.0, 3.0])
    assert rmse(observed, observed) == 0.0
    assert pearson(observed, observed) == pytest.approx(1.0)
    assert spearman(observed, observed) == pytest.approx(1.0)
    assert r2(observed, observed) == pytest.approx(1.0)
    assert rmse(observed + 1.0, observed) == pytest.approx(1.0)
    assert np.isnan(pearson(observed, np.zeros(3)))


def test_sign_agreement_ignores_entries_below_tolerance():
    predicted = np.array([1.0, -1.0, 5.0])
    observed = np.array([1.0, 0.4, 1e-9])
    # Every non-zero observed entry counts by default: [+, -, +] -> 2/3.
    assert sign_agreement(predicted, observed) == pytest.approx(2 / 3)
    # Above the tolerance only the first entry carries a direction.
    assert sign_agreement(predicted, observed, tolerance=0.5) == pytest.approx(1.0)


def test_coverage_counts_inside_interval():
    observed = np.array([0.0, 1.0, 2.0, 5.0])
    lower = np.array([-1.0, 0.5, 1.5, 0.0])
    upper = np.array([1.0, 1.5, 2.5, 1.0])
    assert coverage(observed, lower, upper) == pytest.approx(0.75)


def test_calibration_bins_partitions_by_width():
    observed = np.array([0.0, 0.0, 0.0, 0.0])
    lower = np.array([-1.0, -2.0, -3.0, -10.0])
    upper = np.array([1.0, 2.0, 3.0, 10.0])
    rows = calibration_bins(observed, lower, upper, n_bins=2)
    assert len(rows) == 2
    assert rows[0]["n"] == 2 and rows[1]["n"] == 2
    assert rows[0]["mean_width"] < rows[1]["mean_width"]
    assert all(row["coverage"] == 1.0 for row in rows)


def test_evaluate_prediction_shift_metrics_use_the_reference():
    rng = np.random.default_rng(0)
    observed = rng.normal(size=50)
    predicted = observed + 0.1 * rng.normal(size=50)
    reference = rng.normal(size=50)
    record = evaluate_prediction(predicted, observed, reference)
    predicted_shift = predicted - reference
    observed_shift = observed - reference
    assert record["rmse"] == pytest.approx(rmse(predicted, observed))
    assert record["corr"] == pytest.approx(pearson(predicted, observed))
    assert record["shift_rmse"] == pytest.approx(rmse(predicted_shift, observed_shift))
    assert record["shift_corr"] == pytest.approx(pearson(predicted_shift, observed_shift))
    # With a non-constant reference the shift view differs from the
    # composition view.
    assert record["shift_corr"] != pytest.approx(record["corr"])


def test_evaluate_prediction_reports_calibration_when_intervals_are_given():
    observed = np.array([1.0, 2.0, 3.0])
    predicted = observed.copy()
    reference = np.zeros(3)
    record = evaluate_prediction(
        predicted,
        observed,
        reference,
        lower=observed - 0.5,
        upper=observed + 0.5,
    )
    assert record["coverage"] == 1.0
    assert record["mean_width"] == pytest.approx(1.0)
    assert record["calibration"][0]["coverage"] == 1.0


def test_evaluate_prediction_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        evaluate_prediction(np.zeros(3), np.zeros(4), np.zeros(3))


def test_condition_samples_never_pool_conditions():
    donor = np.array([0, 0, 0, 0, 1, 1])
    cell_type = np.array([2, 2, 2, 2, 3, 3])
    condition = np.array([0, 1, 0, 1, 0, 1])
    labels, is_control = condition_samples(donor, cell_type, condition)
    # Four distinct samples: the same donor x cell type under two conditions
    # must not share a label, because D-SPIN reads if_control per sample.
    assert len(np.unique(labels)) == 4
    for label in np.unique(labels):
        assert np.unique(condition[labels == label]).size == 1
        assert is_control[str(label)] == (condition[labels == label][0] == 0)


def test_condition_samples_control_flag_is_per_sample():
    donor = np.array([0, 0, 0, 0])
    cell_type = np.array([1, 1, 1, 1])
    condition = np.array([0, 0, 1, 1])
    labels, is_control = condition_samples(donor, cell_type, condition)
    assert is_control["0:1:0"] is True
    assert is_control["0:1:1"] is False
    # The pooled label would have made a per-sample annotation read the
    # first cell only, which is exactly the bug this helper prevents.
    assert labels[0] != labels[-1]


def test_condition_samples_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        condition_samples(np.zeros(2), np.zeros(3), np.zeros(2))
