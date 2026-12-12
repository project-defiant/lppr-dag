"""Shared helpers for the comparator benchmark.

The comparator benchmark scores perturbation-response methods on one common
dataset and split. This module holds the parts that must be identical for
every method - the cell split, the pseudobulk reduction and the metrics - so
that they can be unit-tested without any of the heavy method dependencies.

Conventions
-----------
- ``x`` is a cells x genes matrix of (log-normalised) expression; a
  *composition* is a single gene vector (a cell or a group mean).
- A *reference* is the centroid a method starts from (the control centroid or
  the perturbed centroid of the Systema-style evaluation).
- A *shift* is ``observed - reference`` for the data and ``predicted -
  reference`` for a method. Metrics on the shift are what the Systema
  framework calls perturbation-specific performance; metrics on the
  composition include the systematic shift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    """A stratified fit/evaluation split over cells.

    ``fit`` and ``evaluate`` are boolean masks of the same length as the
    labels they were built from, so a caller can index any aligned array.
    """

    fit: np.ndarray
    evaluate: np.ndarray

    def __post_init__(self) -> None:
        if self.fit.shape != self.evaluate.shape:
            raise ValueError("fit and evaluate masks must have the same shape")
        if np.any(self.fit & self.evaluate):
            raise ValueError("fit and evaluate masks must be disjoint")
        if not self.fit.any() or not self.evaluate.any():
            raise ValueError("both sides of the split must be non-empty")


def _labels_array(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    return labels


def stratified_split(
    labels: np.ndarray,
    fraction: float = 0.3,
    seed: int = 0,
) -> Split:
    """Hold out ``fraction`` of the cells, stratified by label.

    Every stratum contributes at least one evaluation cell when it has two or
    more cells, so a small stratum is never silently dropped from the
    evaluation. The random draw is seeded and therefore reproducible.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie strictly between zero and one")
    labels = _labels_array(labels)
    rng = np.random.default_rng(seed)
    evaluate = np.zeros(labels.shape, dtype=bool)
    for label in np.unique(labels):
        index = np.flatnonzero(labels == label)
        n_eval = int(round(fraction * index.size))
        n_eval = min(max(n_eval, 1 if index.size >= 2 else 0), index.size - 1)
        if n_eval:
            evaluate[rng.choice(index, size=n_eval, replace=False)] = True
    return Split(fit=~evaluate, evaluate=evaluate)


def group_mean(x: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``x`` per group; returns the means and the sorted group levels."""
    x = np.asarray(x, dtype=float)
    groups = _labels_array(groups)
    levels = np.unique(groups)
    means = np.stack([x[groups == level].mean(axis=0) for level in levels])
    return means, levels


def condition_samples(
    donor: np.ndarray,
    cell_type: np.ndarray,
    condition: np.ndarray,
    control: int = 0,
) -> tuple[np.ndarray, dict[str, bool]]:
    """Condition-pure sample labels and their per-sample control flag.

    Methods such as D-SPIN take ``if_control`` as a *sample-level*
    annotation and read it from the first cell of the sample. A sample label
    that pools conditions therefore silently marks a whole mixed sample with
    the first cell's condition. The label here includes the condition, and
    the flag is derived once per sample, so the two cannot disagree.
    """
    donor = _labels_array(donor)
    cell_type = _labels_array(cell_type)
    condition = _labels_array(condition)
    if not (donor.shape == cell_type.shape == condition.shape):
        raise ValueError("donor, cell_type and condition must have the same shape")
    labels = np.array(
        [f"{d}:{t}:{c}" for d, t, c in zip(donor, cell_type, condition)]
    )
    is_control: dict[str, bool] = {}
    for label in np.unique(labels):
        values = np.unique(condition[labels == label])
        if values.size != 1:
            raise ValueError(f"sample {label} mixes conditions {values.tolist()}")
        is_control[str(label)] = bool(values[0] == control)
    return labels, is_control


def library_normalise(counts: np.ndarray, target: float = 1e4) -> np.ndarray:
    """Scale every cell to ``target`` total counts (a dense cell x gene matrix)."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return counts / totals * target


def log1p_normalise(counts: np.ndarray, target: float = 1e4) -> np.ndarray:
    """Library-size normalisation followed by ``log1p``."""
    return np.log1p(library_normalise(counts, target))


def rmse(predicted: np.ndarray, observed: np.ndarray) -> float:
    """Root mean squared error over the flattened vectors."""
    difference = np.asarray(predicted, dtype=float) - np.asarray(observed, dtype=float)
    return float(np.sqrt(np.mean(difference**2)))


def pearson(predicted: np.ndarray, observed: np.ndarray) -> float:
    """Pearson correlation; NaN when either vector is constant."""
    predicted = np.asarray(predicted, dtype=float).ravel()
    observed = np.asarray(observed, dtype=float).ravel()
    if predicted.std() == 0 or observed.std() == 0:
        return float("nan")
    return float(np.corrcoef(predicted, observed)[0, 1])


def spearman(predicted: np.ndarray, observed: np.ndarray) -> float:
    """Spearman correlation; NaN when either vector is constant."""
    try:
        from scipy.stats import spearmanr
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        raise
    predicted = np.asarray(predicted, dtype=float).ravel()
    observed = np.asarray(observed, dtype=float).ravel()
    if predicted.std() == 0 or observed.std() == 0:
        return float("nan")
    return float(spearmanr(predicted, observed).statistic)


def r2(predicted: np.ndarray, observed: np.ndarray) -> float:
    """Coefficient of determination around the observed mean."""
    predicted = np.asarray(predicted, dtype=float).ravel()
    observed = np.asarray(observed, dtype=float).ravel()
    residual = np.sum((observed - predicted) ** 2)
    total = np.sum((observed - observed.mean()) ** 2)
    if total == 0:
        return float("nan")
    return float(1.0 - residual / total)


def sign_agreement(
    predicted: np.ndarray, observed: np.ndarray, tolerance: float = 0.0
) -> float:
    """Fraction of entries whose sign agrees, ignoring tiny observed shifts.

    Entries with ``|observed| <= tolerance`` carry no direction to recover and
    are left out instead of counting as a coin flip.
    """
    predicted = np.asarray(predicted, dtype=float).ravel()
    observed = np.asarray(observed, dtype=float).ravel()
    keep = np.abs(observed) > tolerance
    if not keep.any():
        return float("nan")
    return float(np.mean(np.sign(predicted[keep]) == np.sign(observed[keep])))


def coverage(observed: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of ``observed`` entries inside the ``[lower, upper]`` interval."""
    observed = np.asarray(observed, dtype=float).ravel()
    lower = np.asarray(lower, dtype=float).ravel()
    upper = np.asarray(upper, dtype=float).ravel()
    return float(np.mean((observed >= lower) & (observed <= upper)))


def calibration_bins(
    observed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_bins: int = 4,
) -> list[dict]:
    """Coverage and width per bin of the predicted interval width.

    A calibrated method covers its nominal level in every bin; a method whose
    interval is too narrow in the bins with wide intervals shows a coverage
    that falls with width.
    """
    observed = np.asarray(observed, dtype=float).ravel()
    lower = np.asarray(lower, dtype=float).ravel()
    upper = np.asarray(upper, dtype=float).ravel()
    width = upper - lower
    order = np.argsort(width, kind="stable")
    chunks = np.array_split(order, n_bins)
    rows = []
    for position, chunk in enumerate(chunks):
        if chunk.size == 0:
            continue
        rows.append(
            {
                "bin": position + 1,
                "n": int(chunk.size),
                "mean_width": float(width[chunk].mean()),
                "coverage": coverage(observed[chunk], lower[chunk], upper[chunk]),
            }
        )
    return rows


def evaluate_prediction(
    predicted: np.ndarray,
    observed: np.ndarray,
    reference: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> dict:
    """Score a predicted composition against the observed one.

    The shift metrics subtract the reference from both sides, which is the
    Systema-style perturbation-specific view: a method that only reproduces
    the systematic difference scores zero on them. The composition metrics
    are the standard predictive view.
    """
    predicted = np.asarray(predicted, dtype=float).ravel()
    observed = np.asarray(observed, dtype=float).ravel()
    reference = np.asarray(reference, dtype=float).ravel()
    if not (predicted.shape == observed.shape == reference.shape):
        raise ValueError("predicted, observed and reference must have the same shape")
    predicted_shift = predicted - reference
    observed_shift = observed - reference
    record = {
        "n_genes": int(predicted.size),
        "rmse": rmse(predicted, observed),
        "corr": pearson(predicted, observed),
        "r2": r2(predicted, observed),
        "shift_rmse": rmse(predicted_shift, observed_shift),
        "shift_corr": pearson(predicted_shift, observed_shift),
        "shift_spearman": spearman(predicted_shift, observed_shift),
        "shift_r2": r2(predicted_shift, observed_shift),
        "sign_agreement": sign_agreement(predicted_shift, observed_shift),
    }
    if lower is not None and upper is not None:
        record["coverage"] = coverage(observed_shift, lower, upper)
        record["calibration"] = calibration_bins(observed_shift, lower, upper)
        record["mean_width"] = float(
            np.mean(np.asarray(upper) - np.asarray(lower))
        )
    return record
