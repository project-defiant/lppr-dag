"""Model-selection summaries for the number of programmes.

The two criteria recorded by the E2 experiment answer different questions:
exact/PSIS LOO compares predictive fit, while a stability cosine measures
whether two chains at the same ``k`` agree. With exchangeable programmes the
stability score is high even when the extra programmes are arbitrary, so a
range built from it can be meaningless. This module records both, and states
explicitly whether stability actually discriminated between the candidates.
"""

from __future__ import annotations


def k_selection_summary(
    grid: list[dict], stability_threshold: float = 0.9
) -> dict:
    """Summarise a ``k`` grid.

    Parameters
    ----------
    grid
        One dict per ``k`` with ``k``, ``mean_elpd_loo`` and
        ``stability_cosine``.
    stability_threshold
        Minimum stability cosine for a ``k`` to count as stable.

    Returns
    -------
    dict
        The LOO point estimate and its (single-value) supported range, the
        stable ``k`` values and their range, and whether the stability
        criterion separated any candidate at all.

    Raises
    ------
    ValueError
        If the grid is empty.
    """
    if not grid:
        raise ValueError("the k grid must not be empty")
    best = max(grid, key=lambda row: row["mean_elpd_loo"])
    stable = sorted(
        row["k"] for row in grid if row["stability_cosine"] >= stability_threshold
    )
    return {
        "best_loo_k": best["k"],
        "loo_supported_range": [best["k"], best["k"]],
        "stability_threshold": stability_threshold,
        "stable_k": stable,
        "stability_range": [stable[0], stable[-1]] if stable else [],
        "stability_discriminates": len(stable) < len(grid),
    }
