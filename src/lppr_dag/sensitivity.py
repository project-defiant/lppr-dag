"""Posterior-level prior sensitivity for the LPPR-DAG hyperpriors.

Every hyperprior of the two NUTS targets is a runtime value (see the PyO3
surface and ``docs/decisions.md``), so step 7 of the Bayesian workflow can be
run at the posterior level: move one hyperprior over a documented grid,
refit the *same* simulated data under every value, and record how the SBC
rejections, the interval coverage and the key posterior summaries move.

Two truth modes are distinguished, because they answer different questions:

- ``fixed``: the truth is drawn once from the model of record, so a moved
  metric is attributable to the inference prior alone. The ranks are then
  not a proper SBC (the priors are mismatched by construction) - they are a
  robustness measure.
- ``matched``: the truth prior moves with the inference prior, so each cell
  is a proper SBC at that value.

The hyperprior names follow the issue: ``tau_a`` is the slab sd of the
annotation weights ``psi0`` (``a`` indexes annotation terms) and
``tau_delta`` is the half-Normal scale of the donor heterogeneity ``tau_d``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import permutations

import numpy as np

from lppr_dag.sbc import chi_square_uniformity

__all__ = [
    "GRID",
    "HYPERPRIOR_KEY",
    "MEANING",
    "POSTERIOR_KEY",
    "REQUIRED",
    "SensitivityRow",
    "match_structural_labels",
    "markdown_table",
    "permute_structural",
    "summarise_cell",
]

#: The hyperpriors the issue requires, and the grid each is swept over.
#: Every grid contains the model-of-record value, so one row of each table
#: is the baseline.
GRID: dict[str, tuple[float, ...]] = {
    "alpha0": (1.0, 4.0, 10.0),
    "tau_a": (0.5, 1.0, 2.0),
    "eps0_slab": (0.25, 0.5, 1.0),
    "tau_delta": (0.25, 0.5, 1.0),
}

#: Hyperpriors the sensitivity table must cover.
REQUIRED: tuple[str, ...] = ("alpha0", "tau_a", "tau_delta", "eps0_slab")

#: Where each hyperprior lives: (model, keyword of its runtime prior).
HYPERPRIOR_KEY: dict[str, tuple[str, str]] = {
    "alpha0": ("baseline", "alpha0"),
    "tau_a": ("baseline", "annotation_sd"),
    "eps0_slab": ("baseline", "eps0_slab"),
    "tau_delta": ("structural", "tau_d_scale"),
}

#: One-line meaning of each hyperprior, for the docs and the table.
MEANING: dict[str, str] = {
    "alpha0": "Dirichlet concentration of the usage U",
    "tau_a": "slab sd of the annotation weights psi0",
    "eps0_slab": "slab sd of the eps0 spike-and-slab",
    "tau_delta": "half-Normal scale of the donor heterogeneity tau_d",
}

#: Posterior summary that best shows each hyperprior's effect.
POSTERIOR_KEY: dict[str, str] = {
    "alpha0": "u_max_median",
    "tau_a": "psi0_abs_median",
    "eps0_slab": "eps0_abs_median",
    "tau_delta": "tau_d_median",
}


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0.0 else 0.0


def match_structural_labels(
    draw: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    max_permutations: int = 5040,
) -> tuple[int, ...]:
    """Best programme relabelling of a structural draw onto the truth.

    The score sums the cosine similarity of the programme columns of
    ``delta`` and ``zeta``, the rows of ``gamma`` and the entries of ``mu0``,
    which identifies the exchangeable mixture labels. Like
    :func:`lppr_dag.sbc.match_programme_labels`, the returned permutation is
    the one to *apply* to the draw (``draw[permutation[j]]`` belongs to truth
    programme ``j``). The search is exhaustive up to ``max_permutations``.
    """
    k = np.asarray(truth["mu0"]).size
    delta_d = np.asarray(draw["delta"], dtype=np.float64).reshape(-1, k)
    delta_t = np.asarray(truth["delta"], dtype=np.float64).reshape(-1, k)
    gamma_d = np.asarray(draw["gamma"], dtype=np.float64)
    gamma_t = np.asarray(truth["gamma"], dtype=np.float64)
    zeta_d = np.asarray(draw["zeta"], dtype=np.float64).reshape(-1, k)
    zeta_t = np.asarray(truth["zeta"], dtype=np.float64).reshape(-1, k)
    mu0_d = np.asarray(draw["mu0"], dtype=np.float64)
    mu0_t = np.asarray(truth["mu0"], dtype=np.float64)

    def score(permutation: tuple[int, ...]) -> float:
        total = 0.0
        for j in range(k):
            old = permutation[j]
            total += _cosine(delta_d[:, old], delta_t[:, j])
            total += _cosine(gamma_d[old], gamma_t[j])
            total += _cosine(mu0_d[old : old + 1], mu0_t[j : j + 1])
            if zeta_d.shape[0]:
                total += _cosine(zeta_d[:, old], zeta_t[:, j])
        return total

    best = tuple(range(k))
    best_score = -np.inf
    for count, permutation in enumerate(permutations(range(k))):
        if count >= max_permutations:
            break
        value = score(permutation)
        if value > best_score:
            best_score = value
            best = permutation
    return best


def permute_structural(
    params: dict[str, np.ndarray], permutation: tuple[int, ...] | list[int]
) -> dict[str, np.ndarray]:
    """Relabel the exchangeable programmes of a structural parameter set.

    ``permutation[j]`` is the old label of new programme ``j``; ``mu0`` and
    the ``gamma`` rows are reordered directly, ``delta`` (group-major) and
    ``zeta`` (covariate-major) by their last axis. The hyper-parameters
    ``log_tau_d`` and ``log_alpha0`` are label invariant and copied.
    """
    permutation = np.asarray(permutation, dtype=int)
    k = permutation.size
    if sorted(permutation.tolist()) != list(range(k)):
        raise ValueError("permutation must contain every programme label once")
    out = dict(params)
    out["mu0"] = np.asarray(params["mu0"])[permutation]
    out["gamma"] = np.asarray(params["gamma"])[permutation]
    delta = np.asarray(params["delta"])
    out["delta"] = np.take(delta.reshape(-1, k), permutation, axis=1).reshape(
        delta.shape
    )
    zeta = np.asarray(params["zeta"])
    out["zeta"] = (
        np.take(zeta.reshape(-1, k), permutation, axis=1).reshape(zeta.shape)
        if zeta.size
        else zeta
    )
    return out


@dataclass(frozen=True)
class SensitivityRow:
    """One cell of the sensitivity table: a prior value and its metrics."""

    hyperprior: str
    value: float
    model: str
    mode: str
    simulations: int
    rejected: int
    n_parameters: int
    block_rejected: dict[str, int]
    block_median_p: dict[str, float]
    median_p_value: float
    coverage: dict[str, float]
    posterior: dict[str, float]

    def as_dict(self) -> dict:
        """Plain JSON-serialisable record."""
        return asdict(self)


def summarise_cell(
    *,
    hyperprior: str,
    value: float,
    model: str,
    mode: str,
    ranks: np.ndarray,
    names: list[str],
    n_draws: int,
    coverage: dict[str, np.ndarray],
    posterior: dict[str, np.ndarray],
) -> SensitivityRow:
    """Aggregate one cell: rejections by block, coverage and posterior medians.

    ``ranks`` is ``simulations x parameters``; a coordinate is rejected when
    its chi-square rank-uniformity p-value is below 0.01. ``coverage`` maps an
    interval level to a per-parameter empirical coverage and ``posterior``
    maps a summary name to one value per simulation; both are reduced by
    their mean and median respectively.
    """
    ranks = np.asarray(ranks, dtype=np.float64)
    if ranks.ndim != 2 or ranks.shape[1] != len(names):
        raise ValueError("ranks must be simulations x len(names)")
    p_values = np.array(
        [
            chi_square_uniformity(ranks[:, j], n_draws)[1]
            for j in range(ranks.shape[1])
        ]
    )
    rejected = np.isfinite(p_values) & (p_values < 0.01)
    block_rejected: dict[str, int] = {}
    block_p: dict[str, list[float]] = {}
    for name, flag, p_value in zip(names, rejected, p_values):
        block = name.split("[")[0]
        block_rejected[block] = block_rejected.get(block, 0) + int(flag)
        block_p.setdefault(block, []).append(float(p_value))
    block_median_p = {
        block: float(np.median(np.asarray(values))) for block, values in block_p.items()
    }
    finite = p_values[np.isfinite(p_values)]
    return SensitivityRow(
        hyperprior=hyperprior,
        value=float(value),
        model=model,
        mode=mode,
        simulations=int(ranks.shape[0]),
        rejected=int(rejected.sum()),
        n_parameters=int(ranks.shape[1]),
        block_rejected=block_rejected,
        block_median_p=block_median_p,
        median_p_value=float(np.median(finite)) if finite.size else float("nan"),
        coverage={
            str(level): float(np.mean(values)) for level, values in coverage.items()
        },
        posterior={
            name: float(np.median(values)) for name, values in posterior.items()
        },
    )


def markdown_table(rows: list[SensitivityRow]) -> str:
    """Render the sensitivity rows as the committed Markdown table."""
    lines = [
        "| Hyperprior | Value | Model | Mode | Rejected / params | Median p | 95% coverage | Posterior median |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        key = POSTERIOR_KEY[row.hyperprior]
        coverage = row.coverage.get("0.95", float("nan"))
        posterior = row.posterior.get(key, float("nan"))
        lines.append(
            f"| {row.hyperprior} | {row.value:g} | {row.model} | {row.mode} "
            f"| {row.rejected} / {row.n_parameters} | {row.median_p_value:.3g} "
            f"| {coverage:.3f} | {key} = {posterior:.3g} |"
        )
    return "\n".join(lines)
