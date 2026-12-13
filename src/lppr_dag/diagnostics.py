"""Posterior predictive checks, convergence summaries and recovery metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PpcResult:
    """One posterior predictive check for one group and statistic."""

    group: str
    statistic: str
    observed: float
    mean_rep: float
    p_value: float


def _statistic(values: np.ndarray, name: str) -> float:
    if name == "mean":
        return float(np.mean(values))
    if name == "variance":
        return float(np.var(values))
    if name == "zero_fraction":
        return float(np.mean(values == 0))
    raise ValueError(f"unknown statistic {name}")


def posterior_predictive_check(
    counts: np.ndarray,
    mean_draws: np.ndarray,
    phi_draws: np.ndarray,
    groups: np.ndarray,
    group_names: list[str] | None = None,
    statistics: tuple[str, ...] = ("mean", "variance", "zero_fraction"),
    seed: int = 0,
) -> list[PpcResult]:
    """Compare observed counts with negative-binomial replicates per group.

    ``counts`` is ``n_cells x n_genes``; ``mean_draws`` and ``phi_draws`` are
    posterior draws of the likelihood mean and concentration
    (``n_draws x n_cells x n_genes`` and ``n_draws``). For every group (cell
    type or donor) and every summary statistic the two-sided posterior
    predictive p-value is the fraction of replicates at least as extreme as
    the observation on either side.
    """
    counts = np.asarray(counts, dtype=np.float64)
    mean_draws = np.asarray(mean_draws, dtype=np.float64)
    phi_draws = np.asarray(phi_draws, dtype=np.float64)
    groups = np.asarray(groups)
    if mean_draws.shape[1:] != counts.shape:
        raise ValueError("mean_draws must be n_draws x n_cells x n_genes")
    # The concentration may be one scalar per draw (shared dispersion) or one
    # value per observation (per-programme dispersion mixed by usage).
    per_entry = phi_draws.ndim == 3
    if per_entry:
        if phi_draws.shape != mean_draws.shape:
            raise ValueError("per-entry phi_draws must match mean_draws")
    elif phi_draws.shape != (mean_draws.shape[0],):
        raise ValueError("phi_draws must be one entry per draw")
    rng = np.random.default_rng(seed)
    levels = np.unique(groups)
    names = group_names or [str(level) for level in levels]
    results: list[PpcResult] = []
    for level, name in zip(levels, names):
        rows = np.flatnonzero(groups == level)
        if rows.size == 0:
            continue
        observed = counts[rows].ravel()
        replicate = np.empty((mean_draws.shape[0], observed.size))
        for draw in range(mean_draws.shape[0]):
            mean = mean_draws[draw, rows].ravel()
            phi = phi_draws[draw, rows].ravel() if per_entry else phi_draws[draw]
            replicate[draw] = rng.negative_binomial(
                phi, phi / (phi + np.maximum(mean, 1e-12))
            )
        for stat in statistics:
            obs = _statistic(observed, stat)
            reps = np.array([_statistic(replicate[d], stat) for d in range(replicate.shape[0])])
            lower = np.mean(reps <= obs)
            upper = np.mean(reps >= obs)
            p_value = float(min(1.0, 2.0 * min(lower, upper)))
            results.append(
                PpcResult(
                    group=name,
                    statistic=stat,
                    observed=obs,
                    mean_rep=float(np.mean(reps)),
                    p_value=p_value,
                )
            )
    return results


def rhat(chains: np.ndarray) -> np.ndarray:
    """Split R-hat for ``chains`` shaped ``n_chains x n_draws x n_params``."""
    n_chains, n_draws, _ = chains.shape
    if n_draws % 2:
        chains = chains[:, : n_draws - 1]
    half = chains.shape[1] // 2
    split = np.concatenate([chains[:, :half], chains[:, half:]], axis=0)
    n, m = split.shape[0], split.shape[1]
    means = split.mean(axis=1)
    variances = split.var(axis=1, ddof=1)
    within = variances.mean(axis=0)
    between = m * means.var(axis=0, ddof=1)
    var_hat = (m - 1) / m * within + between / m
    return np.sqrt(var_hat / within)


def tau_from_autocorrelation(rho: np.ndarray) -> float:
    """Integrated autocorrelation time from a normalised autocorrelation.

    Geyer's initial-positive-sequence estimator: sum consecutive lag pairs
    ``rho[2k] + rho[2k+1]`` until the first non-positive pair, then
    ``tau = -1 + 2 * sum``. A positive autocorrelation that never turns
    negative (a slowly mixing chain) is summed to the end instead of being
    truncated at lag one.
    """
    rho = np.asarray(rho, dtype=np.float64)
    if rho.size < 2:
        return 1.0
    total = 0.0
    for lag in range(0, rho.size - 1, 2):
        pair = rho[lag] + rho[lag + 1]
        if pair <= 0.0:
            break
        total += pair
    return max(2.0 * total - 1.0, 1.0)


def ess(draws: np.ndarray) -> np.ndarray:
    """Effective sample size of a ``n_draws x n_params`` chain array."""
    draws = np.asarray(draws, dtype=np.float64)
    n = draws.shape[0]
    centred = draws - draws.mean(axis=0)
    variance = np.sum(centred * centred, axis=0) / n
    out = np.empty(draws.shape[1])
    for j in range(draws.shape[1]):
        if variance[j] <= 0:
            out[j] = n
            continue
        acov = np.array(
            [np.sum(centred[: n - lag, j] * centred[lag:, j]) / n for lag in range(n)]
        )
        rho = acov / variance[j]
        out[j] = n / tau_from_autocorrelation(rho)
    return out


def _split_chains(chains: np.ndarray) -> np.ndarray:
    """Split every chain in half, as recommended for R-hat and ESS."""
    chains = np.asarray(chains, dtype=np.float64)
    if chains.ndim != 3:
        raise ValueError("chains must be n_chains x n_draws x n_params")
    half = chains.shape[1] // 2
    if half == 0:
        raise ValueError("at least two draws per chain are required")
    return np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)


def _rank_normalise(values: np.ndarray) -> np.ndarray:
    """Normal scores of the ranks along the last axis (Blom offset)."""
    from scipy.special import ndtri
    from scipy.stats import rankdata

    values = np.asarray(values, dtype=np.float64)
    ranks = rankdata(values, axis=-1)
    n = values.shape[-1]
    return ndtri((ranks - 0.375) / (n + 0.25))


def _pooled_normal_scores(values: np.ndarray) -> np.ndarray:
    """Rank-normalise every parameter over all chains and draws pooled."""
    n_chains, n_draws, n_params = values.shape
    flat = values.reshape(-1, n_params)
    return _rank_normalise(flat.T).T.reshape(n_chains, n_draws, n_params)


def rank_normalise(chains: np.ndarray) -> np.ndarray:
    """Split chains and rank-normalise every parameter independently."""
    return _pooled_normal_scores(_split_chains(chains))


def _rhat(chains: np.ndarray) -> np.ndarray:
    """Classic split R-hat on already-transformed chains."""
    n_chains, n_draws, _ = chains.shape
    means = chains.mean(axis=1)
    variances = chains.var(axis=1, ddof=1)
    within = variances.mean(axis=0)
    between = n_draws * means.var(axis=0, ddof=1)
    var_hat = (n_draws - 1) / n_draws * within + between / n_draws
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(var_hat / within)
    return np.where(within > 0.0, out, 1.0)


def rhat_rank(chains: np.ndarray) -> np.ndarray:
    """Rank-normalised split R-hat, max of the bulk and folded versions."""
    z = rank_normalise(chains)
    bulk = _rhat(z)
    folded = _pooled_normal_scores(
        np.abs(z - np.median(z, axis=(0, 1), keepdims=True))
    )
    tail = _rhat(folded)
    return np.maximum(bulk, tail)


def _autocorrelation(chains: np.ndarray) -> np.ndarray:
    """Autocorrelation by lag, averaged over chains, per parameter."""
    chains = np.asarray(chains, dtype=np.float64)
    n_draws = chains.shape[1]
    centred = chains - chains.mean(axis=1, keepdims=True)
    size = 1 << (2 * n_draws - 1).bit_length()
    spectrum = np.fft.rfft(centred, n=size, axis=1)
    acov = (
        np.fft.irfft(spectrum * np.conj(spectrum), n=size, axis=1)[:, :n_draws]
        / n_draws
    )
    variance = acov[:, 0, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = acov / variance[:, None, :]
    rho = np.where(variance[:, None, :] > 0.0, rho, 0.0)
    return rho.mean(axis=0)


def _ess(chains: np.ndarray) -> np.ndarray:
    """ESS of every parameter from the averaged autocorrelation."""
    chains = np.asarray(chains, dtype=np.float64)
    n_chains, n_draws, n_params = chains.shape
    rho = _autocorrelation(chains)
    out = np.full(n_params, float(n_chains * n_draws))
    for j in range(n_params):
        if np.allclose(chains[:, :, j], chains[0, 0, j]):
            continue
        tau = tau_from_autocorrelation(rho[:, j])
        out[j] = n_chains * n_draws / tau
    return out


def ess_bulk(chains: np.ndarray) -> np.ndarray:
    """Bulk effective sample size of rank-normalised split chains."""
    return _ess(rank_normalise(chains))


def ess_tail(chains: np.ndarray) -> np.ndarray:
    """Tail ESS: the minimum of the lower and upper 5% indicator ESS."""
    split = _split_chains(chains)
    n_params = split.shape[2]
    pooled = split.transpose(1, 0, 2).reshape(-1, n_params)
    lower = np.quantile(pooled, 0.05, axis=0)
    upper = np.quantile(pooled, 0.95, axis=0)
    below = (split < lower[None, None, :]).astype(np.float64)
    above = (split > upper[None, None, :]).astype(np.float64)
    return np.minimum(_ess(below), _ess(above))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def best_match_cosine(
    posterior: np.ndarray, planted: np.ndarray, max_permutations: int = 5040
) -> tuple[float, tuple[int, ...]]:
    """Best mean row cosine over programme permutations.

    Programme labels are exchangeable in a mixture model, so recovery is
    scored after the best label assignment. The search is exhaustive up to
    ``max_permutations`` and greedy beyond it.
    """
    from itertools import permutations

    posterior = np.asarray(posterior, dtype=np.float64)
    planted = np.asarray(planted, dtype=np.float64)
    k = posterior.shape[0]
    perms = list(permutations(range(k)))
    if len(perms) > max_permutations:
        perms = perms[:max_permutations]
    best = -np.inf
    best_perm = tuple(range(k))
    for perm in perms:
        score = float(
            np.mean([cosine(posterior[i], planted[perm[i]]) for i in range(k)])
        )
        if score > best:
            best, best_perm = score, perm
    return float(best), best_perm
