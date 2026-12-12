"""Latent cell-type mixture for the baseline usage prior.

The baseline model conditions on an observed cell type ``t[c]``:

``U[c, :] ~ Dirichlet(alpha0 * softmax(mu0 + gamma[:, t[c]] + b[c] . zeta))``.

When the type is unobserved the same likelihood becomes a finite mixture,

``U[c, :] ~ sum_t pi_t Dirichlet(alpha0 * softmax(mu0 + gamma[:, t] + ...))``,

with a categorical responsibility per cell. This module implements the EM
for that mixture (E-step on the responsibilities, gradient M-step on ``mu0``
and ``gamma``) and the observed-label special case, so the experiment can
compare the two on the same data. ``pi`` is kept uniform: with a symmetric
mixture there is nothing to gain from estimating it, and a learned ``pi``
would only make the label-switching symmetry worse.

The mixture is identified only up to a permutation of the components; every
comparison here matches labels first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln


def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - values.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def dirichlet_logpmf(u: np.ndarray, concentration: np.ndarray) -> np.ndarray:
    """Log density of a Dirichlet, without the normalising constant dropped.

    ``u`` is ``n x k`` and ``concentration`` is ``n x k``; returns ``n``.
    """
    u = np.asarray(u, dtype=float)
    concentration = np.asarray(concentration, dtype=float)
    return (
        gammaln(concentration.sum(axis=1))
        - gammaln(concentration).sum(axis=1)
        + ((concentration - 1.0) * np.log(np.clip(u, 1e-300, None))).sum(axis=1)
    )


@dataclass(frozen=True)
class LatentFit:
    """Outcome of a mixture (or observed-label) fit."""

    gamma: np.ndarray  # t x k
    mu0: np.ndarray  # k
    responsibilities: np.ndarray  # n x t
    labels: np.ndarray  # n
    elbo: float
    n_iter: int
    converged: bool
    restarts: int

    @property
    def n_types(self) -> int:
        return self.gamma.shape[0]


def _m_step(
    u: np.ndarray,
    responsibilities: np.ndarray,
    *,
    alpha0: float,
    gamma_sd: float,
    mu0_sd: float,
    init_gamma: np.ndarray,
    init_mu0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Maximise the expected complete log posterior over gamma and mu0."""
    n, k = u.shape
    t = responsibilities.shape[1]
    log_u = np.log(np.clip(u, 1e-300, None))

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gamma = theta[: t * k].reshape(t, k)
        mu0 = theta[t * k :]
        return gamma, mu0

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        gamma, mu0 = unpack(theta)
        d_mu0 = np.zeros(k)
        d_gamma = np.zeros((t, k))
        value = -0.5 * float((gamma * gamma).sum() / gamma_sd**2)
        value -= 0.5 * float((mu0 * mu0).sum() / mu0_sd**2)
        for cell in range(n):
            v = mu0[None, :] + gamma  # t x k
            m = softmax(v, axis=1)
            concentration = alpha0 * m
            value += float(
                responsibilities[cell]
                @ (
                    gammaln(alpha0)
                    - gammaln(concentration).sum(axis=1)
                    + ((concentration - 1.0) * log_u[cell]).sum(axis=1)
                )
            )
            h = log_u[cell][None, :] - digamma(concentration)
            d_v = alpha0 * m * (h - (m * h).sum(axis=1, keepdims=True))
            d_mu0 += responsibilities[cell] @ d_v
            d_gamma += responsibilities[cell][:, None] * d_v
        grad_gamma = d_gamma - gamma / gamma_sd**2
        grad_mu0 = d_mu0 - mu0 / mu0_sd**2
        return -value, -np.concatenate([grad_gamma.ravel(), grad_mu0])

    theta0 = np.concatenate([init_gamma.ravel(), init_mu0])
    result = minimize(
        objective,
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200},
    )
    return unpack(result.x)


def _elbo(
    u: np.ndarray,
    responsibilities: np.ndarray,
    gamma: np.ndarray,
    mu0: np.ndarray,
    *,
    alpha0: float,
    gamma_sd: float,
    mu0_sd: float,
) -> float:
    """Lower bound of the marginal log posterior at the current q."""
    n = u.shape[0]
    log_u = np.log(np.clip(u, 1e-300, None))
    value = -0.5 * float((gamma * gamma).sum() / gamma_sd**2)
    value -= 0.5 * float((mu0 * mu0).sum() / mu0_sd**2)
    for cell in range(n):
        m = softmax(mu0[None, :] + gamma, axis=1)
        concentration = alpha0 * m
        log_dir = (
            gammaln(alpha0)
            - gammaln(concentration).sum(axis=1)
            + ((concentration - 1.0) * log_u[cell]).sum(axis=1)
        )
        r = responsibilities[cell]
        value += float(r @ log_dir - (r * np.log(np.clip(r, 1e-300, None))).sum())
    return value


def fit_mixture(
    u: np.ndarray,
    n_types: int,
    *,
    alpha0: float = 8.0,
    gamma_sd: float = 1.0,
    mu0_sd: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-6,
    restarts: int = 3,
    seed: int = 0,
) -> LatentFit:
    """EM for the latent cell-type mixture of the usage prior.

    ``u`` is ``n x k`` usage (rows on the simplex). Several random
    responsibilities are tried and the run with the best final ELBO is
    returned; the labels are the argmax responsibilities.
    """
    u = np.asarray(u, dtype=float)
    n, k = u.shape
    rng = np.random.default_rng(seed)
    best: LatentFit | None = None
    for restart in range(restarts):
        gamma = rng.normal(0.0, 0.3, (n_types, k))
        mu0 = rng.normal(0.0, 0.3, k)
        resp = rng.dirichlet(np.ones(n_types), size=n)
        prev = -np.inf
        converged = False
        iteration = 0
        for iteration in range(1, max_iter + 1):
            gamma, mu0 = _m_step(
                u,
                resp,
                alpha0=alpha0,
                gamma_sd=gamma_sd,
                mu0_sd=mu0_sd,
                init_gamma=gamma,
                init_mu0=mu0,
            )
            log_dir = np.empty((n, n_types))
            for type_index in range(n_types):
                m = softmax(
                    mu0[None, :] + gamma[type_index][None, :], axis=1
                )[0]
                log_dir[:, type_index] = dirichlet_logpmf(
                    u, np.tile(alpha0 * m, (n, 1))
                )
            log_resp = log_dir - log_dir.max(axis=1, keepdims=True)
            resp = np.exp(log_resp)
            resp /= resp.sum(axis=1, keepdims=True)
            value = _elbo(
                u,
                resp,
                gamma,
                mu0,
                alpha0=alpha0,
                gamma_sd=gamma_sd,
                mu0_sd=mu0_sd,
            )
            if value - prev < tol:
                converged = True
                break
            prev = value
        candidate = LatentFit(
            gamma=gamma,
            mu0=mu0,
            responsibilities=resp,
            labels=resp.argmax(axis=1),
            elbo=prev,
            n_iter=iteration,
            converged=converged,
            restarts=restarts,
        )
        if best is None or candidate.elbo > best.elbo:
            best = candidate
    assert best is not None
    return best


def fit_observed(
    u: np.ndarray,
    labels: np.ndarray,
    n_types: int,
    *,
    alpha0: float = 8.0,
    gamma_sd: float = 1.0,
    mu0_sd: float = 1.0,
    init_gamma: np.ndarray | None = None,
    init_mu0: np.ndarray | None = None,
) -> LatentFit:
    """The observed-label special case: responsibilities are one-hot."""
    labels = np.asarray(labels, dtype=int)
    n = u.shape[0]
    resp = np.zeros((n, n_types))
    resp[np.arange(n), labels] = 1.0
    k = u.shape[1]
    gamma = (
        np.zeros((n_types, k)) if init_gamma is None else np.asarray(init_gamma)
    )
    mu0 = np.zeros(k) if init_mu0 is None else np.asarray(init_mu0)
    gamma, mu0 = _m_step(
        np.asarray(u, dtype=float),
        resp,
        alpha0=alpha0,
        gamma_sd=gamma_sd,
        mu0_sd=mu0_sd,
        init_gamma=gamma,
        init_mu0=mu0,
    )
    value = _elbo(
        np.asarray(u, dtype=float),
        resp,
        gamma,
        mu0,
        alpha0=alpha0,
        gamma_sd=gamma_sd,
        mu0_sd=mu0_sd,
    )
    return LatentFit(
        gamma=gamma,
        mu0=mu0,
        responsibilities=resp,
        labels=labels,
        elbo=value,
        n_iter=1,
        converged=True,
        restarts=1,
    )


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of two label vectors (permutation invariant)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("label vectors must have the same length")
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    combinations = lambda x: x * (x - 1.0) / 2.0  # noqa: E731
    index = combinations(table).sum()
    expected = combinations(table.sum(axis=1)).sum() * combinations(
        table.sum(axis=0)
    ).sum() / combinations(table.sum())
    maximum = 0.5 * (
        combinations(table.sum(axis=1)).sum() + combinations(table.sum(axis=0)).sum()
    )
    return float((index - expected) / (maximum - expected))


def match_gamma(posterior: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Permute mixture components to best match the truth by cosine.

    Both matrices are double-centred first: the row and column shifts of
    ``gamma`` are absorbed by the softmax of the Dirichlet mean, so only the
    interaction is identifiable.  Returns ``(posterior_ordered, truth_ordered)``.
    """
    from scipy.optimize import linear_sum_assignment

    def double_centre(values: np.ndarray) -> np.ndarray:
        return (
            values
            - values.mean(axis=1, keepdims=True)
            - values.mean(axis=0, keepdims=True)
            + values.mean()
        )

    posterior = double_centre(np.asarray(posterior, dtype=float))
    truth = double_centre(np.asarray(truth, dtype=float))

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        return 0.0 if denominator == 0 else float(a @ b / denominator)

    cost = np.array([[cos(p, t) for t in truth] for p in posterior])
    rows, cols = linear_sum_assignment(-cost)
    return posterior[rows], truth[cols]


def gamma_cosine(posterior: np.ndarray, truth: np.ndarray) -> float:
    """Cosine of two gamma matrices after component matching.

    Both matrices are double-centred by :func:`match_gamma`, so this scores
    the identifiable interaction only. A single component double-centres to
    exactly zero, and the cosine of two zero vectors is defined as ``0``.
    """
    matched, true = match_gamma(posterior, truth)
    denominator = np.linalg.norm(matched) * np.linalg.norm(true)
    # One row double-centres to floating-point dust, not exactly zero: treat
    # a matched contrast that is negligible relative to the truth as absent.
    if np.linalg.norm(matched) <= 1e-10 * max(1.0, np.linalg.norm(true)):
        return 0.0
    return 0.0 if denominator == 0 else float((matched * true).sum() / denominator)
