"""Simulation utilities for the novel-programme model.

The generator is deliberately simple and transparent: draw usage from the
Dirichlet prior, draw residual counts from the negative binomial, and keep
unperturbed cells at the structural zero.  It is used by the recovery,
identifiability and LOO demonstrations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lppr_dag.model import NovelPriors, State


@dataclass(frozen=True)
class SimulatedNovel:
    """A simulated novel-programme data set with its true parameters."""

    residual: np.ndarray
    size_factor: np.ndarray
    treated: np.ndarray
    h0: np.ndarray
    d_h: np.ndarray
    v: np.ndarray
    phi: float
    n_types: int
    cell_type: np.ndarray
    baseline_usage: np.ndarray
    priors: NovelPriors
    nu0: np.ndarray
    gamma1: np.ndarray
    beta: np.ndarray

    def initial_state(self, rng: np.random.Generator, scale: float = 0.1) -> State:
        """A feasible, truth-free starting point from NMF on the residual.

        Non-negative factorisation gives loadings that vanish where the
        residual vanishes (the support of ``H0`` in the simulation), so the
        projected loadings stay non-negative and the mean stays feasible.
        ``scale`` sets the ridge-like shrinkage of the starting loadings.
        """
        from lppr_dag.sequential import nmf

        n_novel, n_genes = self.d_h.shape
        treated = self.treated
        w, h = nmf(
            self.residual[treated],
            n_novel,
            n_iter=100,
            seed=int(rng.integers(1 << 31)),
        )
        # Genes with no residual mass carry no novel loading; keeping a
        # numerical floor there would break the non-negative mean.
        h[:, self.residual[treated].sum(axis=0) == 0.0] = 0.0
        q, _ = np.linalg.qr(self.h0.T)
        a = scale * 10.0 * (h @ (np.eye(n_genes) - q @ q.T))
        # Do not start with a numerically vanishing mean where counts exist:
        # the negative-binomial gradient scales like 1 / mu.
        support = self.residual[treated].sum(axis=0) > 0.0
        a[:, support] = np.maximum(a[:, support], 1e-2)
        v = np.zeros_like(self.v)
        w = np.maximum(w, 1e-12)
        w /= w.sum(axis=1, keepdims=True)
        v[treated] = w
        return State(
            a=a,
            v=v,
            phi=2.0,
            nu0=np.zeros(n_novel),
            gamma1=np.zeros((self.n_types, n_novel)),
            beta=np.zeros((self.h0.shape[0], n_novel)),
        )


def simulate_novel(
    rng: np.random.Generator,
    *,
    h0: np.ndarray,
    d_h: np.ndarray,
    n_cells: int,
    n_treated: int,
    n_types: int,
    phi: float,
    priors: NovelPriors | None = None,
) -> SimulatedNovel:
    """Simulate residual counts from the novel-programme model.

    Parameters
    ----------
    rng
        Random generator.
    h0
        ``K x G`` baseline loadings.
    d_h
        ``L x G`` novel loadings; must satisfy ``d_h h0.T = 0``.
    n_cells, n_treated
        Total cells and how many of them are perturbed (the first ones).
    n_types
        Number of cell types.
    phi
        Negative-binomial dispersion.
    priors
        Priors used to draw usage; defaults to :class:`NovelPriors`.

    Returns
    -------
    SimulatedNovel

    Raises
    ------
    ValueError
        If ``d_h`` is not orthogonal to ``h0`` or the mean is not positive.
    """
    priors = priors or NovelPriors()
    h0 = np.asarray(h0, dtype=float)
    d_h = np.asarray(d_h, dtype=float)
    if not np.allclose(d_h @ h0.T, 0.0, atol=1e-8):
        raise ValueError("d_h must be orthogonal to h0")
    n_novel, n_genes = d_h.shape
    n_baseline = h0.shape[0]
    if n_treated > n_cells:
        raise ValueError("n_treated cannot exceed n_cells")

    treated = np.zeros(n_cells, dtype=bool)
    treated[:n_treated] = True
    size_factor = rng.uniform(0.5, 2.0, size=n_cells)
    cell_type = rng.integers(0, n_types, size=n_cells)
    baseline_usage = rng.dirichlet(np.ones(n_baseline), size=n_cells)
    nu0 = rng.normal(0.0, 0.3, size=n_novel)
    gamma1 = rng.normal(0.0, 0.3, size=(n_types, n_novel))
    beta = rng.normal(0.0, 0.2, size=(n_baseline, n_novel))

    eta = (
        nu0[None, :]
        + gamma1[cell_type]
        + baseline_usage @ beta
    )
    eta -= eta.max(axis=1, keepdims=True)
    mean = np.exp(eta)
    mean /= mean.sum(axis=1, keepdims=True)

    v = np.zeros((n_cells, n_novel))
    for c in np.flatnonzero(treated):
        v[c] = rng.dirichlet(priors.dirichlet_concentration * mean[c])
    mu = size_factor[:, None] * (v @ d_h)
    if np.any(mu[treated] < 0.0):
        raise ValueError("the simulated mean must be non-negative")
    residual = np.zeros((n_cells, n_genes))
    residual[treated] = rng.negative_binomial(
        phi, phi / (phi + mu[treated]), size=(n_treated, n_genes)
    )
    return SimulatedNovel(
        residual=residual,
        size_factor=size_factor,
        treated=treated,
        h0=h0,
        d_h=d_h,
        v=v,
        phi=phi,
        n_types=n_types,
        cell_type=cell_type,
        baseline_usage=baseline_usage,
        priors=priors,
        nu0=nu0,
        gamma1=gamma1,
        beta=beta,
    )
