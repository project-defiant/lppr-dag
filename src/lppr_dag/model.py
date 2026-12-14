"""Numpy wrapper around the Rust novel-programme kernel and MAP fitting.

The Rust core owns the density and the gradient; this module adapts Python
arrays to it and runs a bound-free L-BFGS optimisation.  Usage rows are
parameterised by their softmax ``V = softmax(Z)`` so the simplex constraint
holds by construction, and ``phi = exp(log_phi)`` keeps the dispersion
positive.  The chain rule back to ``(A, Z, log_phi, nu0, gamma1, beta)`` is
applied in :func:`fit_map`.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar


def core_module() -> Any:
    """Import the compiled extension.

    A normal install exposes it as :mod:`lppr_dag._core`.  The test harness
    builds the same library as a top-level ``lppr_py`` module, so fall back to
    that name when the package extension is not importable.
    """
    try:
        return importlib.import_module("lppr_dag._core")
    except ImportError:
        return importlib.import_module("lppr_py")


@dataclass(frozen=True)
class NovelPriors:
    """Hyper-parameters, mirroring ``lppr_core::novel::NovelPriors``."""

    dirichlet_concentration: float = 4.0
    novelty_pi0: float = 0.5
    novelty_slab: float = 1.0
    novelty_kappa: float = 1.0
    phi_log_mean: float = 0.0
    phi_log_sd: float = 1.0
    nu0_sd: float = 1.0
    nu0_shift_sd: float = 5.0
    tau_shape: float = 3.0
    tau_rate: float = 0.5


@dataclass(frozen=True)
class State:
    """Latent parameters as numpy arrays."""

    a: np.ndarray
    v: np.ndarray
    phi: float
    nu0: np.ndarray
    gamma1: np.ndarray
    beta: np.ndarray
    log_tau_gamma1: float = 0.0
    log_tau_beta: float = 0.0

    def with_(self, **changes: Any) -> "State":
        return replace(self, **changes)


@dataclass(frozen=True)
class FitConfig:
    """L-BFGS settings for :func:`fit_map`."""

    max_iter: int = 300
    ftol: float = 1e-10
    gtol: float = 1e-6


@dataclass(frozen=True)
class FitResult:
    """Outcome of a MAP fit."""

    state: State
    logp: float
    n_iter: int
    converged: bool
    included: np.ndarray


class NovelModel:
    """Thin numpy facade over one ``lppr_py.NovelModel``."""

    def __init__(
        self,
        core: Any,
        residual: np.ndarray | None = None,
        size_factor: np.ndarray | None = None,
        treated: np.ndarray | None = None,
    ) -> None:
        self._core = core
        self._state_cls = core_module().NovelState
        self._residual = residual
        self._size_factor = size_factor
        self._treated = treated
        self.n_cells = core.n_cells
        self.n_genes = core.n_genes
        self.n_novel = core.n_novel
        self.n_baseline = core.n_baseline
        self.n_types = core.n_types
        self.baseline_rank = core.baseline_rank

    def data(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ``(residual, size_factor, treated)`` arrays the model was built from."""
        if self._residual is None or self._size_factor is None or self._treated is None:
            raise ValueError("this model was built without data arrays")
        return self._residual, self._size_factor, self._treated

    def _core_state(self, state: State) -> Any:
        return self._state_cls(
            a=np.asarray(state.a, dtype=float).ravel().tolist(),
            v=np.asarray(state.v, dtype=float).ravel().tolist(),
            phi=float(state.phi),
            nu0=np.asarray(state.nu0, dtype=float).ravel().tolist(),
            gamma1=np.asarray(state.gamma1, dtype=float).ravel().tolist(),
            beta=np.asarray(state.beta, dtype=float).ravel().tolist(),
            log_tau_gamma1=float(state.log_tau_gamma1),
            log_tau_beta=float(state.log_tau_beta),
        )

    def d_h(self, a: np.ndarray, included: np.ndarray | None = None) -> np.ndarray:
        """Novel loadings; excluded entries are identically zero."""
        if included is None:
            included = np.ones((self.n_novel, self.n_genes), dtype=bool)
        flat = self._core.d_h(
            np.asarray(a, dtype=float).ravel().tolist(),
            np.asarray(included, dtype=bool).ravel().tolist(),
        )
        return np.asarray(flat).reshape(self.n_novel, self.n_genes)

    def inclusion_probabilities(self) -> np.ndarray:
        """Prior inclusion probability of each gene (shared by programmes)."""
        return np.asarray(self._core.inclusion_probabilities())

    @property
    def novelty_slab(self) -> float:
        """Slab scale of the novelty prior."""
        return float(self._core.novelty_slab())

    def dirichlet_mean(
        self,
        nu0: np.ndarray,
        gamma1: np.ndarray,
        beta: np.ndarray,
        baseline_usage: np.ndarray,
        cell_type: np.ndarray,
    ) -> np.ndarray:
        flat = self._core.dirichlet_mean(
            np.asarray(nu0).ravel().tolist(),
            np.asarray(gamma1).ravel().tolist(),
            np.asarray(beta).ravel().tolist(),
            np.asarray(baseline_usage).ravel().tolist(),
            np.asarray(cell_type, dtype=int).ravel().tolist(),
        )
        return np.asarray(flat).reshape(self.n_cells, self.n_novel)

    def logp(
        self,
        state: State,
        cell_type: np.ndarray,
        baseline_usage: np.ndarray,
        included: np.ndarray,
    ) -> float:
        return float(
            self._core.logp(
                self._core_state(state),
                np.asarray(cell_type, dtype=int).ravel().tolist(),
                np.asarray(baseline_usage).ravel().tolist(),
                np.asarray(included, dtype=bool).ravel().tolist(),
            )
        )

    def logp_grad(
        self,
        state: State,
        cell_type: np.ndarray,
        baseline_usage: np.ndarray,
        included: np.ndarray,
    ) -> tuple[float, State]:
        value, grad = self._core.logp_grad(
            self._core_state(state),
            np.asarray(cell_type, dtype=int).ravel().tolist(),
            np.asarray(baseline_usage).ravel().tolist(),
            np.asarray(included, dtype=bool).ravel().tolist(),
        )
        return float(value), State(
            a=np.asarray(grad.a).reshape(self.n_novel, self.n_genes),
            v=np.asarray(grad.v).reshape(self.n_cells, self.n_novel),
            phi=float(grad.phi),
            nu0=np.asarray(grad.nu0),
            gamma1=np.asarray(grad.gamma1).reshape(self.n_types, self.n_novel),
            beta=np.asarray(grad.beta).reshape(self.n_baseline, self.n_novel),
            log_tau_gamma1=float(grad.log_tau_gamma1),
            log_tau_beta=float(grad.log_tau_beta),
        )


def model_from_arrays(
    *,
    residual: np.ndarray,
    size_factor: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    n_novel: int,
    n_types: int,
    priors: NovelPriors,
) -> NovelModel:
    """Build the kernel from numpy arrays.

    ``residual`` is ``C x G``, ``size_factor`` is ``C``, ``treated`` is a
    boolean mask of length ``C`` and ``h0`` is ``K x G``.
    """
    residual = np.asarray(residual, dtype=float)
    core = core_module()
    inner = core.NovelModel(
        residual=residual.ravel().tolist(),
        n_genes=residual.shape[1],
        size_factor=np.asarray(size_factor, dtype=float).ravel().tolist(),
        treated=np.asarray(treated, dtype=bool).ravel().tolist(),
        h0=np.asarray(h0, dtype=float).ravel().tolist(),
        n_baseline=np.asarray(h0).shape[0],
        n_novel=n_novel,
        n_types=n_types,
        dirichlet_concentration=priors.dirichlet_concentration,
        novelty_pi0=priors.novelty_pi0,
        novelty_slab=priors.novelty_slab,
        novelty_kappa=priors.novelty_kappa,
        phi_log_mean=priors.phi_log_mean,
        phi_log_sd=priors.phi_log_sd,
        nu0_sd=priors.nu0_sd,
        nu0_shift_sd=priors.nu0_shift_sd,
        tau_shape=priors.tau_shape,
        tau_rate=priors.tau_rate,
    )
    return NovelModel(inner, residual, size_factor, np.asarray(treated, dtype=bool))


def initial_state_from_residual(
    residual: np.ndarray,
    treated: np.ndarray,
    h0: np.ndarray,
    n_novel: int,
    n_types: int,
    rng: np.random.Generator,
    *,
    scale: float = 0.1,
) -> State:
    """A feasible, truth-free starting point from NMF on the residual.

    Non-negative factorisation gives loadings that vanish where the
    residual vanishes, so the projected loadings stay non-negative and the
    mean stays feasible.  ``scale`` sets the initial loading magnitude.
    """
    from lppr_dag.sequential import nmf

    residual = np.asarray(residual, dtype=float)
    treated = np.asarray(treated, dtype=bool)
    h0 = np.asarray(h0, dtype=float)
    n_genes = residual.shape[1]
    w, h = nmf(
        residual[treated],
        n_novel,
        n_iter=100,
        seed=int(rng.integers(1 << 31)),
    )
    # Genes with no residual mass carry no novel loading; keeping a
    # numerical floor there would break the non-negative mean.
    h[:, residual[treated].sum(axis=0) == 0.0] = 0.0
    q, _ = np.linalg.qr(h0.T)
    a = scale * 10.0 * (h @ (np.eye(n_genes) - q @ q.T))
    # Do not start with a numerically vanishing mean where counts exist:
    # the negative-binomial gradient scales like 1 / mu.
    support = residual[treated].sum(axis=0) > 0.0
    a[:, support] = np.maximum(a[:, support], 1e-2)
    w = np.maximum(w, 1e-12)
    w /= w.sum(axis=1, keepdims=True)
    v = np.zeros((residual.shape[0], n_novel))
    v[treated] = w
    return State(
        a=a,
        v=v,
        phi=2.0,
        nu0=np.zeros(n_novel),
        gamma1=np.zeros((n_types, n_novel)),
        beta=np.zeros((h0.shape[0], n_novel)),
        log_tau_gamma1=0.0,
        log_tau_beta=0.0,
    )


def _softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    out = exp / exp.sum(axis=1, keepdims=True)
    # The Dirichlet density needs strictly positive usage; a saturated
    # softmax would otherwise underflow an entry to exactly zero.
    out = np.maximum(out, 1e-12)
    return out / out.sum(axis=1, keepdims=True)


def _fit_once(
    model: NovelModel,
    init: State,
    cell_type: np.ndarray,
    baseline_usage: np.ndarray,
    included: np.ndarray,
    config: FitConfig,
) -> FitResult:
    """One gradient-ascent run with the inclusion mask held fixed."""
    config = config
    cell_type = np.asarray(cell_type, dtype=int)
    baseline_usage = np.asarray(baseline_usage, dtype=float)
    included = np.asarray(included, dtype=bool)
    # Structural zeros identify the untreated cells: every other row is on
    # the simplex and therefore has a positive entry.
    treated = init.v.sum(axis=1) > 0.0
    n_treated = int(treated.sum())
    if not np.isfinite(model.logp(init, cell_type, baseline_usage, included)):
        raise ValueError("initial state is not feasible: the log density is -inf")

    n_novel, n_genes = model.n_novel, model.n_genes
    n_types, n_baseline = model.n_types, model.n_baseline
    shapes = {
        "a": (n_novel, n_genes),
        "z": (n_treated, n_novel),
        "log_phi": (1,),
        "nu0": (n_novel,),
        "gamma1": (n_types, n_novel),
        "beta": (n_baseline, n_novel),
        "log_tau_gamma1": (1,),
        "log_tau_beta": (1,),
    }
    offsets = {}
    start = 0
    for key, shape in shapes.items():
        size = int(np.prod(shape))
        offsets[key] = (start, start + size)
        start += size

    def unpack(theta: np.ndarray) -> State:
        a = theta[slice(*offsets["a"])].reshape(shapes["a"])
        z = theta[slice(*offsets["z"])].reshape(shapes["z"])
        log_phi = theta[slice(*offsets["log_phi"])][0]
        nu0 = theta[slice(*offsets["nu0"])]
        gamma1 = theta[slice(*offsets["gamma1"])].reshape(shapes["gamma1"])
        beta = theta[slice(*offsets["beta"])].reshape(shapes["beta"])
        log_tau_gamma1 = theta[slice(*offsets["log_tau_gamma1"])][0]
        log_tau_beta = theta[slice(*offsets["log_tau_beta"])][0]
        v = np.zeros((model.n_cells, n_novel))
        v[treated] = _softmax(z)
        return State(
            a=a,
            v=v,
            phi=float(np.exp(log_phi)),
            nu0=nu0,
            gamma1=gamma1,
            beta=beta,
            log_tau_gamma1=float(log_tau_gamma1),
            log_tau_beta=float(log_tau_beta),
        )

    theta0 = np.concatenate(
        [
            init.a.ravel(),
            np.log(np.clip(init.v[treated], 1e-12, None)).ravel(),
            [np.log(init.phi)],
            init.nu0.ravel(),
            init.gamma1.ravel(),
            init.beta.ravel(),
            [init.log_tau_gamma1],
            [init.log_tau_beta],
        ]
    )

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        state = unpack(theta)
        value, grad = model.logp_grad(state, cell_type, baseline_usage, included)
        if not np.isfinite(value):
            # A finite penalty keeps L-BFGS on the feasible side; the
            # initial point is checked to be feasible before we start.
            return 1e300, np.zeros_like(theta)
        v = state.v[treated]
        grad_v = grad.v[treated]
        weighted = (grad_v * v).sum(axis=1, keepdims=True)
        grad_z = v * (grad_v - weighted)
        grad_log_phi = np.array([grad.phi * state.phi])
        grad_theta = np.concatenate(
            [
                grad.a.ravel(),
                grad_z.ravel(),
                grad_log_phi,
                grad.nu0.ravel(),
                grad.gamma1.ravel(),
                grad.beta.ravel(),
                [grad.log_tau_gamma1],
                [grad.log_tau_beta],
            ]
        )
        return -value, -grad_theta

    initial_value = -objective(theta0)[0]
    result = minimize(
        objective,
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": config.max_iter,
            "ftol": config.ftol,
            "gtol": config.gtol,
        },
    )
    if np.isfinite(result.fun) and result.fun < 1e299:
        theta = result.x
        value = -float(result.fun)
        converged = bool(result.success)
        n_iter = int(result.nit)
    else:
        # The line search ended on an infeasible point: keep the start.
        theta = theta0
        value = float(initial_value)
        converged = False
        n_iter = 0

    # The joint line search can stall on the feasibility boundary of the
    # negative-binomial mean, which leaves the scalar dispersion far from its
    # optimum even though only the loadings are constrained.  Profile
    # log(phi) exactly at the end: it is one-dimensional and does not change
    # the mean, so this is a cheap coordinate-ascent step no matter where the
    # loading blocks stopped.
    lo, hi = offsets["log_phi"]
    log_phi = theta[lo]
    phi_result = minimize_scalar(
        lambda x: objective(np.concatenate([theta[:lo], [x], theta[hi:]]))[0],
        bounds=(log_phi - 4.0, log_phi + 4.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    if np.isfinite(phi_result.fun) and phi_result.fun < 1e299:
        candidate = theta.copy()
        candidate[lo] = phi_result.x
        candidate_value = -float(phi_result.fun)
        if candidate_value > value:
            theta = candidate
            value = candidate_value

    return FitResult(
        state=unpack(theta),
        logp=float(value),
        n_iter=n_iter,
        converged=converged,
        included=np.asarray(included, dtype=bool),
    )


def posterior_inclusion(
    d_h: np.ndarray,
    pi: np.ndarray,
    slab_scale: float,
    spike_scale: float,
) -> np.ndarray:
    """Posterior inclusion probability of each entry under a narrow spike.

    The kernel makes the spike an exact point mass, so a hard-EM update needs
    a width for the spike to decide whether an entry should re-enter.  This
    is the usual spike-and-slab posterior odds with a Gaussian spike of
    ``spike_scale``.
    """
    d_h = np.asarray(d_h, dtype=float)
    pi = np.broadcast_to(np.asarray(pi, dtype=float), d_h.shape)
    if not (0.0 < slab_scale and 0.0 < spike_scale):
        raise ValueError("slab_scale and spike_scale must be positive")
    if np.any(pi <= 0.0) or np.any(pi >= 1.0):
        raise ValueError("pi must be strictly between 0 and 1")
    log_slab = -0.5 * np.log(2.0 * np.pi * slab_scale**2) - 0.5 * d_h**2 / slab_scale**2
    log_spike = -0.5 * np.log(2.0 * np.pi * spike_scale**2) - 0.5 * d_h**2 / spike_scale**2
    log_odds = np.log(pi / (1.0 - pi)) + log_slab - log_spike
    return 1.0 / (1.0 + np.exp(-log_odds))


def _feasible_mask(
    model: NovelModel,
    state: State,
    current: np.ndarray,
    proposed: np.ndarray,
    posterior: np.ndarray,
) -> np.ndarray:
    """Re-include entries until the masked mean is a valid NB mean.

    A hard spike can zero every loading at a gene that still has counts, which
    makes the density identically zero.  Candidate exclusions are re-included
    in decreasing posterior order until the mean is non-negative and positive
    wherever a count is observed.  The current mask is feasible, so the
    procedure always terminates.
    """

    def feasible(mask: np.ndarray) -> bool:
        d_h = model.d_h(state.a, mask)
        residual, size_factor, treated = model.data()
        mu = size_factor[:, None] * (state.v @ d_h)
        mu = mu[treated]
        residual = residual[treated]
        return not np.any(mu < 0.0) and not np.any((mu == 0.0) & (residual > 0.0))

    mask = proposed.copy()
    if feasible(mask):
        return mask
    candidates = np.flatnonzero(current & ~mask)
    order = candidates[np.argsort(posterior.ravel()[candidates])[::-1]]
    for index in order:
        mask.ravel()[index] = True
        if feasible(mask):
            return mask
    return current


def fit_map(
    model: NovelModel,
    init: State,
    cell_type: np.ndarray,
    baseline_usage: np.ndarray,
    included: np.ndarray,
    config: FitConfig | None = None,
    *,
    update_inclusion: bool = False,
    spike_scale: float = 0.1,
    n_em: int = 3,
) -> FitResult:
    """Maximise the joint density from ``init`` with L-BFGS-B.

    The start must be feasible: the negative-binomial mean has to be
    non-negative wherever a count is observed, and the usage rows on the
    simplex.  Infeasible starts raise ``ValueError`` because the density is
    ``-inf`` there and no gradient exists.

    The optimiser works on the unconstrained coordinates ``(A, Z, log phi,
    nu0, gamma1, Beta)`` and receives the analytic gradient chained through
    the softmax of ``V`` and the exponential of ``phi``.  Infeasible trial
    points are scored with a large finite penalty so the line search stays in
    the support of the density.

    With ``update_inclusion`` the spike-and-slab indicators are re-estimated
    between gradient runs by hard EM: an entry is included when its posterior
    odds under a spike of width ``spike_scale`` exceed one half.  Because the
    prior inclusion probability depends on the gene's baseline loading, this
    makes the novelty prior affect the fit rather than only the constant
    terms of the density.

    Raises
    ------
    ValueError
        If ``init`` is infeasible.
    """
    config = config or FitConfig()
    included = np.asarray(included, dtype=bool).copy()
    result = _fit_once(model, init, cell_type, baseline_usage, included, config)
    if not update_inclusion:
        return result
    slab = model.novelty_slab
    for _ in range(max(n_em - 1, 0)):
        d_h = model.d_h(result.state.a, included)
        pi = np.broadcast_to(model.inclusion_probabilities(), d_h.shape)
        posterior = posterior_inclusion(d_h, pi, slab, spike_scale)
        updated = _feasible_mask(model, result.state, included, posterior > 0.5, posterior)
        if np.array_equal(updated, included):
            break
        included = updated
        result = _fit_once(
            model, result.state, cell_type, baseline_usage, included, config
        )
    return FitResult(
        state=result.state,
        logp=result.logp,
        n_iter=result.n_iter,
        converged=result.converged,
        included=included,
    )
