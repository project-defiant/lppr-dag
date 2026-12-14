"""Structural effects of perturbation, donor and cell type on programme usage.

This is stage 3 of the LPPR-DAG: the compositional usage regression

    U[c, :] ~ Dirichlet(alpha0 * softmax(
        mu0 + gamma[:, t[c]] + delta[d[c], p[c], :] + b[c] . zeta))

with a hierarchical donor effect ``delta[d, p, k] ~ Normal(0, tau_d^2)`` and a
marker-anchored cell-type effect (``gamma[k, t]`` is a structural zero when
programme ``k`` is not a marker of cell type ``t``).

The numerical kernel is the native extension :mod:`lppr_dag._core`; the
:class:`StructuralModel` wrapper only validates shapes and converts between
NumPy arrays and the dictionaries the extension expects.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

try:  # pragma: no cover - the import guard is exercised only without a build
    from . import _core
except ImportError:  # pragma: no cover
    _core = None


def _require_core():
    if _core is None:  # pragma: no cover
        raise RuntimeError(
            "the native extension is not built; run `uv sync` (maturin) first"
        )
    return _core


def _as_1d(values, dtype, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    return array


class StructuralModel:
    """Structural-effects model over a usage matrix and its design.

    Parameters
    ----------
    y : array-like, shape (n, k)
        Programme usage per cell; every row must be a strictly positive
        composition.
    donor, pert, cell_type : array-like of int, shape (n,)
        Design labels of every cell.
    marker_mask : array-like of bool, shape (k, n_cell_type)
        ``marker_mask[j, t]`` is true when programme ``j`` is a marker of cell
        type ``t``; ``gamma[j, t]`` is a structural zero elsewhere.
    covariates : array-like, shape (n, q), optional
        Batch covariates.
    n_donor, n_pert, n_cell_type : int, optional
        Number of levels; inferred as ``max(label) + 1`` when omitted.
    prior : mapping, optional
        Structural hyperpriors, resolved against
        :meth:`prior_defaults`: ``tau_mu0`` (sd of ``mu0``), ``tau_gamma``
        (sd of the marker-anchored ``gamma``), ``tau_zeta`` (sd of ``zeta``),
        ``tau_d_scale`` (half-Normal scale of the donor scale ``tau_d``),
        ``log_alpha0_mean`` and ``log_alpha0_sd`` (location and spread of the
        ``log alpha0`` prior). Unknown names raise; every value reaches the
        NUTS target.
    """

    def __init__(
        self,
        y,
        donor,
        pert,
        cell_type,
        marker_mask,
        covariates=None,
        n_donor: int | None = None,
        n_pert: int | None = None,
        n_cell_type: int | None = None,
        prior: Mapping[str, float] | None = None,
    ) -> None:
        y = np.asarray(y, dtype=float)
        if y.ndim != 2 or y.shape[1] < 2:
            raise ValueError(f"y must be (n, k) with k >= 2, got shape {y.shape}")
        self.y = y
        self.n, self.k = y.shape
        self.donor = _as_1d(donor, int, "donor")
        self.pert = _as_1d(pert, int, "pert")
        self.cell_type = _as_1d(cell_type, int, "cell_type")
        for name, labels in (
            ("donor", self.donor),
            ("pert", self.pert),
            ("cell_type", self.cell_type),
        ):
            if labels.shape != (self.n,):
                raise ValueError(
                    f"{name} must have shape ({self.n},), got {labels.shape}"
                )
        self.marker_mask = np.asarray(marker_mask, dtype=bool)
        self.n_donor = int(n_donor if n_donor is not None else self.donor.max() + 1)
        self.n_pert = int(n_pert if n_pert is not None else self.pert.max() + 1)
        self.n_cell_type = int(
            n_cell_type if n_cell_type is not None else self.cell_type.max() + 1
        )
        if self.marker_mask.shape != (self.k, self.n_cell_type):
            raise ValueError(
                f"marker_mask must be ({self.k}, {self.n_cell_type}), "
                f"got {self.marker_mask.shape}"
            )
        if covariates is None:
            self.covariates = np.zeros((self.n, 0))
        else:
            self.covariates = np.asarray(covariates, dtype=float)
            if self.covariates.ndim != 2 or self.covariates.shape[0] != self.n:
                raise ValueError(
                    "covariates must be (n, q), got "
                    f"{self.covariates.shape} for n = {self.n}"
                )
        self._data = {
            "y": self.y.ravel().tolist(),
            "k": self.k,
            "donor": self.donor.tolist(),
            "n_donor": self.n_donor,
            "pert": self.pert.tolist(),
            "n_pert": self.n_pert,
            "cell_type": self.cell_type.tolist(),
            "n_cell_type": self.n_cell_type,
            "covariates": self.covariates.ravel().tolist(),
            "n_covariate": self.covariates.shape[1],
            "marker_mask": self.marker_mask.ravel().tolist(),
        }
        self.prior = self._resolve_prior(prior)

    # -- hyperpriors -------------------------------------------------------

    @classmethod
    def prior_defaults(cls) -> dict[str, float]:
        """Every structural hyperprior with its default value."""
        return {
            str(name): float(value)
            for name, value in _require_core().structural_prior_defaults().items()
        }

    @classmethod
    def _resolve_prior(
        cls, prior: Mapping[str, float] | None
    ) -> dict[str, float]:
        overrides = dict(prior) if prior else None
        resolved = _require_core().structural_prior_defaults(overrides)
        return {str(name): float(value) for name, value in resolved.items()}

    # -- parameter dictionaries -------------------------------------------

    def zeros_params(self) -> dict[str, Any]:
        """All-zero effects with ``tau_d = 1`` and ``alpha0 = 1``."""
        return {
            "mu0": np.zeros(self.k),
            "gamma": np.zeros((self.k, self.n_cell_type)),
            "delta": np.zeros((self.n_donor * self.n_pert, self.k)),
            "log_tau_d": 0.0,
            "zeta": np.zeros((self.covariates.shape[1], self.k)),
            "log_alpha0": 0.0,
        }

    def _params_dict(self, params: Mapping[str, Any]) -> dict[str, Any]:
        full = self.zeros_params()
        full.update(params)
        return {
            "mu0": np.asarray(full["mu0"], dtype=float).ravel().tolist(),
            "gamma": np.asarray(full["gamma"], dtype=float).ravel().tolist(),
            "delta": np.asarray(full["delta"], dtype=float).ravel().tolist(),
            "log_tau_d": float(full["log_tau_d"]),
            "zeta": np.asarray(full["zeta"], dtype=float).ravel().tolist(),
            "log_alpha0": float(full["log_alpha0"]),
        }

    def _from_native(self, out: Mapping[str, Any]) -> dict[str, Any]:
        result = dict(out)
        for key, shape in (
            ("mu0", (self.k,)),
            ("gamma", (self.k, self.n_cell_type)),
            ("delta", (self.n_donor * self.n_pert, self.k)),
            ("zeta", (self.covariates.shape[1], self.k)),
        ):
            if key in result:
                result[key] = np.asarray(result[key], dtype=float).reshape(shape)
        for key in ("log_tau_d", "log_alpha0", "logp", "divergences", "step_size"):
            if key in result:
                result[key] = float(result[key])
        return result

    # -- native calls ------------------------------------------------------

    @property
    def param_dim(self) -> int:
        """Number of free parameters (the NUTS dimension)."""
        return int(_require_core().param_dim(self._data))

    def identifiability(self) -> dict[str, Any]:
        """Rank, connected components and null-space dimensions of the design."""
        return dict(_require_core().identifiability_report(self._data))

    def pack(self, params: Mapping[str, Any]) -> np.ndarray:
        """Map a parameter dictionary to the unconstrained vector."""
        return np.asarray(
            _require_core().pack(self._data, self._params_dict(params)), dtype=float
        )

    def unpack(self, vector) -> dict[str, Any]:
        """Map an unconstrained vector to a parameter dictionary."""
        return self._from_native(
            _require_core().unpack(self._data, np.asarray(vector, dtype=float).tolist())
        )

    def logp_grad(self, params: Mapping[str, Any]) -> tuple[float, np.ndarray]:
        """Joint log density and gradient in the unconstrained coordinates."""
        logp, grad = _require_core().logp_grad(
            self._data, self._params_dict(params), self.prior
        )
        return float(logp), np.asarray(grad, dtype=float)

    def map_fit(
        self,
        init: Mapping[str, Any] | None = None,
        steps: int = 2000,
        learning_rate: float = 0.05,
    ) -> dict[str, Any]:
        """Maximum a posteriori fit with Adam."""
        init = self.zeros_params() if init is None else init
        return self._from_native(
            _require_core().map_fit(
                self._data, self._params_dict(init), steps, learning_rate, self.prior
            )
        )

    def sample(
        self,
        init: Mapping[str, Any] | None = None,
        draws: int = 100,
        warmup: int = 100,
        seed: int = 0,
        target_accept: float = 0.8,
    ) -> dict[str, Any]:
        """Draw from the posterior with NUTS."""
        init = self.zeros_params() if init is None else init
        out = _require_core().sample(
            self._data,
            self._params_dict(init),
            draws,
            warmup,
            seed,
            target_accept,
            self.prior,
        )
        out = dict(out)
        n_draws = int(out.pop("n_draws"))
        k = int(out.pop("k"))
        n_ct = int(out.pop("n_cell_type"))
        out["mu0"] = np.asarray(out["mu0"], dtype=float).reshape(n_draws, k)
        out["gamma"] = np.asarray(out["gamma"], dtype=float).reshape(
            n_draws, k, n_ct
        )
        out["delta"] = np.asarray(out["delta"], dtype=float).reshape(
            n_draws, self.n_donor * self.n_pert, k
        )
        out["zeta"] = np.asarray(out["zeta"], dtype=float).reshape(
            n_draws, self.covariates.shape[1], k
        )
        out["log_tau_d"] = np.asarray(out["log_tau_d"], dtype=float)
        out["log_alpha0"] = np.asarray(out["log_alpha0"], dtype=float)
        out["divergences"] = int(out["divergences"])
        out["step_size"] = float(out["step_size"])
        return out

    def sample_prior(self, seed: int = 0) -> dict[str, Any]:
        """Draw a parameter set from the runtime prior."""
        return self._from_native(
            _require_core().sample_prior(self._data, seed, self.prior)
        )

    def simulate_usage(self, params: Mapping[str, Any], seed: int = 0) -> np.ndarray:
        """Draw a usage matrix from the Dirichlet likelihood at ``params``."""
        return np.asarray(
            _require_core().simulate_usage(
                self._data, self._params_dict(params), seed
            ),
            dtype=float,
        )
