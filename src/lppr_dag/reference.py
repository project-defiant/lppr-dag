"""NumPy and NumPyro reference implementation of the baseline programme model.

This mirrors the Rust kernel in ``crates/dag-core`` one for one, in the same
unconstrained coordinates:

``u_free`` (n x k-1), ``gamma`` (k x t), ``zeta`` (k x b), ``mu0`` (k),
``phi0`` (k), ``psi0`` (k x a), ``eps0`` (k x g), ``log_phi`` (scalar).

It exists so the Rust density and gradient can be validated against an
independent implementation, and so the model can be fitted with NumPyro.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln  # type: ignore[import-untyped]


@dataclass(frozen=True)
class Prior:
    """Prior hyper-parameters, matching ``dag_core::BaselinePrior``.

    ``annotation_sd`` is the slab sd of the annotation weights; it belongs to
    the annotation term in Rust and is carried here so the reference density
    and the prior draw use the same scale.
    """

    alpha0: float = 1.0
    mu0_sd: float = 1.0
    gamma_sd: float = 1.0
    zeta_sd: float = 1.0
    phi0_sd: float = 1.0
    eps0_pi: float = 0.1
    eps0_spike: float = 0.05
    eps0_slab: float = 0.5
    eps0_tau0: float = 0.5
    eps0_slab_cap: float = 1.0
    eps0_slab_sd: float = 1.0
    log_phi_mean: float = float(np.log(2.0))
    log_phi_sd: float = 1.0
    annotation_sd: float = 1.0


@dataclass
class ControlData:
    """Control-cell inputs of the baseline model."""

    counts: np.ndarray  # n x g
    size_factors: np.ndarray  # n
    cell_type: np.ndarray  # n
    n_cell_type: int
    k: int
    donor: np.ndarray | None = None
    batch: np.ndarray | None = None  # n x b
    annotations: np.ndarray | None = None  # g x a

    def __post_init__(self) -> None:
        self.counts = np.asarray(self.counts, dtype=np.float64)
        self.size_factors = np.asarray(self.size_factors, dtype=np.float64)
        self.cell_type = np.asarray(self.cell_type, dtype=np.int64)
        if self.donor is None:
            self.donor = np.zeros(self.counts.shape[0], dtype=np.int64)
        else:
            self.donor = np.asarray(self.donor, dtype=np.int64)
        if self.batch is None or self.batch.size == 0:
            self.batch = np.zeros((self.counts.shape[0], 0))
        else:
            self.batch = np.asarray(self.batch, dtype=np.float64)
        if self.annotations is not None:
            self.annotations = np.asarray(self.annotations, dtype=np.float64)
        if self.counts.ndim != 2:
            raise ValueError("counts must be n_cells x n_genes")
        if self.counts.shape[0] != self.size_factors.size:
            raise ValueError("size_factors must have one entry per cell")
        if self.cell_type.size != self.counts.shape[0]:
            raise ValueError("cell_type must have one entry per cell")

    @property
    def n(self) -> int:
        return self.counts.shape[0]

    @property
    def g(self) -> int:
        return self.counts.shape[1]

    @property
    def t(self) -> int:
        return self.n_cell_type

    @property
    def b(self) -> int:
        return self.batch.shape[1]

    @property
    def a(self) -> int:
        return 0 if self.annotations is None else self.annotations.shape[1]


BLOCKS = ("u_free", "gamma", "zeta", "mu0", "phi0", "psi0", "eps0", "log_phi")


def block_sizes(data: ControlData) -> dict[str, int]:
    """Number of unconstrained coordinates in each block."""
    n, g, k, t, b, a = data.n, data.g, data.k, data.t, data.b, data.a
    return {
        "u_free": n * (k - 1),
        "gamma": (k - 1) * (t - 1),
        "zeta": k * b,
        "mu0": k - 1,
        "phi0": k - 1,
        "psi0": k * a,
        "eps0": (k - 1) * g,
        "log_phi": 1,
    }


def dim(data: ControlData) -> int:
    """Dimension of the unconstrained parameter vector."""
    return sum(block_sizes(data).values())


def eps0_aux_size(data: ControlData, eps0_prior: str) -> int:
    """Auxiliary shrinkage coordinates of an ``eps0`` prior variant.

    The horseshoe samples one local scale per free ``eps0`` entry and one
    global scale; the marginalised indicator samples the slab scale only.
    """
    if eps0_prior == "spike-slab":
        return 0
    if eps0_prior == "regularised-horseshoe":
        return (data.k - 1) * data.g + 1
    if eps0_prior == "marginalised-indicator":
        return 1
    raise ValueError(f"unknown eps0_prior {eps0_prior!r}")


def variant_block_sizes(
    data: ControlData,
    *,
    dispersion: str = "scalar",
    fixed_u: np.ndarray | None = None,
    eps0_prior: str = "spike-slab",
) -> dict[str, int]:
    """Block sizes of a geometry variant.

    ``fixed_u`` removes the usage block; ``dispersion="per-programme"``
    appends ``k - 1`` centred log-dispersion contrasts; ``eps0_prior``
    appends its auxiliary shrinkage coordinates after ``eps0``.
    """
    base = block_sizes(data)
    if fixed_u is not None:
        base["u_free"] = 0
    sizes: dict[str, int] = {}
    for name in BLOCKS:
        sizes[name] = base[name]
        if name == "eps0":
            sizes["eps0_aux"] = eps0_aux_size(data, eps0_prior)
    sizes["phi_prog"] = data.k - 1 if dispersion == "per-programme" else 0
    return sizes


def dim_variant(
    data: ControlData,
    *,
    dispersion: str = "scalar",
    fixed_u: np.ndarray | None = None,
    eps0_prior: str = "spike-slab",
) -> int:
    """Dimension of the unconstrained vector of a geometry variant."""
    return sum(
        variant_block_sizes(
            data, dispersion=dispersion, fixed_u=fixed_u, eps0_prior=eps0_prior
        ).values()
    )


def unpack_variant(
    theta: np.ndarray,
    data: ControlData,
    *,
    dispersion: str = "scalar",
    fixed_u: np.ndarray | None = None,
    eps0_prior: str = "spike-slab",
) -> dict[str, np.ndarray]:
    """Split the unconstrained vector of a geometry variant into its blocks."""
    theta = np.asarray(theta, dtype=np.float64)
    sizes = variant_block_sizes(
        data, dispersion=dispersion, fixed_u=fixed_u, eps0_prior=eps0_prior
    )
    total = sum(sizes.values())
    if theta.shape != (total,):
        raise ValueError(f"theta must have shape ({total},), got {theta.shape}")
    n, g, k, t, b, a = data.n, data.g, data.k, data.t, data.b, data.a
    shapes = {
        "u_free": (n, k - 1),
        "gamma": (k - 1, t - 1),
        "zeta": (k, b),
        "mu0": (k - 1,),
        "phi0": (k - 1,),
        "psi0": (k, a),
        "eps0": (k - 1, g),
        "eps0_aux": (eps0_aux_size(data, eps0_prior),),
        "log_phi": (),
        "phi_prog": (k - 1,),
    }
    out: dict[str, np.ndarray] = {}
    i = 0
    for name, size in sizes.items():
        shape = shapes[name]
        count = int(np.prod(shape)) if shape else 1
        if size == 0:
            out[name] = np.zeros((0,))
            continue
        out[name] = theta[i : i + count].reshape(shape)
        i += count
    return out


def unpack(theta: np.ndarray, data: ControlData) -> dict[str, np.ndarray]:
    """Split the unconstrained vector into named arrays."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (dim(data),):
        raise ValueError(f"theta must have shape ({dim(data)},), got {theta.shape}")
    n, g, k, t, b, a = data.n, data.g, data.k, data.t, data.b, data.a
    shapes = {
        "u_free": (n, k - 1),
        "gamma": (k - 1, t - 1),
        "zeta": (k, b),
        "mu0": (k - 1,),
        "phi0": (k - 1,),
        "psi0": (k, a),
        "eps0": (k - 1, g),
        "log_phi": (),
    }
    out: dict[str, np.ndarray] = {}
    i = 0
    for name in BLOCKS:
        size = int(np.prod(shapes[name])) if shapes[name] else 1
        out[name] = theta[i : i + size].reshape(shapes[name])
        i += size
    return out


def pack(params: dict[str, np.ndarray], data: ControlData) -> np.ndarray:
    """Flatten named arrays into the unconstrained vector."""
    return np.concatenate([np.asarray(params[name]).reshape(-1) for name in BLOCKS])


def expand_sum_zero(free: np.ndarray, n: int) -> np.ndarray:
    """Expand ``n - 1`` free coordinates to an ``n``-vector summing to zero."""
    free = np.asarray(free, dtype=np.float64)
    out = np.zeros(n)
    out[: free.size] = free
    if n > 1:
        out[n - 1] = -np.sum(free)
    return out


def expand_gamma(free: np.ndarray, k: int, t: int) -> np.ndarray:
    """Expand ``(k-1) x (t-1)`` free effects to a double-centred ``k x t``."""
    gamma = np.zeros((k, t))
    gamma[: k - 1, : t - 1] = free
    gamma[: k - 1, t - 1] = -gamma[: k - 1, : t - 1].sum(axis=1)
    gamma[k - 1, :] = -gamma[: k - 1, :].sum(axis=0)
    return gamma


def expand_eps0(eps0_free: np.ndarray, k: int) -> np.ndarray:
    """Expand the free residuals to the k x g matrix with zero-sum columns.

    The per-gene shift of the H0 logits is a gauge direction of the
    likelihood, so the last programme row is minus the sum of the others.
    """
    eps0_free = np.asarray(eps0_free, dtype=np.float64)
    if k == 1:
        return np.zeros((1, eps0_free.shape[1]))
    return np.concatenate([eps0_free, -eps0_free.sum(axis=0, keepdims=True)], axis=0)


def softmax(x: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def normal_logp(x: np.ndarray | float, sd: float) -> np.ndarray | float:
    """Log density of a zero-mean Normal."""
    return -0.5 * (np.asarray(x) / sd) ** 2 - np.log(sd * np.sqrt(2.0 * np.pi))


def spike_slab_logp(x: np.ndarray, pi: float, spike: float, slab: float) -> np.ndarray:
    """Log density of ``(1-pi) N(0, spike^2) + pi N(0, slab^2)``."""
    log_spike = np.log1p(-pi) + normal_logp(x, spike)
    log_slab = np.log(pi) + normal_logp(x, slab)
    return np.logaddexp(log_spike, log_slab)


def half_cauchy_logp_log(x: np.ndarray | float, scale: float) -> np.ndarray | float:
    """Half-Cauchy(0, scale) log density in log-scale coordinates.

    Includes the Jacobian ``x`` of ``log x``, matching the Rust kernel.
    """
    x = np.asarray(x, dtype=np.float64)
    ratio2 = (x / scale) ** 2
    return (
        np.log(2.0 / np.pi) - np.log(scale) - np.log1p(ratio2) + np.log(x)
    )


def neg_binomial_logpmf(y: np.ndarray, mean: np.ndarray, concentration: float) -> np.ndarray:
    """Negative-binomial log pmf with a mean parameterisation."""
    mean = np.asarray(mean, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    phi = concentration
    out = (
        gammaln(y + phi)
        - gammaln(phi)
        - gammaln(y + 1.0)
        + phi * (np.log(phi) - np.log(phi + mean))
    )
    positive = y > 0
    out = np.where(positive, out + y * (np.log(mean) - np.log(phi + mean)), out)
    return out


def _matrices(
    params: dict[str, np.ndarray],
    data: ControlData,
    prior: Prior,
    *,
    link: str = "softmax",
    fixed_u: np.ndarray | None = None,
    eps0_free: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derived matrices ``(u, m0, h0, mean)``."""
    n, k, g = data.n, data.k, data.g
    if fixed_u is None:
        u = softmax(
            np.concatenate([params["u_free"], np.zeros((n, 1))], axis=1), axis=1
        )
    else:
        u = np.asarray(fixed_u, dtype=np.float64)
    mu0 = expand_sum_zero(params["mu0"], k)
    gamma = expand_gamma(params["gamma"], k, data.t)
    v = (
        mu0[None, :]
        + gamma[:, data.cell_type].T
        + data.batch @ params["zeta"].T
    )
    if link == "softmax":
        m0 = softmax(v, axis=1)
    elif link == "softplus":
        w = np.logaddexp(0.0, v)
        m0 = w / w.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown link {link!r}")
    eta = expand_sum_zero(params["phi0"], k)[:, None] + expand_eps0(
        params["eps0"] if eps0_free is None else eps0_free, k
    )
    if data.a:
        eta = eta + params["psi0"] @ data.annotations.T
    h0 = softmax(eta, axis=0)
    mean = data.size_factors[:, None] * (u @ h0)
    return u, m0, h0, mean


def reference_logp(
    theta: np.ndarray,
    data: ControlData,
    prior: Prior | None = None,
    *,
    link: str = "softmax",
    dispersion: str = "scalar",
    fixed_u: np.ndarray | None = None,
    phi_programme_sd: float = 0.5,
    eps0_prior: str = "spike-slab",
) -> float:
    """Unnormalised log posterior, the NumPy counterpart of the Rust kernel.

    The keyword arguments mirror the Rust geometry options: ``link`` is the
    Dirichlet mean link, ``dispersion="per-programme"`` adds ``k - 1`` centred
    log-dispersion contrasts, ``fixed_u`` replaces the sampled usage and
    ``eps0_prior`` selects the loading-residual prior family.
    """
    prior = prior or Prior()
    params = unpack_variant(
        theta, data, dispersion=dispersion, fixed_u=fixed_u, eps0_prior=eps0_prior
    )
    n, k, g = data.n, data.k, data.g
    eps0_free = params["eps0"]
    if eps0_prior == "regularised-horseshoe":
        # Non-centred: the free block holds z and eps0 = tau * lambda_tilde * z.
        aux = params["eps0_aux"]
        m = (k - 1) * g
        tau = np.exp(aux[m])
        lambdas = np.exp(aux[:m])
        local2 = prior.eps0_slab_cap * lambdas**2 / (
            prior.eps0_slab_cap + tau**2 * lambdas**2
        )
        eps0_free = (np.asarray(params["eps0"]).ravel() * tau * np.sqrt(local2)).reshape(
            k - 1, g
        )
    u, m0, _h0, mean = _matrices(
        params, data, prior, link=link, fixed_u=fixed_u, eps0_free=eps0_free
    )
    z = expand_sum_zero(params["phi_prog"], k)
    phi_k = np.exp(params["log_phi"] + z)
    phi_eff = u @ phi_k

    # Usage prior: Dirichlet kernel plus the softmax Jacobian.
    concentration = prior.alpha0 * m0
    lp = float(
        gammaln(prior.alpha0)
        - gammaln(concentration).sum()
        + (concentration * np.log(u)).sum()
    )

    # Priors on the structured usage effects.
    mu0 = expand_sum_zero(params["mu0"], k)
    gamma = expand_gamma(params["gamma"], k, data.t)
    phi0 = expand_sum_zero(params["phi0"], k)
    lp += float(normal_logp(mu0, prior.mu0_sd).sum())
    lp += float(normal_logp(gamma, prior.gamma_sd).sum())
    lp += float(normal_logp(params["zeta"], prior.zeta_sd).sum())

    # Priors on the loading structure.
    lp += float(normal_logp(phi0, prior.phi0_sd).sum())
    if data.a:
        lp += float(normal_logp(params["psi0"], prior.annotation_sd).sum())
    expanded_eps0 = expand_eps0(params["eps0"], k)
    if eps0_prior == "spike-slab":
        lp += float(
            spike_slab_logp(
                expanded_eps0,
                prior.eps0_pi,
                prior.eps0_spike,
                prior.eps0_slab,
            ).sum()
        )
    elif eps0_prior == "regularised-horseshoe":
        # Non-centred horseshoe on the free eps0 block (k-1, g).
        aux = params["eps0_aux"]
        m = (k - 1) * g
        z = np.asarray(params["eps0"]).ravel()
        tau = np.exp(aux[m])
        lp += float(half_cauchy_logp_log(tau, prior.eps0_tau0))
        lambdas = np.exp(aux[:m])
        lp += float(normal_logp(z, 1.0).sum())
        lp += float(half_cauchy_logp_log(lambdas, 1.0).sum())
    elif eps0_prior == "marginalised-indicator":
        log_slab = params["eps0_aux"][0]
        slab = np.exp(log_slab)
        lp += float(
            normal_logp(log_slab - np.log(prior.eps0_slab), prior.eps0_slab_sd)
        )
        lp += float(
            spike_slab_logp(
                expanded_eps0,
                prior.eps0_pi,
                prior.eps0_spike,
                slab,
            ).sum()
        )
    else:
        raise ValueError(f"unknown eps0_prior {eps0_prior!r}")
    if dispersion == "per-programme":
        lp += float(normal_logp(z, phi_programme_sd).sum())
    lp += float(normal_logp(params["log_phi"] - prior.log_phi_mean, prior.log_phi_sd))

    # Likelihood.
    lp += float(neg_binomial_logpmf(data.counts, mean, phi_eff[:, None]).sum())
    return lp


def numpyro_model(data: ControlData, prior: Prior | None = None) -> None:
    """NumPyro transcription of the baseline generative model."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from jax.scipy.special import gammaln as jgammaln

    prior = prior or Prior()
    n, k, g, t, b, a = data.n, data.k, data.g, data.t, data.b, data.a
    counts = jnp.asarray(data.counts)
    size_factors = jnp.asarray(data.size_factors)
    cell_type = jnp.asarray(data.cell_type)
    batch = jnp.asarray(data.batch)

    # `u_free` carries no prior of its own: the Dirichlet usage prior and
    # its softmax Jacobian are added as a factor below.
    u_free = numpyro.sample(
        "u_free",
        dist.ImproperUniform(dist.constraints.real, (), event_shape=(n, k - 1)),
    )
    # Gauge-fixed effects: the free coordinates are (k-1)(t-1) / k-1 / k-1
    # dimensional, and the Normal priors act on the expanded values.
    gamma_free = numpyro.sample(
        "gamma",
        dist.ImproperUniform(dist.constraints.real, (), event_shape=(k - 1, t - 1)),
    )
    zeta = numpyro.sample(
        "zeta", dist.Normal(0.0, prior.zeta_sd).expand([k, b]).to_event(2)
    )
    mu0_free = numpyro.sample(
        "mu0", dist.ImproperUniform(dist.constraints.real, (), event_shape=(k - 1,))
    )
    phi0_free = numpyro.sample(
        "phi0", dist.ImproperUniform(dist.constraints.real, (), event_shape=(k - 1,))
    )
    gamma = jnp.zeros((k, t)).at[: k - 1, : t - 1].set(gamma_free)
    gamma = gamma.at[: k - 1, t - 1].set(-gamma[: k - 1, : t - 1].sum(axis=1))
    gamma = gamma.at[k - 1, :].set(-gamma[: k - 1, :].sum(axis=0))
    mu0 = jnp.concatenate([mu0_free, -mu0_free.sum(keepdims=True)])
    phi0 = jnp.concatenate([phi0_free, -phi0_free.sum(keepdims=True)])
    numpyro.factor(
        "gamma_prior", dist.Normal(0.0, prior.gamma_sd).log_prob(gamma).sum()
    )
    numpyro.factor(
        "mu0_prior", dist.Normal(0.0, prior.mu0_sd).log_prob(mu0).sum()
    )
    numpyro.factor(
        "phi0_prior", dist.Normal(0.0, prior.phi0_sd).log_prob(phi0).sum()
    )
    if a:
        psi0 = numpyro.sample(
            "psi0", dist.Normal(0.0, prior.annotation_sd).expand([k, a]).to_event(2)
        )
    if k > 1:
        eps0_free = numpyro.sample(
            "eps0",
            dist.ImproperUniform(dist.constraints.real, (), event_shape=(k - 1, g)),
        )
    else:
        eps0_free = jnp.zeros((0, g))
    eps0 = jnp.concatenate([eps0_free, -eps0_free.sum(axis=0, keepdims=True)], axis=0)
    mixture = dist.MixtureSameFamily(
        dist.Categorical(probs=jnp.array([1.0 - prior.eps0_pi, prior.eps0_pi])),
        dist.Normal(jnp.zeros(2), jnp.array([prior.eps0_spike, prior.eps0_slab])),
    )
    numpyro.factor("eps0_prior", mixture.log_prob(eps0).sum())
    log_phi = numpyro.sample(
        "log_phi", dist.Normal(prior.log_phi_mean, prior.log_phi_sd)
    )

    def softmax(x, axis):
        e = jnp.exp(x - jnp.max(x, axis=axis, keepdims=True))
        return e / jnp.sum(e, axis=axis, keepdims=True)

    # Usage prior: Dirichlet kernel plus the softmax Jacobian.
    u = softmax(jnp.concatenate([u_free, jnp.zeros((n, 1))], axis=1), axis=1)
    v = mu0[None, :] + gamma[:, cell_type].T + batch @ zeta.T
    m0 = softmax(v, axis=1)
    concentration = prior.alpha0 * m0
    numpyro.factor(
        "usage_prior",
        jgammaln(prior.alpha0)
        - jgammaln(concentration).sum()
        + (concentration * jnp.log(u)).sum(),
    )

    # Column-L1 loading matrix and negative-binomial likelihood.
    eta = phi0[:, None] + eps0
    if a:
        eta = eta + psi0 @ jnp.asarray(data.annotations).T
    h0 = softmax(eta, axis=0)
    mean = size_factors[:, None] * (u @ h0)
    phi = jnp.exp(log_phi)
    logpmf = (
        jgammaln(counts + phi)
        - jgammaln(phi)
        - jgammaln(counts + 1.0)
        + phi * (jnp.log(phi) - jnp.log(phi + mean))
    )
    logpmf = jnp.where(
        counts > 0,
        logpmf + counts * (jnp.log(mean) - jnp.log(phi + mean)),
        logpmf,
    )
    numpyro.factor("likelihood", logpmf.sum())


def numpyro_logp(
    theta: np.ndarray, data: ControlData, prior: Prior | None = None
) -> float:
    """Joint log density of the NumPyro model at ``theta``."""
    import jax
    import numpyro
    from numpyro.handlers import seed, substitute, trace

    model = substitute(seed(numpyro_model, jax.random.PRNGKey(0)), unpack(theta, data))
    run = trace(model).get_trace(data, prior)
    lp = 0.0
    for site in run.values():
        if site["type"] == "sample":
            lp += float(np.asarray(site["fn"].log_prob(site["value"])).sum())
        elif site["type"] == "factor":
            lp += float(np.asarray(site["log_factor"]).sum())
    return lp


def run_mcmc(
    data: ControlData,
    prior: Prior | None = None,
    num_warmup: int = 200,
    num_samples: int = 200,
    seed: int = 0,
):
    """Fit the NumPyro reference model and return the ``MCMC`` object."""
    import jax
    import numpyro
    from numpyro.infer import MCMC, NUTS

    mcmc = MCMC(
        NUTS(numpyro_model),
        num_warmup=num_warmup,
        num_samples=num_samples,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), data, prior)
    return mcmc


def predictive_mean(
    params: dict[str, np.ndarray], data: ControlData, prior: Prior | None = None
) -> np.ndarray:
    """Likelihood mean ``s * U H0`` at the given parameters."""
    return _matrices(params, data, prior or Prior())[3]


def simulate_counts(
    params: dict[str, np.ndarray],
    data: ControlData,
    prior: Prior | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Draw a count matrix from the likelihood at ``params``."""
    mean = predictive_mean(params, data, prior)
    phi = float(np.exp(params["log_phi"]))
    rng = np.random.default_rng(seed)
    return rng.negative_binomial(phi, phi / (phi + mean)).astype(np.float64)


def sample_prior_params(
    data: ControlData,
    prior: Prior | None = None,
    seed: int = 0,
    eps0_prior: str = "spike-slab",
) -> dict[str, np.ndarray]:
    """Draw one parameter set from the prior (the Python counterpart of the
    Rust ``BaselineModel::sample_prior``)."""
    prior = prior or Prior()
    rng = np.random.default_rng(seed)
    k, g, t, b, a = data.k, data.g, data.t, data.b, data.a
    if eps0_prior == "spike-slab":
        slab = rng.random((k - 1, g)) < prior.eps0_pi
        eps0 = rng.normal(0.0, np.where(slab, prior.eps0_slab, prior.eps0_spike))
    elif eps0_prior in ("regularised-horseshoe", "marginalised-indicator"):
        if eps0_prior == "regularised-horseshoe":
            # Non-centred: the free block is z ~ N(0, 1).
            eps0 = rng.standard_normal((k - 1, g))
        else:
            slab_scale = np.exp(
                np.log(prior.eps0_slab) + rng.normal(0.0, prior.eps0_slab_sd)
            )
            scale = np.where(
                rng.random((k, g)) < prior.eps0_pi, slab_scale, prior.eps0_spike
            )
            expanded = rng.normal(0.0, scale)
            # The gauge-fixed block is the zero-sum projection of the draw.
            expanded -= expanded.mean(axis=0, keepdims=True)
            eps0 = expanded[: k - 1]
    else:
        raise ValueError(f"unknown eps0_prior {eps0_prior!r}")
    gamma = rng.normal(0.0, prior.gamma_sd, (k, t))
    gamma = (
        gamma
        - gamma.mean(axis=0, keepdims=True)
        - gamma.mean(axis=1, keepdims=True)
        + gamma.mean()
    )
    mu0 = rng.normal(0.0, prior.mu0_sd, k)
    mu0 = mu0 - mu0.mean()
    phi0 = rng.normal(0.0, prior.phi0_sd, k)
    phi0 = phi0 - phi0.mean()
    zeta = rng.normal(0.0, prior.zeta_sd, (k, b))
    v = mu0[None, :] + gamma[:, data.cell_type].T + data.batch @ zeta.T
    m0 = softmax(v, axis=1)
    u = np.array(
        [rng.dirichlet(np.clip(prior.alpha0 * row, 1e-8, None)) for row in m0]
    )
    u = np.clip(u, 1e-12, None)
    return {
        "u_free": np.log(u[:, : k - 1]) - np.log(u[:, k - 1 :]),
        "gamma": gamma[: k - 1, : t - 1],
        "zeta": zeta,
        "mu0": mu0[: k - 1],
        "phi0": phi0[: k - 1],
        "psi0": rng.normal(0.0, prior.annotation_sd, (k, a)),
        "eps0": eps0,
        "log_phi": np.array(rng.normal(prior.log_phi_mean, prior.log_phi_sd)),
    }
