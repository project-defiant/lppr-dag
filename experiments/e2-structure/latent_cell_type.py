"""H4: cell type as a latent mixture versus the observed labels.

The baseline model conditions on the observed cell type. If the type is
latent, the usage prior becomes a finite mixture and ``gamma`` is identified
only up to a permutation of the components. This experiment isolates that
question on planted usage:

- the observed-label fit (the model's own M-step with one-hot labels),
- the latent mixture EM on the same usage,
- a permuted-label fit as the null control,
- the same mixture on the posterior-mean usage of a NUTS fit, so the result
  is not an artifact of using the planted U.

Every gamma comparison is on the double-centred interaction, because the row
and column shifts are absorbed by the softmax of the Dirichlet mean.
"""

from __future__ import annotations

import time

import numpy as np

from lppr_dag.latent import (
    adjusted_rand_index,
    fit_mixture,
    fit_observed,
    match_gamma,
)


def _gamma_cosine(posterior: np.ndarray, truth: np.ndarray) -> float:
    matched, true = match_gamma(posterior, truth)
    denominator = np.linalg.norm(matched) * np.linalg.norm(true)
    return 0.0 if denominator == 0 else float((matched * true).sum() / denominator)


def run_h4(core, args, planted) -> dict:
    panel = planted.planted_panel(
        seed=17, k=6, n_cells=60, n_genes=30, n_types=3, alpha0=8.0
    )
    k, t = panel.k, panel.t
    u_true = panel.u
    truth = panel.gamma.T  # component x programme, the mixture layout
    out: dict = {"panel": {"n": panel.n, "g": panel.g, "k": k, "t": t}}

    # Observed labels: the model's own M-step.
    observed = fit_observed(u_true, panel.cell_type, t, alpha0=8.0)
    out["observed_labels"] = {
        "gamma_cosine": _gamma_cosine(observed.gamma, truth),
        "elbo": observed.elbo,
    }

    # Latent mixture on the planted usage.
    started = time.time()
    latent = fit_mixture(
        u_true, t, alpha0=8.0, restarts=5, seed=0, max_iter=200
    )
    out["latent_mixture"] = {
        "ari": adjusted_rand_index(latent.labels, panel.cell_type),
        "gamma_cosine": _gamma_cosine(latent.gamma, truth),
        "elbo": latent.elbo,
        "n_iter": latent.n_iter,
        "converged": latent.converged,
        "seconds": time.time() - started,
    }

    # Null control: observed-label fit with shuffled labels.
    rng = np.random.default_rng(0)
    permuted_labels = rng.permutation(panel.cell_type)
    permuted = fit_observed(u_true, permuted_labels, t, alpha0=8.0)
    out["permuted_labels"] = {
        "gamma_cosine": _gamma_cosine(permuted.gamma, truth),
        "elbo": permuted.elbo,
    }

    # NUTS fit with observed labels, then the mixture on its usage mean.
    from run_e2 import fit, h0_mean  # local import: same directory

    model, run, secs = fit(
        core, panel, k, draws=args.draws, warmup=args.warmup, seed=0
    )
    gamma_draws = np.asarray(run["gamma"]).reshape(-1, k, t).mean(axis=0)
    u_draws = np.asarray(run["u"]).reshape(-1, panel.n, k).mean(axis=0)
    latent_post = fit_mixture(
        u_draws, t, alpha0=8.0, restarts=5, seed=1, max_iter=200
    )
    out["nuts"] = {
        "gamma_cosine": _gamma_cosine(gamma_draws.T, truth),
        "h0_cosine": planted.h0_cosine(h0_mean(run, k, panel.g), panel.h0)[0],
        "divergences": int(run["divergences"]),
        "seconds": secs,
    }
    out["latent_on_posterior_u"] = {
        "ari": adjusted_rand_index(latent_post.labels, panel.cell_type),
        "gamma_cosine": _gamma_cosine(latent_post.gamma, truth),
        "elbo": latent_post.elbo,
    }

    # Identifiability bookkeeping: a latent type adds a t! permutation gauge,
    # so the per-programme null space of a mixture is at least log2(t!) bits
    # wider than the observed-label one. Reported as the number of permutations.
    out["identifiability"] = {
        "permutation_gauge": int(np.prod(np.arange(1, t + 1))),
        "verdict": (
            "gamma identified up to component permutation under latent labels"
        ),
    }
    return out
