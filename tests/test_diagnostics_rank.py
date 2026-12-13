"""Rank-normalised convergence diagnostics: R-hat, bulk and tail ESS."""

from __future__ import annotations

import numpy as np

from lppr_dag.diagnostics import ess_bulk, ess_tail, rank_normalise, rhat_rank


def test_rank_normalise_is_close_to_normal_scores():
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(4, 500, 1))
    scores = rank_normalise(draws)
    assert scores.shape == (8, 250, 1)
    assert abs(np.mean(scores)) < 0.05
    assert abs(np.std(scores) - 1.0) < 0.05


def test_rank_normalised_rhat_is_near_one_for_mixing_chains():
    rng = np.random.default_rng(0)
    chains = rng.normal(size=(4, 250, 3))
    assert np.all(rhat_rank(chains) < 1.05)


def test_rank_normalised_rhat_detects_a_shifted_chain():
    rng = np.random.default_rng(0)
    chains = rng.normal(size=(4, 250, 3))
    chains[0, :, 1] += 4.0
    assert rhat_rank(chains)[1] > 1.1


def test_bulk_ess_of_iid_chains_is_near_the_total_draws():
    rng = np.random.default_rng(0)
    chains = rng.normal(size=(4, 500, 2))
    values = ess_bulk(chains)
    assert np.all(values > 800)
    assert np.all(values <= 2000)


def test_bulk_ess_drops_for_an_autocorrelated_chain():
    rng = np.random.default_rng(0)
    rho, n = 0.9, 2000
    draws = np.empty((1, n, 1))
    draws[0, 0, 0] = rng.normal()
    for i in range(1, n):
        draws[0, i, 0] = rho * draws[0, i - 1, 0] + rng.normal(scale=np.sqrt(1 - rho**2))
    iid = rng.normal(size=(1, n, 1))
    assert ess_bulk(draws)[0] < 0.5 * ess_bulk(iid)[0]


def test_tail_ess_detects_a_heavy_tail_missed_by_bulk_ess():
    rng = np.random.default_rng(0)
    chains = rng.normal(size=(4, 500, 1))
    # A contiguous excursion far in the lower tail makes the lower-tail
    # indicator autocorrelated; the bulk of the distribution is unaffected,
    # so the tail ESS is much smaller than the total number of draws.
    chains[:, :20, 0] = -6.0
    values = ess_tail(chains)
    assert values[0] < 1000
    assert values[0] < ess_bulk(chains)[0]
