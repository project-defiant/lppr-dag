"""Simulation-based calibration: rank statistics, uniformity and coverage."""

from __future__ import annotations

import numpy as np

from lppr_dag.sbc import (
    chi_square_uniformity,
    coverage_rate,
    ilr,
    ilr_inv,
    interval_covered,
    match_programme_labels,
    pack_constrained,
    permute_programmes,
    rank_histogram,
    rank_statistic,
)


def test_rank_statistic_counts_draws_below_the_truth():
    draws = np.array([0.1, 0.4, 0.9, 1.7])
    assert rank_statistic(draws, 0.0) == 0.0
    assert rank_statistic(draws, 0.5) == 2.0
    assert rank_statistic(draws, 2.0) == 4.0


def test_rank_statistic_randomises_ties_reproducibly():
    draws = np.array([0.0, 1.0, 1.0, 2.0])
    first = rank_statistic(draws, 1.0, np.random.default_rng(0))
    again = rank_statistic(draws, 1.0, np.random.default_rng(0))
    assert first == again
    assert first in (1.0, 2.0, 3.0)
    # Every position among the tied draws must occur: the mid-rank 2 is not
    # uniform and would bias the SBC histogram.
    ranks = [rank_statistic(draws, 1.0, np.random.default_rng(seed)) for seed in range(90)]
    assert set(ranks) == {1.0, 2.0, 3.0}
    assert np.allclose(np.mean(ranks), 2.0, atol=0.3)


def test_rank_statistic_without_ties_does_not_consume_the_rng():
    draws = np.array([0.1, 0.4, 0.9])
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    assert rank_statistic(draws, 0.5, rng) == 2.0
    np.testing.assert_equal(rng.bit_generator.state, state)


def test_rank_histogram_has_one_bin_per_rank_interval():
    ranks = np.array([0.0, 0.0, 5.0, 9.0, 10.0])
    counts = rank_histogram(ranks, n_draws=10, n_bins=5)
    assert counts.tolist() == [2, 0, 1, 0, 2]


def test_rank_histogram_drops_missing_ranks():
    ranks = np.array([0.0, np.nan, 10.0])
    counts = rank_histogram(ranks, n_draws=10, n_bins=5)
    assert counts.sum() == 2


def test_chi_square_flags_a_skewed_histogram():
    rng = np.random.default_rng(0)
    uniform = rng.integers(0, 101, size=200)
    histogram, p_value = chi_square_uniformity(uniform, n_draws=100, n_bins=10)
    assert p_value > 0.01
    skewed = np.clip((uniform // 4), 0, 100)
    _, p_skewed = chi_square_uniformity(skewed, n_draws=100, n_bins=10)
    assert p_skewed < 0.001
    assert histogram.shape == (10,)


def test_chi_square_needs_enough_ranks():
    _, p_value = chi_square_uniformity(np.array([1.0, 2.0]), n_draws=10, n_bins=5)
    assert np.isnan(p_value)


def test_interval_covered_uses_the_central_interval():
    draws = np.arange(101, dtype=float)  # rank of truth 50 is the median
    assert interval_covered(draws, 50.0, 0.95)
    assert not interval_covered(draws, 0.5, 0.95)
    assert not interval_covered(draws, 99.5, 0.95)


def test_coverage_rate_is_nominal_for_gaussian_draws():
    rng = np.random.default_rng(0)
    n_draws, n_sims = 400, 300
    truth = rng.normal(size=n_sims)
    # The posterior is Gaussian but not centred on the truth: its mean has
    # its own N(0, 1) error. The interval half-widths are the N(0, 1)
    # quantiles, so the coverage of the truth is the nominal level.
    draws = (
        truth[:, None]
        + rng.normal(size=(n_sims, 1))
        + rng.normal(size=(n_sims, n_draws))
    )
    for level, nominal in ((0.5, 0.5), (0.8, 0.8), (0.95, 0.95)):
        rate = coverage_rate(draws, truth, level)
        assert abs(rate - nominal) < 0.06, (level, rate)


def test_ilr_round_trips_a_composition():
    rng = np.random.default_rng(0)
    x = rng.dirichlet(np.ones(4), size=5)
    assert np.allclose(ilr_inv(ilr(x)), x)


def test_ilr_of_three_parts_is_the_orthogonal_log_ratio():
    x = np.array([[0.2, 0.3, 0.5]])
    # The second Helmert coordinate is the log ratio of the first two parts
    # against the third: sqrt(2/3) * log(sqrt(x1 x2) / x3).
    expected = np.sqrt(2.0 / 3.0) * np.log(np.sqrt(0.2 * 0.3) / 0.5)
    assert np.allclose(ilr(x)[0, 1], expected)


def _constrained_params() -> dict[str, np.ndarray]:
    return {
        "h0": np.array([[0.8, 0.1, 0.6], [0.2, 0.9, 0.4]]),
        "u": np.array([[0.3, 0.7], [0.6, 0.4]]),
        "gamma": np.array([[0.5, -0.5], [-0.5, 0.5]]),
        "zeta": np.zeros((2, 0)),
        "mu0": np.array([0.4, -0.4]),
        "phi0": np.array([-0.2, 0.2]),
        "psi0": np.zeros((2, 0)),
        "eps0": np.array([[1.0, -1.0, 0.5], [-1.0, 1.0, -0.5]]),
        "phi": np.array(3.0),
    }


def test_pack_constrained_matches_the_free_coordinates():
    params = _constrained_params()
    expected = np.concatenate(
        [
            np.log([0.3 / 0.7, 0.6 / 0.4]),
            [0.5],
            [0.4],
            [-0.2],
            [1.0, -1.0, 0.5],
            [np.log(3.0)],
        ]
    )
    assert np.allclose(pack_constrained(params), expected)


def test_permute_programmes_relabels_every_block():
    params = _constrained_params()
    swapped = permute_programmes(params, (1, 0))
    assert np.allclose(swapped["h0"], params["h0"][::-1])
    assert np.allclose(swapped["u"], params["u"][:, ::-1])
    assert np.allclose(swapped["gamma"], params["gamma"][::-1])
    assert np.allclose(swapped["mu0"], params["mu0"][::-1])
    assert np.allclose(swapped["eps0"], params["eps0"][::-1])
    assert swapped["phi"] == params["phi"]


def test_match_programme_labels_recovers_a_swap():
    params = _constrained_params()
    draw = permute_programmes(params, (1, 0))
    assert match_programme_labels(draw, params) == (1, 0)
    assert match_programme_labels(params, params) == (0, 1)


def test_permute_programmes_rejects_a_bad_permutation():
    with np.testing.assert_raises(ValueError):
        permute_programmes(_constrained_params(), (0, 0))
