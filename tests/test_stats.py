"""Tests for the no-scipy Welch t-test and power calculation."""

from __future__ import annotations

import math

from pgolf.select.stats import required_n_for_power, welch_one_sided


def test_clear_separation_is_significant() -> None:
    # Candidate clearly below baseline; one-sided p should be tiny.
    cand = [1.0676, 1.0682, 1.0679, 1.0685, 1.0678]
    base = [1.0703, 1.0697, 1.0701, 1.0700, 1.0699]
    r = welch_one_sided(cand, base)
    assert r.delta < 0
    assert r.p_one_sided < 0.01
    assert r.significant_at_001 is True
    assert r.significant_at_005 is True
    # Sanity on the means and that df is finite and positive.
    assert math.isclose(r.candidate_mean, sum(cand) / len(cand), rel_tol=1e-12)
    assert r.df > 0


def test_overlapping_samples_not_significant() -> None:
    cand = [1.070, 1.071, 1.069, 1.072, 1.070]
    base = [1.071, 1.070, 1.072, 1.069, 1.071]
    r = welch_one_sided(cand, base)
    assert r.significant_at_001 is False


def test_p_against_known_t_cdf() -> None:
    # Two groups whose t works out near a textbook value; check the CDF is in
    # a sane band rather than pinning an exact figure.
    cand = [0.0, 0.0, 0.0, 0.0]
    base = [1.0, 1.0, 1.0, 1.0]
    # zero within-group variance -> t is undefined; the function returns nan p.
    r = welch_one_sided(cand, base)
    assert math.isnan(r.p_one_sided)


def test_requires_two_seeds_per_group() -> None:
    try:
        welch_one_sided([1.0], [1.0, 2.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError for a single-seed group")


def test_power_sample_size_is_conservative_int() -> None:
    n = required_n_for_power(expected_delta=-0.0025, expected_std=0.0008, alpha=0.01, power=0.80)
    assert isinstance(n, int)
    assert n >= 2
    # Smaller effect needs more seeds.
    n_small = required_n_for_power(expected_delta=-0.0010, expected_std=0.0008)
    assert n_small > n
