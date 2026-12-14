# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Does the simulated market settle near the textbook equilibrium?

``find_intersection`` reports the intersection of the fitted supply and demand
curves. After a run, the average price and quantity over the last ten rounds
are compared with it.

The bands below are regression bands, not theorems. They were set from
measurements across ten seeds (see the "observed" notes) with some margin, so
they catch a change that makes the market behave materially differently. They
are NOT a claim that a strategy "should" land exactly there:

* ``highest_visible`` sellers track rivals' prices, and the market ends up
  close to the competitive equilibrium.
* ``maximize_profit``, ``always_increase`` and ``loyalty_pricing`` sellers
  exercise some market power, so prices settle a bit above the competitive
  price and fewer units trade.
"""

import functools

import numpy as np
import pytest
from helpers import build_random_market, run_simulation

SEEDS = [0, 1, 2, 3, 4, 5]
ROUNDS = 60

# strategy: (searching, price_diff_min, price_diff_max, qty_diff_min,
#            qty_diff_max)
# where diff = (mean over the last 10 rounds) - (equilibrium from
# find_intersection)
BANDS = {
    # observed price diff -0.37..1.80, quantity diff -2.8..0.0
    "highest_visible": ("lowest_visible", -1.5, 3.0, -5.0, 1.5),
    # observed price diff -0.09..2.08, quantity diff -4.3..0.3
    "maximize_profit": ("lowest_visible", -1.5, 4.0, -8.0, 1.5),
    # observed price diff -0.34..2.69, quantity diff -6.9..0.5
    "always_increase": ("lowest_visible", -1.5, 4.5, -10.0, 1.5),
    # observed price diff 1.52..5.53, quantity diff -9.2..-0.8
    "loyalty_pricing": ("loyalty_searching", 0.0, 8.0, -13.0, 1.0),
}


@functools.cache
def outcomes_for(pricing):
    """(seed, price_diff, qty_diff) for each seed. Cached: runs are slow."""
    searching = BANDS[pricing][0]
    results = []
    for seed in SEEDS:
        market = build_random_market(
            seed, num_producers=20, num_consumers=20, pricing=pricing, searching=searching
        )
        out = run_simulation(market, ROUNDS)
        price_diff = np.mean(out.average_prices[-10:]) - out.intersection["curve_eq_price"]
        qty_diff = np.mean(out.total_matches[-10:]) - out.intersection["points_eq_quantity"]
        results.append((seed, price_diff, qty_diff))
    return tuple(results)


@pytest.fixture(params=sorted(BANDS))
def outcomes(request):
    return request.param, outcomes_for(request.param)


def test_final_price_is_within_the_expected_band(outcomes):
    pricing, results = outcomes
    _, low, high, _, _ = BANDS[pricing]
    for seed, price_diff, _ in results:
        assert low <= price_diff <= high, f"{pricing} seed {seed}: {price_diff:.2f}"


def test_final_quantity_is_within_the_expected_band(outcomes):
    pricing, results = outcomes
    _, _, _, low, high = BANDS[pricing]
    for seed, _, qty_diff in results:
        assert low <= qty_diff <= high, f"{pricing} seed {seed}: {qty_diff:.2f}"


def test_competitive_pricing_lands_closer_to_equilibrium_than_market_power():
    """The teaching point: following rivals' prices gives a more competitive
    outcome than pricing for profit, on average across seeds."""

    def mean_abs_price_gap(pricing):
        return np.mean([abs(price_diff) for _, price_diff, _ in outcomes_for(pricing)])

    assert mean_abs_price_gap("highest_visible") < mean_abs_price_gap("always_increase")


def test_prices_move_toward_equilibrium_over_time():
    """Starting at marginal cost, the average price rises toward equilibrium."""
    market = build_random_market(1, 20, 20, pricing="highest_visible")
    out = run_simulation(market, ROUNDS)
    early = np.mean([p for p in out.average_prices[:5] if p > 0])
    late = np.mean(out.average_prices[-10:])
    assert late > early
