# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Tests for Market.find_intersection, the textbook supply and demand model."""

import json
import random

import numpy as np
import pytest
from helpers import build_market, consumer_dict, producer_dict

from supply_and_demand import curve_equilibrium, fit_line, points_equilibrium, quantity_at_price


def market_from(marginal_costs, reservation_prices, inventory=1, demand=1):
    producers = [producer_dict(i, mc, inventory=inventory) for i, mc in enumerate(marginal_costs)]
    consumers = [consumer_dict(i, rp, demand=demand) for i, rp in enumerate(reservation_prices)]
    return build_market(producers, consumers)


def intersection(market):
    keys = [
        "demand_slope",
        "demand_intercept",
        "supply_slope",
        "supply_intercept",
        "curve_eq_price",
        "curve_eq_quantity",
        "points_eq_price",
        "points_eq_quantity",
        "curve_induced_price",
        "curve_induced_quantity",
    ]
    return dict(zip(keys, market.find_intersection(), strict=True))


# Supply: marginal costs 2, 4, 6, 8, 10 -> the line  P = 2Q
# Demand: reservation prices 10, 8, 6, 4, 2 -> the line  P = 12 - 2Q
# The two lines cross at Q = 3, P = 6.
SYMMETRIC_COSTS = [2, 4, 6, 8, 10]
SYMMETRIC_PRICES = [2, 4, 6, 8, 10]


class TestCurveFits:
    def test_supply_curve_is_the_least_squares_line_through_the_costs(self):
        result = intersection(market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES))
        assert result["supply_slope"] == 2.0
        assert result["supply_intercept"] == 0.0

    def test_demand_curve_is_the_least_squares_line_through_the_prices(self):
        result = intersection(market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES))
        assert result["demand_slope"] == -2.0
        assert result["demand_intercept"] == 12.0

    def test_each_unit_of_inventory_and_demand_is_a_point_on_the_curve(self):
        # One buyer wanting 3 units at 10 is the same as 3 buyers wanting 1.
        one_buyer = market_from([2, 4, 6], [10], demand=3)
        three_buyers = market_from([2, 4, 6], [10, 10, 10])
        assert intersection(one_buyer) == intersection(three_buyers)

    def test_inventory_counts_the_same_way(self):
        one_seller = market_from([5], [10, 9, 8], inventory=3)
        three_sellers = market_from([5, 5, 5], [10, 9, 8])
        assert intersection(one_seller) == intersection(three_sellers)


class TestEquilibrium:
    def test_curve_equilibrium(self):
        result = intersection(market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES))
        assert result["curve_eq_quantity"] == 3.0
        assert result["curve_eq_price"] == 6.0

    def test_points_equilibrium(self):
        # Point-by-point: the third buyer (6) can just barely not afford the
        # third seller (6), because the comparison is "<=", so the market is
        # judged to clear after two units, at the midpoint of buyer 2 and
        # seller 2 prices.
        result = intersection(market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES))
        assert result["points_eq_quantity"] == 2
        assert result["points_eq_price"] == 6.0

    def test_no_intervention_means_no_induced_values(self):
        result = intersection(market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES))
        assert result["curve_induced_price"] == -1
        assert result["curve_induced_quantity"] == -1

    def test_shifting_demand_up_raises_price_and_quantity(self):
        base = intersection(market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES))
        richer = intersection(market_from(SYMMETRIC_COSTS, [4, 6, 8, 10, 12]))
        assert richer["curve_eq_price"] > base["curve_eq_price"]
        assert richer["curve_eq_quantity"] > base["curve_eq_quantity"]

    def test_shifting_supply_up_raises_price_and_lowers_quantity(self):
        base = intersection(market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES))
        costlier = intersection(market_from([4, 6, 8, 10, 12], SYMMETRIC_PRICES))
        assert costlier["curve_eq_price"] > base["curve_eq_price"]
        assert costlier["curve_eq_quantity"] < base["curve_eq_quantity"]


class TestPriceControls:
    def test_price_floor_above_equilibrium_induces_a_surplus(self):
        market = market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES)
        market.set_minimum_sales_price(8)
        result = intersection(market)
        assert result["curve_induced_price"] == 8
        # Quantity demanded at 8: (8 - 12) / -2 = 2
        assert result["curve_induced_quantity"] == 2.0

    def test_price_floor_below_equilibrium_has_no_effect(self):
        market = market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES)
        market.set_minimum_sales_price(4)
        result = intersection(market)
        assert result["curve_induced_price"] == -1

    def test_price_ceiling_below_equilibrium_induces_a_shortage(self):
        market = market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES)
        market.set_maximum_sales_price(4)
        result = intersection(market)
        assert result["curve_induced_price"] == 4
        # Quantity supplied at 4: 4 / 2 = 2
        assert result["curve_induced_quantity"] == 2.0

    def test_price_ceiling_above_equilibrium_has_no_effect(self):
        market = market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES)
        market.set_maximum_sales_price(9)
        assert intersection(market)["curve_induced_price"] == -1

    def test_set_minimum_sales_price_is_recorded_on_the_market(self):
        market = market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES)
        market.set_minimum_sales_price(7)
        assert market.minimum_sales_price == 7


class TestDegenerateMarkets:
    def test_empty_market(self):
        market = build_market([], [])
        result = intersection(market)
        assert result["supply_slope"] == 0
        assert result["demand_slope"] == 0
        assert result["curve_eq_quantity"] == 0
        assert result["points_eq_quantity"] == 0
        assert result["curve_induced_price"] == -1

    def test_sellers_but_no_buyers(self):
        result = intersection(market_from([2, 4, 6], []))
        assert result["curve_eq_quantity"] == 0
        assert result["supply_slope"] == 2.0

    def test_no_trade_when_every_buyer_values_less_than_every_cost(self):
        result = intersection(market_from([8, 9, 10], [1, 2, 3]))
        assert result["points_eq_quantity"] == 0

    def test_no_trade_gives_no_points_equilibrium_price(self):
        # Buyers: 4 then 1. Sellers: 6 then 20. The first seller costs more
        # than the first buyer will pay, so no trade is possible and there is
        # no equilibrium price.
        result = intersection(market_from([6, 20], [4, 1]))
        assert result["points_eq_quantity"] == 0
        assert result["points_eq_price"] == 0

    def test_buyers_and_sellers_with_equal_values_do_not_trade(self):
        result = intersection(market_from([5, 5, 5], [5, 5, 5]))
        assert result["points_eq_quantity"] == 0
        assert result["points_eq_price"] == 0

    @pytest.mark.parametrize("limit", ["floor", "ceiling"])
    def test_a_price_limit_cannot_change_an_equilibrium_where_nothing_trades(self, limit):
        market = market_from([5, 5, 5], [5, 5, 5])
        if limit == "floor":
            market.set_minimum_sales_price(3)
        else:
            market.set_maximum_sales_price(3)
        result = intersection(market)
        assert result["curve_induced_price"] == -1
        assert result["curve_induced_quantity"] == -1

    def test_every_buyer_trades_when_there_are_fewer_buyers_than_sellers(self):
        # Three buyers (9, 8, 7) can each afford the three cheapest of five
        # sellers (1, 2, 3), so all three units trade.
        result = intersection(market_from([1, 2, 3, 4, 5], [9, 8, 7]))
        assert result["points_eq_quantity"] == 3
        assert result["points_eq_price"] == 5.0  # (3 + 7) / 2

    def test_every_seller_trades_when_there_are_fewer_sellers_than_buyers(self):
        result = intersection(market_from([1, 2], [9, 8, 7, 6, 5]))
        assert result["points_eq_quantity"] == 2
        assert result["points_eq_price"] == 5.0  # (2 + 8) / 2

    def test_agents_with_nothing_to_trade_are_ignored(self):
        # A seller with no inventory and a buyer with no demand contribute no
        # units.
        seller_without_inventory = intersection(
            build_market([producer_dict(0, 3, inventory=0)], [consumer_dict(0, 10)])
        )
        assert seller_without_inventory["supply_slope"] == 0
        assert seller_without_inventory["curve_eq_quantity"] == 0
        assert seller_without_inventory["points_eq_quantity"] == 0
        assert seller_without_inventory["demand_intercept"] != 0

        buyer_without_demand = intersection(
            build_market([producer_dict(0, 3)], [consumer_dict(0, 10, demand=0)])
        )
        assert buyer_without_demand["demand_slope"] == 0
        assert buyer_without_demand["points_eq_quantity"] == 0

    def test_a_flat_curve_with_a_ceiling_gives_a_finite_quantity(self):
        # Every seller costs 5, so nobody can supply at a ceiling of 3.
        market = market_from([5, 5, 5, 5], [10, 9, 8, 7])
        market.set_maximum_sales_price(3)
        result = intersection(market)
        assert result["curve_induced_price"] == 3
        assert result["curve_induced_quantity"] == 0
        json.dumps(result, allow_nan=False)

    def test_a_flat_curve_with_a_floor_above_it_gives_zero(self):
        # Every buyer values the good at 20, so nobody buys at a floor of 25.
        market = market_from([2, 4, 6, 8], [20, 20, 20, 20])
        market.set_minimum_sales_price(25)
        result = intersection(market)
        assert result["curve_induced_price"] == 25
        assert result["curve_induced_quantity"] == 0
        json.dumps(result, allow_nan=False)

    def test_a_flat_curve_with_a_floor_at_its_height_uses_the_equilibrium_quantity(self):
        market = market_from([2, 4, 6, 8], [20, 20, 20, 20])
        market.set_minimum_sales_price(20)
        result = intersection(market)
        assert result["curve_induced_price"] == 20
        assert result["curve_induced_quantity"] == result["curve_eq_quantity"]


class TestNegativeInducedQuantities:
    """A limit far beyond the curves induces zero quantity, never a negative
    one."""

    def test_a_floor_above_every_buyers_value_induces_zero_quantity(self):
        # Demand is P = 12 - 2Q, which would give Q = -9 at a price of 30
        market = market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES)
        market.set_minimum_sales_price(30)
        result = intersection(market)
        assert result["curve_induced_price"] == 30
        assert result["curve_induced_quantity"] == 0

    def test_a_ceiling_below_every_sellers_cost_induces_zero_quantity(self):
        # Costs 6, 8, ..., 14 fit the supply line P = 2Q + 4, which would
        # give Q = -1.5 at a price of 1
        market = market_from([6, 8, 10, 12, 14], [20, 18, 16, 14, 12])
        market.set_maximum_sales_price(1)
        result = intersection(market)
        assert result["curve_induced_price"] == 1
        assert result["curve_induced_quantity"] == 0

    @pytest.mark.parametrize("floor", [11, 15, 40, 100])
    def test_the_induced_quantity_is_never_negative(self, floor):
        market = market_from(SYMMETRIC_COSTS, SYMMETRIC_PRICES)
        market.set_minimum_sales_price(floor)
        assert intersection(market)["curve_induced_quantity"] >= 0


class TestOneUnitPerSide:
    def one_each(self, cost, value, floor=None, ceiling=None):
        market = market_from([cost], [value])
        if floor is not None:
            market.set_minimum_sales_price(floor)
        if ceiling is not None:
            market.set_maximum_sales_price(ceiling)
        return intersection(market)

    def test_the_unit_trades_when_the_cost_is_below_the_value(self):
        result = self.one_each(cost=4, value=10)
        assert result["curve_eq_quantity"] == 1
        assert result["curve_eq_price"] == 7.0  # halfway
        assert result["points_eq_quantity"] == 1

    def test_the_unit_does_not_trade_when_the_cost_is_above_the_value(self):
        result = self.one_each(cost=10, value=4)
        assert result["curve_eq_quantity"] == 0
        assert result["points_eq_quantity"] == 0
        assert result["curve_eq_price"] == 0
        assert result["points_eq_price"] == 0

    @pytest.mark.parametrize(
        "limits", [dict(floor=2), dict(floor=6), dict(ceiling=3), dict(ceiling=20)]
    )
    def test_a_price_limit_reports_no_induced_values_when_the_unit_cannot_trade(self, limits):
        result = self.one_each(cost=10, value=4, **limits)
        assert result["curve_induced_price"] == -1
        assert result["curve_induced_quantity"] == -1

    def test_the_unit_does_not_trade_when_cost_equals_value(self):
        result = self.one_each(cost=7, value=7)
        assert result["curve_eq_quantity"] == 0

    def test_each_curve_is_flat_at_its_one_price(self):
        result = self.one_each(cost=4, value=10)
        assert result["demand_slope"] == 0
        assert result["demand_intercept"] == 10
        assert result["supply_slope"] == 0
        assert result["supply_intercept"] == 4

    def test_a_floor_the_buyer_will_still_pay_keeps_the_trade(self):
        result = self.one_each(cost=4, value=10, floor=8)
        assert result["curve_induced_price"] == 8
        assert result["curve_induced_quantity"] == 1

    def test_a_floor_above_the_buyers_value_stops_the_trade(self):
        result = self.one_each(cost=4, value=10, floor=12)
        assert result["curve_induced_price"] == 12
        assert result["curve_induced_quantity"] == 0

    def test_a_ceiling_the_seller_can_accept_keeps_the_trade(self):
        result = self.one_each(cost=4, value=10, ceiling=5)
        assert result["curve_induced_price"] == 5
        assert result["curve_induced_quantity"] == 1

    def test_a_ceiling_below_the_sellers_cost_stops_the_trade(self):
        result = self.one_each(cost=4, value=10, ceiling=3)
        assert result["curve_induced_price"] == 3
        assert result["curve_induced_quantity"] == 0

    def test_results_can_be_sent_as_json(self):
        for args in [
            dict(cost=4, value=10),
            dict(cost=10, value=4),
            dict(cost=4, value=10, floor=8),
            dict(cost=4, value=10, ceiling=3),
        ]:
            json.dumps(self.one_each(**args), allow_nan=False)

    def test_one_unit_on_only_one_side_is_not_treated_specially(self):
        # One seller but several buyers still uses the fitted demand line
        result = intersection(market_from([4], [10, 9, 8, 7, 6]))
        assert result["demand_slope"] == -1.0
        assert result["demand_intercept"] == 11.0


class TestFitLine:
    def test_exact_line(self):
        assert fit_line([2, 4, 6, 8, 10]) == (2.0, 0.0)

    def test_descending_line(self):
        assert fit_line([10, 8, 6, 4, 2]) == (-2.0, 12.0)

    def test_flat_line(self):
        slope, intercept = fit_line([7, 7, 7])
        assert slope == 0
        assert intercept == 7

    def test_least_squares_for_a_noisy_line(self):
        # By hand: mean quantity 2.5, mean price 2.75, slope 5.5 / 5 = 1.1,
        # intercept 2.75 - 1.1 * 2.5 = 0
        slope, intercept = fit_line([1, 3, 2, 5])
        assert slope == 1.1
        assert intercept == 0

    def test_results_are_rounded_to_two_decimals(self):
        slope, intercept = fit_line([1, 2, 4])
        assert slope == round(slope, 2)
        assert intercept == round(intercept, 2)

    def test_no_prices_gives_zeros(self):
        assert fit_line([]) == (0, 0)


class TestCurveEquilibrium:
    def test_crossing_lines(self):
        # P = 2Q and P = 12 - 2Q
        assert curve_equilibrium(2.0, 0.0, -2.0, 12.0) == (6.0, 3.0)

    def test_parallel_lines_never_cross(self):
        assert curve_equilibrium(1.0, 0.0, 1.0, 5.0) == (0, 0)

    def test_horizontal_supply(self):
        # Supply flat at 5, demand P = 10 - Q: cross at Q = 5, P = 5
        assert curve_equilibrium(0.0, 5.0, -1.0, 10.0) == (5.0, 5.0)


class TestPointsEquilibrium:
    # Reservation prices must be sorted descending, costs ascending.
    @pytest.mark.parametrize(
        "prices,costs,expected",
        [
            ([10, 8, 6, 4, 2], [2, 4, 6, 8, 10], (6.0, 2)),  # ordinary crossing
            ([10, 9, 8], [1, 2, 3], (5.5, 3)),  # everything trades
            ([4, 1], [6, 20], (0, 0)),  # nothing trades
            ([5], [5], (0, 0)),  # equal is not a trade
            ([6], [5], (5.5, 1)),
            ([], [1, 2], (0, 0)),
            ([9, 8], [], (0, 0)),
            ([], [], (0, 0)),
        ],
    )
    def test_examples(self, prices, costs, expected):
        assert points_equilibrium(prices, costs) == expected

    def test_matches_a_brute_force_search_on_random_schedules(self):
        rnd = random.Random(12)
        for _ in range(300):
            prices = sorted((rnd.randint(1, 20) for _ in range(rnd.randint(1, 8))), reverse=True)
            costs = sorted(rnd.randint(1, 20) for _ in range(rnd.randint(1, 8)))
            price, quantity = points_equilibrium(prices, costs)

            # Independent definition: the most units for which every one of
            # the first k pairs has a buyer valuing it above the seller's cost
            expected_quantity = max(
                k
                for k in range(0, min(len(prices), len(costs)) + 1)
                if all(prices[i] > costs[i] for i in range(k))
            )
            assert quantity == expected_quantity

            if quantity == 0:
                # when nothing trades, there is no equilibrium price
                assert price == 0
            else:
                # whenever units trade, the price is halfway between the last
                # traded cost and value, so it lies between them
                pair = quantity - 1
                assert price == (prices[pair] + costs[pair]) / 2
                assert costs[pair] < price < prices[pair]


class TestQuantityAtPrice:
    def test_sloped_demand_line(self):
        # Demand P = 12 - 2Q at a price of 8 -> Q = 2
        assert quantity_at_price(-2.0, 12.0, 8, 99, True) == 2.0

    def test_sloped_supply_line(self):
        # Supply P = 2Q at a price of 4 -> Q = 2
        assert quantity_at_price(2.0, 0.0, 4, 99, False) == 2.0

    def test_a_price_beyond_the_demand_line_gives_zero_not_a_negative(self):
        # Demand P = 12 - 2Q never reaches a price of 30: 30 is above where
        # the line meets the price axis, which would be a quantity of -9
        assert quantity_at_price(-2.0, 12.0, 30, 99, True) == 0

    def test_a_price_beyond_the_supply_line_gives_zero_not_a_negative(self):
        # Supply P = 2Q + 6 does not start until a price of 6
        assert quantity_at_price(2.0, 6.0, 2, 99, False) == 0

    def test_flat_demand_is_zero_above_its_height_and_the_fallback_at_or_below(self):
        assert quantity_at_price(0.0, 20.0, 25, 7.5, True) == 0
        assert quantity_at_price(0.0, 20.0, 20, 7.5, True) == 7.5
        assert quantity_at_price(0.0, 20.0, 15, 7.5, True) == 7.5

    def test_flat_supply_is_zero_below_its_height_and_the_fallback_at_or_above(self):
        assert quantity_at_price(0.0, 5.0, 3, 7.5, False) == 0
        assert quantity_at_price(0.0, 5.0, 5, 7.5, False) == 7.5
        assert quantity_at_price(0.0, 5.0, 8, 7.5, False) == 7.5


class TestFitMatchesPlainNumpy:
    """For ordinary markets, the fitted supply and demand lines equal a plain
    numpy least-squares fit."""

    def test_ordinary_markets_match_a_plain_numpy_fit(self):
        rnd = random.Random(99)
        for _ in range(100):
            costs = [rnd.randint(1, 30) for _ in range(rnd.randint(2, 8))]
            prices = [rnd.randint(1, 30) for _ in range(rnd.randint(2, 8))]
            result = intersection(market_from(costs, prices))

            # Recompute with plain numpy
            demand = sorted(prices, reverse=True)
            supply = sorted(costs)
            for line, key in ((demand, "demand"), (supply, "supply")):
                x = np.arange(1, len(line) + 1)
                A = np.vstack([x, np.ones(len(x))]).T
                slope, intercept = np.linalg.lstsq(A, np.array(line), rcond=None)[0]
                assert result[key + "_slope"] == round(slope, 2)
                assert result[key + "_intercept"] == round(intercept, 2)
