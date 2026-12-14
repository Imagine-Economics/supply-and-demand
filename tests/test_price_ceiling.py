# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Tests for the market's maximum sales price (a price ceiling).

It works like the minimum sales price: the Market owns the value and hands it
to a producer each time the producer calculates an offer, and the offer is
pulled down to the ceiling if it is above it. One extra rule applies to a
ceiling: a producer whose marginal cost is above it cannot sell without a
loss, so it stays out of the market.

Because the Market owns both limits, producers added after a limit is set are
subject to it too (see TestProducersAddedLater).
"""

import pandas as pd
import pytest
from helpers import build_market, build_random_market, consumer_dict, producer_dict, run_simulation

import supply_and_demand as sd

STRATEGIES = ["highest_visible", "maximize_profit", "always_increase"]


def make_producer(pricing="always_increase", marginal_cost=10, inventory=3):
    return sd.Producer(0, 0, marginal_cost, inventory, 1.0, pricing, [])


def offer(producer, **limits):
    return producer.calculate_offer_price([producer], 0, sd.MatchHistory(), **limits)


class TestProducerOffers:
    def test_there_is_no_maximum_by_default(self):
        p = make_producer()
        assert not p.is_priced_out()
        p.previous_price = 200
        p.sold_previously = 3
        assert offer(p) == pytest.approx(206)

    def test_a_maximum_of_minus_one_means_no_maximum(self):
        p = make_producer()
        assert not p.is_priced_out(-1)
        p.previous_price = 200
        p.sold_previously = 3
        assert offer(p, maximum_sales_price=-1) == pytest.approx(206)

    def test_an_offer_above_the_maximum_is_pulled_down_to_it(self):
        p = make_producer(marginal_cost=10)
        p.previous_price = 20
        p.sold_previously = 3  # would raise the price to 20.6
        assert offer(p, maximum_sales_price=15) == 15

    def test_an_offer_below_the_maximum_is_untouched(self):
        p = make_producer(marginal_cost=10)
        p.previous_price = 20
        p.sold_previously = 3
        assert offer(p, maximum_sales_price=30) == pytest.approx(20.6)

    def test_an_offer_exactly_at_the_maximum_is_allowed(self):
        p = make_producer(marginal_cost=10)
        p.previous_price = 20
        p.sold_previously = 3
        assert offer(p, maximum_sales_price=20.6) == pytest.approx(20.6)

    @pytest.mark.parametrize(
        "pricing", ["highest_visible", "maximize_profit", "always_increase", "loyalty_pricing"]
    )
    def test_every_pricing_strategy_respects_the_maximum(self, pricing):
        p = make_producer(pricing, marginal_cost=10)
        p.previous_price = 40
        p.offer_price = 40
        p.sold_previously = 3
        assert offer(p, maximum_sales_price=12) <= 12

    def test_a_producer_with_cost_above_the_maximum_is_priced_out(self):
        p = make_producer(marginal_cost=12)
        assert p.is_priced_out(8)

    def test_cost_equal_to_the_maximum_can_still_sell(self):
        p = make_producer(marginal_cost=8)
        assert not p.is_priced_out(8)
        p.previous_price = 8
        p.sold_previously = 3
        assert offer(p, maximum_sales_price=8) == 8

    def test_a_priced_out_producer_never_offers_below_its_cost(self):
        p = make_producer(marginal_cost=12)
        p.previous_price = 20
        p.sold_previously = 3
        assert offer(p, maximum_sales_price=8) == 12

    def test_minimum_and_maximum_together_keep_the_offer_in_range(self):
        for previous in (3, 20):
            p = make_producer(marginal_cost=1)
            p.previous_price = previous
            p.sold_previously = 2
            assert 5 <= offer(p, minimum_sales_price=5, maximum_sales_price=8) <= 8


class TestMarketSetting:
    def test_the_market_records_both_limits(self):
        market = build_random_market(0, 6, 6)
        assert market.minimum_sales_price == -1
        assert market.maximum_sales_price == -1
        market.set_minimum_sales_price(3)
        market.set_maximum_sales_price(9)
        assert market.minimum_sales_price == 3
        assert market.maximum_sales_price == 9

    def test_minus_one_removes_the_maximum(self):
        market = build_market([producer_dict(0, 12)], [])
        market.set_maximum_sales_price(9)
        market.set_maximum_sales_price(-1)
        market.reset_inventories()
        assert market.producers[0].current_inventory == 1

    def test_priced_out_producers_have_no_inventory_each_round(self):
        market = build_market(
            [producer_dict(i, mc, inventory=2) for i, mc in enumerate([2, 4, 6, 8])], []
        )
        market.set_maximum_sales_price(5)
        market.reset_inventories()
        assert [p.current_inventory for p in market.producers] == [2, 2, 0, 0]

    def test_lifting_the_maximum_restores_inventory(self):
        market = build_market(
            [producer_dict(i, mc, inventory=2) for i, mc in enumerate([2, 4, 6, 8])], []
        )
        market.set_maximum_sales_price(5)
        market.reset_inventories()
        market.set_maximum_sales_price(-1)
        market.reset_inventories()
        assert [p.current_inventory for p in market.producers] == [2, 2, 2, 2]


class TestProducersAddedLater:
    """Limits set on the market apply to producers added afterwards, whether
    they are created randomly (add_producers) or restored from a previous
    simulation (add_producers_from_list)."""

    def late_producers_market(self, seed=3):
        market = build_random_market(seed, 10, 20, "always_increase", mc=(8, 14), rp=(10, 40))
        return market

    def test_a_minimum_applies_to_producers_added_after_it_is_set(self):
        market = self.late_producers_market()
        market.set_minimum_sales_price(12)
        # New, cheap sellers: without the floor they would offer far below 12
        market.add_producers(5, 1, 4, 2, 3, 1.0, 1.0, "always_increase", 1)
        out = run_simulation(market, 25)
        new_seller_rows = out.matches[out.matches["seller"] > 10]
        assert len(new_seller_rows) > 0
        assert (out.matches["price"] >= 12 - 1e-9).all()

    def test_a_maximum_applies_to_producers_added_after_it_is_set(self):
        market = self.late_producers_market()
        market.set_maximum_sales_price(9)
        # New sellers: some priced out (cost above 9), the rest capped at 9
        market.add_producers(6, 5, 20, 2, 3, 1.0, 1.0, "always_increase", 1)
        out = run_simulation(market, 25)
        new_seller_rows = out.matches[out.matches["seller"] > 10]
        assert len(new_seller_rows) > 0
        assert (out.matches["price"] <= 9 + 1e-9).all()
        assert (out.matches["marginal_cost"] <= 9).all()

    def test_a_maximum_applies_to_producers_restored_from_a_list(self):
        market = sd.Market()
        market.set_maximum_sales_price(5)
        market.add_consumers_from_list(
            [consumer_dict(0, 30, demand=3, visible_producers=[0, 1, 2])]
        )
        market.add_producers_from_list(
            [
                producer_dict(0, 2, pricing="always_increase", visible_producers=[0, 1, 2]),
                producer_dict(1, 4, pricing="always_increase", visible_producers=[0, 1, 2]),
                producer_dict(2, 9, pricing="always_increase", visible_producers=[0, 1, 2]),
            ],
            [],
        )
        out = run_simulation(market, 15)
        assert len(out.matches) > 0
        assert (out.matches["price"] <= 5 + 1e-9).all()
        assert 3 not in set(out.matches["seller"])  # cost 9 is priced out

    def test_a_limit_set_before_any_producers_exist_still_applies(self):
        market = sd.Market()
        market.set_minimum_sales_price(12)
        market.add_producers(6, 1, 5, 1, 2, 1.0, 1.0, "always_increase", 0)
        market.add_consumers(10, 15, 40, 1, 2, 1.0, 1.0, "lowest_visible", 0)
        out = run_simulation(market, 15)
        assert len(out.matches) > 0
        assert (out.matches["price"] >= 12 - 1e-9).all()


class TestSimulationWithACeiling:
    @pytest.mark.parametrize("pricing", STRATEGIES)
    @pytest.mark.parametrize("ceiling", [6, 8])
    def test_no_exchange_ever_happens_above_the_ceiling(self, pricing, ceiling):
        for seed in range(3):
            market = build_random_market(seed, 15, 15, pricing=pricing)
            market.set_maximum_sales_price(ceiling)
            out = run_simulation(market, 30)
            assert len(out.matches) > 0
            assert (out.matches["price"] <= ceiling + 1e-9).all()

    @pytest.mark.parametrize("pricing", STRATEGIES)
    def test_sellers_with_cost_above_the_ceiling_never_sell(self, pricing):
        market = build_random_market(1, 15, 15, pricing=pricing)
        market.set_maximum_sales_price(7)
        out = run_simulation(market, 30)
        assert (out.matches["marginal_cost"] <= 7).all()
        assert (out.matches["price"] >= out.matches["marginal_cost"] - 1e-9).all()

    @pytest.mark.parametrize("pricing", STRATEGIES)
    def test_a_binding_ceiling_causes_a_shortage(self, pricing):
        """Quantity traded falls to the units that sellers can supply at the
        ceiling, below the unregulated quantity."""

        def last_quantity(ceiling):
            market = build_random_market(2, 20, 20, pricing=pricing)
            if ceiling:
                market.set_maximum_sales_price(ceiling)
            out = run_simulation(market, 40)
            units = sum(
                p.total_inventory for p in market.producers if p.marginal_cost <= (ceiling or 1000)
            )
            return sum(out.total_matches[-10:]) / 10, units

        free_trades, _ = last_quantity(None)
        capped_trades, units_at_ceiling = last_quantity(8)
        assert capped_trades < free_trades
        assert capped_trades <= units_at_ceiling

    def test_trade_volume_matches_the_hand_calculation(self):
        # Sellers cost 2, 4, 6, 8, 10 (one unit each) and buyers value 10, 8,
        # 6, 4, 2. With a ceiling of 4, only the sellers costing 2 and 4 can
        # supply, and every buyer valuing at least 4 can afford them.
        market = build_market(
            [producer_dict(i, mc) for i, mc in enumerate([2, 4, 6, 8, 10])],
            [consumer_dict(i, rp) for i, rp in enumerate([10, 8, 6, 4, 2])],
        )
        market.set_maximum_sales_price(4)
        out = run_simulation(market, 10)
        assert out.total_matches == [2] * 10
        assert set(out.matches["seller"]) == {1, 2}
        assert (out.matches["price"] <= 4).all()

    def test_a_ceiling_above_every_price_changes_nothing(self):
        def run(ceiling):
            market = build_random_market(5, 12, 12, "maximize_profit")
            if ceiling:
                market.set_maximum_sales_price(ceiling)
            return run_simulation(market, 20)

        plain, loose = run(None), run(100)
        assert plain.average_prices == loose.average_prices
        pd.testing.assert_frame_equal(plain.matches, loose.matches)

    def test_the_simulation_agrees_with_the_reported_induced_quantity(self):
        market = build_random_market(0, 20, 20, "highest_visible")
        market.set_maximum_sales_price(6)
        out = run_simulation(market, 40)
        induced = out.intersection["curve_induced_quantity"]
        traded = sum(out.total_matches[-10:]) / 10
        # The induced quantity comes from a fitted straight line, so allow
        # a few units of slack.
        assert induced > 0
        assert abs(traded - induced) <= 3

    def test_removing_the_ceiling_lets_expensive_sellers_trade_again(self):
        market = build_market(
            [producer_dict(i, mc) for i, mc in enumerate([2, 4, 6, 8, 10])],
            [consumer_dict(i, rp) for i, rp in enumerate([10, 8, 6, 4, 2])],
        )
        market.set_maximum_sales_price(4)
        capped = run_simulation(market, 5)
        market.set_maximum_sales_price(-1)
        freed = run_simulation(market, 5, beginning_round=5)
        assert set(capped.matches["seller"]) == {1, 2}
        # Sellers 3 and 4 (costs 6 and 8) are priced out under the ceiling and
        # trade once it is lifted. (Seller 5, cost 10, still cannot trade: with
        # fixed prices every buyer's bid is the cheapest price it can see.)
        assert {3, 4} <= set(freed.matches["seller"])
        assert max(freed.matches["price"]) > 4

    def test_a_ceiling_below_every_cost_stops_all_trade(self):
        market = build_market(
            [producer_dict(i, mc) for i, mc in enumerate([5, 6, 7])],
            [consumer_dict(0, 20, demand=3)],
        )
        market.set_maximum_sales_price(3)
        out = run_simulation(market, 5)
        assert out.total_matches == [0] * 5
        assert out.average_prices == [0] * 5
