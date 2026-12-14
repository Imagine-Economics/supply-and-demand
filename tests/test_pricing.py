# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Tests for Producer.calculate_offer_price, one section per strategy."""

import pytest

import supply_and_demand as sd


def make_producer(pricing, marginal_cost=10, inventory=3, visible=(), producer_id=0):
    return sd.Producer(producer_id, 0, marginal_cost, inventory, 1.0, pricing, list(visible))


def offer(producer, producers=None, sim_round=0, history=None, **limits):
    """``limits`` may include minimum_sales_price and maximum_sales_price,
    which the Market normally supplies."""
    return producer.calculate_offer_price(
        producers if producers is not None else [producer],
        sim_round,
        history if history is not None else sd.MatchHistory(),
        **limits,
    )


class TestInitialState:
    def test_new_producer_starts_at_its_marginal_cost(self):
        p = make_producer("highest_visible", marginal_cost=12)
        assert p.offer_price == 12
        assert p.previous_price == 12
        assert p.current_inventory == p.total_inventory == 3
        assert p.profit_approach == "scanning"


@pytest.mark.parametrize(
    "pricing", ["highest_visible", "maximize_profit", "always_increase", "loyalty_pricing"]
)
class TestFloors:
    def test_offer_never_falls_below_marginal_cost(self, pricing):
        p = make_producer(pricing, marginal_cost=10)
        p.previous_price = 4  # somehow below cost
        p.offer_price = 4
        assert offer(p) >= 10

    def test_offer_is_at_least_the_market_minimum_sales_price(self, pricing):
        p = make_producer(pricing, marginal_cost=10)
        assert offer(p, minimum_sales_price=25) >= 25


def test_a_minimum_sales_price_of_minus_one_means_no_minimum():
    p = make_producer("always_increase", marginal_cost=10)
    p.previous_price = 10
    p.sold_previously = 3
    assert offer(p, minimum_sales_price=-1) == pytest.approx(10.3)


def test_producers_have_no_limits_unless_given_them():
    p = make_producer("always_increase", marginal_cost=10)
    p.previous_price = 10
    p.sold_previously = 3
    assert offer(p) == pytest.approx(10.3)


class TestAlwaysIncrease:
    def test_sold_out_raises_the_price_by_three_percent(self):
        p = make_producer("always_increase", marginal_cost=10, inventory=3)
        p.previous_price = 20
        p.sold_previously = 3
        assert offer(p) == pytest.approx(20.6)

    def test_partial_sales_lower_the_price_by_three_percent(self):
        p = make_producer("always_increase", marginal_cost=10, inventory=3)
        p.previous_price = 20
        p.sold_previously = 1
        assert offer(p) == pytest.approx(19.4)

    def test_no_sales_move_the_price_ten_percent_toward_cost(self):
        p = make_producer("always_increase", marginal_cost=10, inventory=3)
        p.previous_price = 20
        p.sold_previously = 0
        assert offer(p) == pytest.approx(19.0)

    def test_no_sales_at_cost_stays_at_cost(self):
        p = make_producer("always_increase", marginal_cost=10, inventory=3)
        p.sold_previously = 0
        assert offer(p) == 10

    def test_partial_sales_cannot_push_the_price_below_cost(self):
        p = make_producer("always_increase", marginal_cost=10, inventory=3)
        p.previous_price = 10
        p.sold_previously = 2
        assert offer(p) == 10  # 9.7 is floored at the marginal cost


class TestHighestVisible:
    def test_moves_a_tenth_of_the_way_toward_the_highest_visible_sale_price(self):
        rival = make_producer("fixed", marginal_cost=10, producer_id=1)
        rival.previous_price = 20
        rival.sold_previously = 2
        p = make_producer("highest_visible", marginal_cost=10, visible=[1])
        assert offer(p, [p, rival]) == pytest.approx(11.0)

    def test_rivals_that_did_not_sell_are_ignored(self):
        rival = make_producer("fixed", marginal_cost=10, producer_id=1)
        rival.previous_price = 20
        rival.sold_previously = 0
        p = make_producer("highest_visible", marginal_cost=10, visible=[1])
        assert offer(p, [p, rival]) == 10

    def test_rivals_it_cannot_see_are_ignored(self):
        rival = make_producer("fixed", marginal_cost=10, producer_id=1)
        rival.previous_price = 20
        rival.sold_previously = 2
        p = make_producer("highest_visible", marginal_cost=10, visible=[])
        assert offer(p, [p, rival]) == 10

    def test_uses_the_highest_of_several_visible_rivals(self):
        rivals = []
        for producer_id, price in [(1, 14), (2, 30), (3, 22)]:
            r = make_producer("fixed", marginal_cost=10, producer_id=producer_id)
            r.previous_price = price
            r.sold_previously = 1
            rivals.append(r)
        p = make_producer("highest_visible", marginal_cost=10, visible=[1, 2, 3])
        assert offer(p, [p] + rivals) == pytest.approx(12.0)

    def test_unsold_producer_with_nothing_to_chase_drifts_toward_cost(self):
        p = make_producer("highest_visible", marginal_cost=10)
        p.previous_price = 20
        p.sold_previously = 0
        assert offer(p) == pytest.approx(19.0)
        # A price cut is committed immediately.
        assert p.previous_price == pytest.approx(19.0)

    def test_price_increase_does_not_update_previous_price(self):
        rival = make_producer("fixed", marginal_cost=10, producer_id=1)
        rival.previous_price = 20
        rival.sold_previously = 2
        p = make_producer("highest_visible", marginal_cost=10, visible=[1])
        offer(p, [p, rival])
        assert p.previous_price == 10


class TestLoyaltyPricing:
    def history_with_loyal_consumers(self, producer_id, count):
        history = sd.MatchHistory()
        for consumer in range(count):
            history.record_match(producer_id, consumer)
        return history

    def test_without_history_the_offer_is_marginal_cost(self):
        p = make_producer("loyalty_pricing", marginal_cost=10)
        p.previous_price = 25
        assert offer(p) == 10

    def test_raises_price_when_it_holds_its_whole_loyal_base(self):
        p = make_producer("loyalty_pricing", marginal_cost=10, inventory=3)
        p.previous_price = 20
        p.sold_previously = 2
        history = self.history_with_loyal_consumers(p.id, 2)
        assert offer(p, history=history) == pytest.approx(21.0)

    def test_lowers_price_when_losing_more_than_half_its_loyal_base(self):
        p = make_producer("loyalty_pricing", marginal_cost=10, inventory=3)
        p.previous_price = 20
        p.sold_previously = 1
        history = self.history_with_loyal_consumers(p.id, 3)
        assert offer(p, history=history) == pytest.approx(19.0)

    def test_holds_price_between_half_and_all_of_the_loyal_base(self):
        p = make_producer("loyalty_pricing", marginal_cost=10, inventory=4)
        p.previous_price = 20
        p.offer_price = 20
        p.sold_previously = 2
        history = self.history_with_loyal_consumers(p.id, 3)
        assert offer(p, history=history) == 20

    def test_loyal_base_is_capped_at_inventory(self):
        # Five loyal consumers but room for only 2 sales: selling 2 holds
        # the (capped) loyal base, so the price rises.
        p = make_producer("loyalty_pricing", marginal_cost=10, inventory=2)
        p.previous_price = 20
        p.sold_previously = 2
        history = self.history_with_loyal_consumers(p.id, 5)
        assert offer(p, history=history) == pytest.approx(21.0)


class TestMaximizeProfitScanning:
    def test_first_round_offers_marginal_cost(self):
        p = make_producer("maximize_profit", marginal_cost=10)
        assert offer(p, sim_round=0) == 10
        assert p.profit_approach_value == 10

    def test_each_price_is_tried_three_times_then_raised_by_fifty_cents(self):
        p = make_producer("maximize_profit", marginal_cost=10)
        offers = [offer(p, sim_round=r) for r in range(7)]
        assert offers == [10, 10, 10, 10.5, 10.5, 10.5, 11.0]

    def test_repeated_calls_within_one_round_do_not_advance_the_scan(self):
        p = make_producer("maximize_profit", marginal_cost=10)
        offer(p, sim_round=0)
        offer(p, sim_round=1)
        first = offer(p, sim_round=2)
        second = offer(p, sim_round=2)
        third = offer(p, sim_round=2)
        assert first == second == third

    def test_scan_ends_after_three_unprofitable_rounds_above_cost(self):
        p = make_producer("maximize_profit", marginal_cost=10)
        p.profit_approach_value = 14.0
        p.previous_price = 14.0
        p.previous_profit = 0
        p.last_sim_round_update = 0
        offer(p, sim_round=1)
        offer(p, sim_round=2)
        assert p.profit_approach == "scanning"
        offer(p, sim_round=3)
        assert p.profit_approach == "refining"
        assert p.profit_approach_value == 0.5


class TestMaximizeProfitRefiningAndStable:
    def refining_producer(self):
        p = make_producer("maximize_profit", marginal_cost=10)
        p.profit_observations.add_profit_observation(20.0, 5.0)  # best price: 20
        p.profit_approach = "refining"
        p.profit_approach_value = 0.5
        p.last_sim_round_update = 0
        return p

    def test_refinement_probes_around_the_best_price_with_shrinking_steps(self):
        p = self.refining_producer()
        offers = [offer(p, sim_round=r) for r in range(1, 8)]
        assert offers == [20.5, 19.5, 20.25, 19.75, 20.125, 19.875, 20.0]

    def test_producer_becomes_stable_and_sticks_to_the_best_price(self):
        p = self.refining_producer()
        for r in range(1, 8):
            offer(p, sim_round=r)
        assert p.profit_approach == "stable"
        assert offer(p, sim_round=8) == 20.0
        assert offer(p, sim_round=9) == 20.0

    def test_stable_price_tracks_new_profit_observations(self):
        p = self.refining_producer()
        for r in range(1, 9):
            offer(p, sim_round=r)
        p.profit_observations.add_profit_observation(30.0, 50.0)
        assert offer(p, sim_round=9) == 30.0

    def test_reset_returns_the_producer_to_scanning(self):
        p = self.refining_producer()
        offer(p, sim_round=1)
        p.reset_profit_observations()
        assert p.profit_approach == "scanning"
        assert p.profit_approach_value == -1
        assert p.last_sim_round_update == -1
        assert p.num_tries == 0
        assert p.profit_hit_zero == 0
        assert all(b["num_obs"] == 0 for b in p.profit_observations.observation_list)
