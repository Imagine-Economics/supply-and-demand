# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Properties that must hold for every simulation, whatever the random draws.

Each scenario is run with several seeds. Because the seeds are fixed, a failure
is always reproducible.
"""

import json

import pandas as pd
import pytest
from helpers import build_market, build_random_market, consumer_dict, producer_dict, run_simulation

SCENARIOS = [
    ("highest_visible", "lowest_visible"),
    ("maximize_profit", "lowest_visible"),
    ("always_increase", "lowest_visible"),
    ("loyalty_pricing", "loyalty_searching"),
    ("always_increase", "loyalty_searching"),
]
SEEDS = [0, 1, 2]
ROUNDS = 25
EPSILON = 1e-9

MATCH_COLUMNS = [
    "round",
    "seller",
    "seller_order_number",
    "marginal_cost",
    "match_number",
    "seller_previous_price",
    "seller_sold_previously",
    "buyer",
    "buyer_order_number",
    "reservation_price",
    "buyer_match_number",
    "price",
]


@pytest.fixture(
    scope="module",
    params=[(s, p, c) for (p, c) in SCENARIOS for s in SEEDS],
    ids=lambda v: f"{v[1]}-{v[2]}-seed{v[0]}",
)
def simulation(request):
    seed, pricing, searching = request.param
    market = build_random_market(
        seed, num_producers=15, num_consumers=15, pricing=pricing, searching=searching
    )
    output = run_simulation(market, ROUNDS)
    return market, output


class TestOutputShape:
    def test_match_table_has_the_expected_columns(self, simulation):
        _, out = simulation
        assert list(out.matches.columns) == MATCH_COLUMNS

    def test_simulate_exchanges_returns_six_values(self, simulation):
        # sellers, buyers, matches, average prices, total matches, intersection
        market, _ = simulation
        raw = market.simulate_exchanges(1, 0, 0, [])
        assert len(raw) == 6

    def test_one_average_price_and_one_total_per_round(self, simulation):
        _, out = simulation
        assert len(out.average_prices) == ROUNDS
        assert len(out.total_matches) == ROUNDS

    def test_there_is_trade(self, simulation):
        _, out = simulation
        assert sum(out.total_matches) > 0

    def test_seller_and_buyer_tables_list_every_agent(self, simulation):
        market, out = simulation
        assert len(out.sellers) == market.num_producers
        assert len(out.buyers) == market.num_consumers
        assert list(out.sellers["seller"]) == list(range(1, market.num_producers + 1))
        assert list(out.buyers["buyer"]) == list(range(1, market.num_consumers + 1))

    def test_intersection_results_are_finite_numbers(self, simulation):
        # They are sent to the browser as JSON, which cannot carry
        # infinity or NaN.
        _, out = simulation
        json.dumps(out.intersection, default=float, allow_nan=False)

    def test_intersection_results_have_every_field(self, simulation):
        _, out = simulation
        assert set(out.intersection) == {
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
        }


class TestEconomicInvariants:
    def test_no_one_trades_at_a_loss(self, simulation):
        _, out = simulation
        m = out.matches
        assert (m["price"] >= m["marginal_cost"] - EPSILON).all()
        assert (m["price"] <= m["reservation_price"] + EPSILON).all()

    def test_trade_volume_never_exceeds_supply_or_demand(self, simulation):
        market, out = simulation
        supply = sum(p.total_inventory for p in market.producers)
        demand = sum(c.total_demand for c in market.consumers)
        assert max(out.total_matches) <= min(supply, demand)

    def test_sellers_never_sell_more_than_their_inventory(self, simulation):
        _, out = simulation
        inventory = out.sellers.set_index("seller")["inventory"]
        counts = out.matches.groupby(["round", "seller"]).size().reset_index(name="n")
        assert (counts["n"] <= counts["seller"].map(inventory)).all()

    def test_buyers_never_buy_more_than_their_demand(self, simulation):
        _, out = simulation
        demand = out.buyers.set_index("buyer")["demand"]
        counts = out.matches.groupby(["round", "buyer"]).size().reset_index(name="n")
        assert (counts["n"] <= counts["buyer"].map(demand)).all()

    def test_match_numbers_count_up_from_one_for_each_seller(self, simulation):
        _, out = simulation
        for _, group in out.matches.groupby(["round", "seller"]):
            assert sorted(group["match_number"]) == list(range(1, len(group) + 1))
            assert group["seller_sold_previously"].max() == len(group)

    def test_match_numbers_count_up_from_one_for_each_buyer(self, simulation):
        _, out = simulation
        for _, group in out.matches.groupby(["round", "buyer"]):
            assert sorted(group["buyer_match_number"]) == list(range(1, len(group) + 1))

    def test_per_round_totals_agree_with_the_match_table(self, simulation):
        _, out = simulation
        per_round = out.matches.groupby("round").size()
        for round_number, total in enumerate(out.total_matches):
            assert per_round.get(round_number, 0) == total

    def test_average_price_agrees_with_the_match_table(self, simulation):
        _, out = simulation
        per_round = out.matches.groupby("round")["price"].mean()
        for round_number, average in enumerate(out.average_prices):
            expected = round(per_round[round_number], 2) if round_number in per_round else 0
            assert average == pytest.approx(expected, abs=0.011)

    def test_inventories_and_demands_are_never_overdrawn(self, simulation):
        market, _ = simulation
        assert all(0 <= p.current_inventory <= p.total_inventory for p in market.producers)
        assert all(0 <= c.current_demand <= c.total_demand for c in market.consumers)


class TestRoundNumbering:
    def test_round_numbers_start_at_beginning_round(self):
        market = build_random_market(0, 10, 10)
        out = run_simulation(market, num_rounds=6, beginning_round=40)
        assert set(out.matches["round"]) <= set(range(40, 46))
        assert out.matches["round"].min() >= 40

    def test_a_second_run_continues_the_same_market(self):
        market = build_random_market(0, 10, 10)
        first = run_simulation(market, num_rounds=5, beginning_round=0)
        second = run_simulation(market, num_rounds=5, beginning_round=5)
        assert len(first.average_prices) == len(second.average_prices) == 5
        assert set(second.matches["round"]) <= set(range(5, 10))

    def test_zero_rounds_produce_empty_results(self):
        market = build_random_market(0, 10, 10)
        out = run_simulation(market, num_rounds=0)
        assert out.average_prices == []
        assert out.total_matches == []
        assert len(out.matches) == 0


class TestReproducibility:
    @pytest.mark.parametrize("pricing,searching", SCENARIOS)
    def test_same_seed_gives_identical_results(self, pricing, searching):
        def run():
            market = build_random_market(7, 12, 12, pricing, searching)
            return run_simulation(market, 15)

        first, second = run(), run()
        assert first.average_prices == second.average_prices
        assert first.total_matches == second.total_matches
        pd.testing.assert_frame_equal(first.matches, second.matches)
        pd.testing.assert_frame_equal(first.sellers, second.sellers)
        pd.testing.assert_frame_equal(first.buyers, second.buyers)

    def test_different_seeds_give_different_markets(self):
        a = run_simulation(build_random_market(1, 12, 12), 15)
        b = run_simulation(build_random_market(2, 12, 12), 15)
        assert a.average_prices != b.average_prices


class TestSalesPriceFloor:
    @pytest.mark.parametrize("pricing", ["highest_visible", "maximize_profit", "always_increase"])
    def test_no_trade_happens_below_the_minimum_sales_price(self, pricing):
        market = build_random_market(3, 15, 15, pricing=pricing, mc=(1, 20), rp=(10, 40))
        market.set_minimum_sales_price(12)
        out = run_simulation(market, 25)
        assert len(out.matches) > 0
        assert (out.matches["price"] >= 12 - EPSILON).all()


class TestInterventions:
    def test_a_new_intervention_restarts_profit_search(self):
        market = build_random_market(0, 6, 6, pricing="maximize_profit")
        for p in market.producers:
            p.profit_approach = "stable"
        run_simulation(market, num_rounds=1, intervention=1)
        assert all(p.profit_approach == "scanning" for p in market.producers)

    def test_profit_search_is_kept_when_there_is_no_new_intervention(self):
        market = build_random_market(0, 6, 6, pricing="maximize_profit")
        for p in market.producers:
            p.profit_approach = "stable"
        run_simulation(market, num_rounds=1, intervention=0)
        assert all(p.profit_approach == "stable" for p in market.producers)


class TestReplayingPreviousMatches:
    def test_given_matches_are_replayed_every_round(self):
        market = build_random_market(0, 8, 8)
        first = run_simulation(market, num_rounds=10)
        last_round = first.matches["round"].max()
        previous = first.matches[first.matches["round"] == last_round]
        replay = previous.to_dict("records")

        second = run_simulation(market, num_rounds=4, beginning_round=10, matches=replay)
        assert second.total_matches == [len(replay)] * 4
        per_round = second.matches.groupby("round")["price"].apply(lambda s: sorted(s))
        expected = sorted(previous["price"])
        for prices in per_round:
            assert prices == expected


class TestLoyaltyMatching:
    """A loyal buyer pays up to its threshold as a percentage premium over the
    cheapest price it can see."""

    TRIALS = 30

    def sellers_chosen(self, loyal_seller_price):
        chosen = []
        for seed in range(self.TRIALS):
            market = build_market(
                [producer_dict(0, 10), producer_dict(1, loyal_seller_price)],
                [consumer_dict(0, 30, searching="loyalty_searching")],
                seed=seed,
            )
            market.match_history.record_match(1, 0)
            market.match_history._data[(1, 0)]["threshold"] = 0.25
            out = run_simulation(market, num_rounds=1)
            assert out.total_matches == [1]
            chosen.append(int(out.matches["seller"].iloc[0]))
        return chosen

    def test_buyer_returns_to_a_favorite_within_the_threshold(self):
        # 12 is 20% above the cheapest price of 10, inside the 25% threshold
        assert self.sellers_chosen(12) == [2] * self.TRIALS

    def test_buyer_switches_when_the_favorite_is_beyond_the_threshold(self):
        # 13 is 30% above the cheapest price of 10, outside the 25% threshold
        assert self.sellers_chosen(13) == [1] * self.TRIALS

    def test_buyer_without_loyalty_searching_just_finds_a_trade(self):
        # A non-loyal buyer ignores history, so either seller may be chosen,
        # but with these prices a trade always happens.
        for seed in range(5):
            market = build_market(
                [producer_dict(0, 10), producer_dict(1, 12)],
                [consumer_dict(0, 30, searching="lowest_visible")],
                seed=seed,
            )
            market.match_history.record_match(1, 0)
            assert run_simulation(market, num_rounds=1).total_matches == [1]


class TestHandBuiltMarkets:
    def test_a_single_trade_happens_at_the_sellers_price(self):
        market = build_market([producer_dict(0, 6)], [consumer_dict(0, 10)])
        out = run_simulation(market, num_rounds=1)
        assert out.total_matches == [1]
        assert list(out.matches["price"]) == [6]
        assert list(out.matches["seller"]) == [1]
        assert list(out.matches["buyer"]) == [1]

    def test_no_trade_when_the_buyer_values_the_good_below_cost(self):
        market = build_market([producer_dict(0, 12)], [consumer_dict(0, 10)])
        out = run_simulation(market, num_rounds=3)
        assert out.total_matches == [0, 0, 0]
        assert out.average_prices == [0, 0, 0]
        assert len(out.matches) == 0

    def test_scarce_inventory_limits_the_number_of_trades(self):
        market = build_market(
            [producer_dict(0, 5, inventory=2)],
            [consumer_dict(0, 9), consumer_dict(1, 20), consumer_dict(2, 15), consumer_dict(3, 6)],
        )
        out = run_simulation(market, num_rounds=1)
        # Only two units exist and four buyers can afford them. Prices are
        # fixed at the producer's cost of 5, so the matching order is random;
        # all that is guaranteed is the count and the price.
        assert out.total_matches == [2]
        assert list(out.matches["price"]) == [5, 5]

    def test_a_seller_with_inventory_serves_several_buyers(self):
        market = build_market(
            [producer_dict(0, 5, inventory=3)], [consumer_dict(i, 20) for i in range(3)]
        )
        out = run_simulation(market, num_rounds=1)
        assert out.total_matches == [3]
        assert sorted(out.matches["match_number"]) == [1, 2, 3]
        assert sorted(out.matches["buyer"]) == [1, 2, 3]

    def test_a_buyer_with_larger_demand_buys_several_units(self):
        market = build_market(
            [producer_dict(0, 5, inventory=2), producer_dict(1, 6, inventory=2)],
            [consumer_dict(0, 20, demand=3)],
        )
        out = run_simulation(market, num_rounds=1)
        assert out.total_matches == [3]
        assert sorted(out.matches["buyer_match_number"]) == [1, 2, 3]

    def test_the_average_price_is_the_mean_of_the_exchange_prices(self):
        market = build_market(
            [producer_dict(0, 4), producer_dict(1, 8)], [consumer_dict(0, 20), consumer_dict(1, 20)]
        )
        out = run_simulation(market, num_rounds=1)
        assert out.total_matches == [2]
        assert out.average_prices == [6.0]
