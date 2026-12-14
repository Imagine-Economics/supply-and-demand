# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Tests for building and modifying a Market (everything before simulating)."""

from helpers import build_market, build_random_market, consumer_dict, producer_dict

import supply_and_demand as sd


class TestAddProducers:
    def test_ids_are_sequential_and_attributes_are_in_range(self):
        market = build_random_market(
            1, num_producers=12, num_consumers=0, mc=(3, 9), inventory=(2, 4)
        )
        assert market.num_producers == 12
        assert [p.id for p in market.producers] == list(range(12))
        for p in market.producers:
            assert 3 <= p.marginal_cost <= 9
            assert 2 <= p.total_inventory <= 4
            assert p.current_inventory == p.total_inventory

    def test_marginal_costs_ascend_with_producer_id(self):
        market = build_random_market(2, num_producers=15, num_consumers=0)
        costs = [p.marginal_cost for p in market.producers]
        assert costs == sorted(costs)

    def test_marginal_costs_have_one_decimal_place(self):
        market = build_random_market(3, num_producers=15, num_consumers=0)
        for p in market.producers:
            assert round(p.marginal_cost, 1) == p.marginal_cost

    def test_visibility_sample_has_the_requested_size_without_repeats(self):
        market = build_random_market(4, num_producers=10, num_consumers=0, visibility=(0.5, 0.5))
        for p in market.producers:
            visible = list(p.visible_producers)
            assert len(visible) == 5
            assert len(set(visible)) == 5
            assert all(0 <= v < 10 for v in visible)

    def test_a_second_batch_extends_everyones_visibility(self):
        market = build_random_market(5, num_producers=4, num_consumers=0, visibility=(1.0, 1.0))
        market.add_producers(2, 1, 10, 1, 1, 1.0, 1.0, "highest_visible", 1)
        assert market.num_producers == 6
        assert [p.id for p in market.producers] == list(range(6))
        # The original four now also see both new producers.
        for p in list(market.producers)[:4]:
            assert {4, 5} <= set(p.visible_producers)
        assert [p.intervention_number for p in market.producers] == [0, 0, 0, 0, 1, 1]

    def test_same_seed_gives_the_same_market(self):
        first = build_random_market(11)
        second = build_random_market(11)
        assert [p.marginal_cost for p in first.producers] == [
            p.marginal_cost for p in second.producers
        ]
        assert [list(p.visible_producers) for p in first.producers] == [
            list(p.visible_producers) for p in second.producers
        ]
        assert [c.reservation_price for c in first.consumers] == [
            c.reservation_price for c in second.consumers
        ]


class TestAddConsumers:
    def test_ids_are_sequential_and_attributes_are_in_range(self):
        market = build_random_market(
            1, num_producers=10, num_consumers=12, rp=(4, 25), demand=(1, 5)
        )
        assert market.num_consumers == 12
        assert [c.id for c in market.consumers] == list(range(12))
        for c in market.consumers:
            assert 4 <= c.reservation_price <= 25
            assert 1 <= c.total_demand <= 5
            assert c.current_demand == c.total_demand

    def test_consumers_see_only_existing_producers(self):
        market = build_random_market(2, num_producers=10, num_consumers=8, visibility=(0.5, 0.5))
        for c in market.consumers:
            assert len(set(c.visible_producers)) == 5
            assert all(0 <= v < 10 for v in c.visible_producers)

    def test_adding_producers_later_extends_consumer_visibility(self):
        market = build_random_market(3, num_producers=4, num_consumers=3, visibility=(1.0, 1.0))
        market.add_producers(2, 1, 10, 1, 1, 1.0, 1.0, "highest_visible", 1)
        for c in market.consumers:
            assert set(c.visible_producers) == set(range(6))

    def test_searching_style_is_stored(self):
        market = build_random_market(4, searching="loyalty_searching")
        assert all(c.searching == "loyalty_searching" for c in market.consumers)


class TestOrderNumbers:
    def test_producers_are_ordered_by_cost_with_inventory_taking_up_slots(self):
        market = build_market(
            [
                producer_dict(0, 5, inventory=2),
                producer_dict(1, 3, inventory=1),
                producer_dict(2, 8, inventory=3),
            ],
            [],
        )
        orders = {p.id: p.order_number for p in market.producers}
        # cheapest first: id1 takes slot 1, id0 takes slots 2-3, id2 starts at 4
        assert orders == {1: 1, 0: 2, 2: 4}

    def test_consumers_are_ordered_by_reservation_price_descending(self):
        market = build_market(
            [],
            [
                consumer_dict(0, 10, demand=1),
                consumer_dict(1, 30, demand=2),
                consumer_dict(2, 20, demand=1),
            ],
        )
        orders = {c.id: c.order_number for c in market.consumers}
        assert orders == {1: 1, 2: 3, 0: 4}


class TestFromList:
    def test_previous_matches_restore_seller_state(self):
        seed_matches = [{"seller": 2, "seller_previous_price": 7.5, "seller_sold_previously": 2}]
        market = sd.Market()
        market.add_producers_from_list(
            [
                producer_dict(0, 5, visible_producers=[0, 1]),
                producer_dict(1, 6, visible_producers=[0, 1]),
            ],
            seed_matches,
        )
        assert market.producers[1].previous_price == 7.5
        assert market.producers[1].sold_previously == 2
        assert market.producers[0].sold_previously == 0

    def test_counts_are_updated(self):
        market = build_market([producer_dict(0, 5), producer_dict(1, 6)], [consumer_dict(0, 9)])
        assert market.num_producers == 2
        assert market.num_consumers == 1


class TestModifyProducers:
    def make(self):
        return build_market(
            [producer_dict(i, mc) for i, mc in enumerate([2, 4, 6, 8])], [consumer_dict(0, 20)]
        )

    def test_modify_only_producers_inside_the_filter(self):
        market = self.make()
        market.modify_producers(
            4,
            6,
            -1,
            -1,
            -1,
            -1,  # filter: 4 <= mc <= 6
            -1,
            -1,
            5,
            5,
            -1,
            -1,
        )  # modify: inventory = 5
        assert [p.total_inventory for p in market.producers] == [1, 5, 5, 1]

    def test_filter_is_inclusive(self):
        market = self.make()
        market.modify_producers(4, 4, -1, -1, -1, -1, -1, -1, 3, 3, -1, -1)
        assert [p.total_inventory for p in market.producers] == [1, 3, 1, 1]

    def test_no_filter_modifies_everyone(self):
        market = self.make()
        market.modify_producers(-1, -1, -1, -1, -1, -1, -1, -1, 2, 2, -1, -1)
        assert all(p.total_inventory == 2 for p in market.producers)

    def test_filters_combine(self):
        market = self.make()
        market.producers[2].total_inventory = 3
        # mc between 4 and 8 AND inventory between 3 and 3 -> only producer 2
        market.modify_producers(4, 8, 3, 3, -1, -1, -1, -1, 9, 9, -1, -1)
        assert [p.total_inventory for p in market.producers] == [1, 1, 9, 1]

    def test_modify_marginal_cost(self):
        market = self.make()
        market.modify_producers(2, 2, -1, -1, -1, -1, 50, 50, -1, -1, -1, -1)
        assert [p.marginal_cost for p in market.producers] == [50, 4, 6, 8]

    def test_modify_visibility_resamples_the_visible_producers(self):
        market = self.make()
        market.modify_producers(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0.5, 0.5)
        for p in market.producers:
            assert p.visibility_percent == 0.5
            assert len(p.visible_producers) == 2

    def test_order_numbers_are_recomputed(self):
        market = self.make()
        market.modify_producers(4, 6, -1, -1, -1, -1, -1, -1, 5, 5, -1, -1)
        assert [p.order_number for p in market.producers] == [1, 2, 7, 12]


class TestModifyConsumers:
    def make(self):
        return build_market(
            [producer_dict(0, 5)], [consumer_dict(i, rp) for i, rp in enumerate([10, 15, 20, 25])]
        )

    def test_modify_only_consumers_inside_the_filter(self):
        market = self.make()
        market.modify_consumers(
            15,
            20,
            -1,
            -1,
            -1,
            -1,  # filter: 15 <= rp <= 20
            -1,
            -1,
            4,
            4,
            -1,
            -1,
        )  # modify: demand = 4
        assert [c.total_demand for c in market.consumers] == [1, 4, 4, 1]

    def test_modify_reservation_price(self):
        market = self.make()
        market.modify_consumers(10, 10, -1, -1, -1, -1, 40, 40, -1, -1, -1, -1)
        assert [c.reservation_price for c in market.consumers] == [40, 15, 20, 25]

    def test_order_numbers_are_recomputed(self):
        market = self.make()
        market.modify_consumers(10, 10, -1, -1, -1, -1, 40, 40, -1, -1, -1, -1)
        # highest reservation price (40) now comes first
        assert market.consumers[0].order_number == 1


class TestResets:
    def test_reset_inventories_and_demands(self):
        market = build_market([producer_dict(0, 5, inventory=3)], [consumer_dict(0, 9, demand=2)])
        market.producers[0].current_inventory = 0
        market.consumers[0].current_demand = 0
        market.reset_inventories()
        market.reset_demands()
        assert market.producers[0].current_inventory == 3
        assert market.consumers[0].current_demand == 2

    def test_reset_sold_previously_also_clears_profit(self):
        market = build_market([producer_dict(0, 5)], [consumer_dict(0, 9)])
        market.producers[0].sold_previously = 4
        market.producers[0].previous_profit = 12
        market.reset_sold_previously()
        assert market.producers[0].sold_previously == 0
        assert market.producers[0].previous_profit == 0


class TestAddByKeyword:
    """The random add methods take their ranges as documented keyword names."""

    def test_add_producers_and_add_consumers_accept_keyword_arguments(self):
        market = sd.Market()
        market.add_producers(
            num_to_add=6,
            marginal_cost_min=3,
            marginal_cost_max=9,
            inventory_min=2,
            inventory_max=4,
            visibility_percent_min=1.0,
            visibility_percent_max=1.0,
            pricing="highest_visible",
            intervention_number=0,
        )
        market.add_consumers(
            num_to_add=5,
            reservation_price_min=5,
            reservation_price_max=12,
            demand_min=2,
            demand_max=3,
            visibility_percent_min=1.0,
            visibility_percent_max=1.0,
            searching="lowest_visible",
            intervention_number=0,
        )
        assert market.num_producers == 6
        assert market.num_consumers == 5
        for p in market.producers:
            assert 3 <= p.marginal_cost <= 9
            assert 2 <= p.total_inventory <= 4
        for c in market.consumers:
            assert 5 <= c.reservation_price <= 12
            assert 2 <= c.total_demand <= 3
