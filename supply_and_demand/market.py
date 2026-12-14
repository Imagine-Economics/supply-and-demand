# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""The market in which producers and consumers meet and trade."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .consumer import Consumer
from .equilibrium import curve_equilibrium, fit_line, points_equilibrium, quantity_at_price
from .match import ProducerConsumerMatch
from .match_history import MatchHistory
from .producer import NO_PRICE_LIMIT, Producer

# The names of the values returned by Market.find_intersection, in order
INTERSECTION_KEYS = (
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
)

# The columns of the match results data frame, in order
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

# The value of an induced price or quantity that stands for "none", which is
# used when no limit on sales prices changes the equilibrium
NO_INDUCED_VALUE = -1

# The value of a filter or modify range limit that stands for "not
# specified": a filter with an unspecified limit is skipped, and a
# modification with an unspecified limit changes nothing
UNSPECIFIED = -1

# The prices of randomly generated producers and consumers are whole
# multiples of 1 / PRICE_SCALE (that is, they have one decimal place), and
# their visibility percents are whole multiples of 1 / VISIBILITY_SCALE
# (that is, they have two decimal places)
PRICE_SCALE = 10
VISIBILITY_SCALE = 100

# The number of decimal places that average exchange prices are rounded to
AVERAGE_PRICE_DECIMALS = 2


class Market:
    """A market of producers and consumers that trade over a series of rounds.

    The market holds the producers and consumers, the history of matches
    between them, and any limits on the sales price. Each round, producers
    set offer prices, consumers set bid prices, and the market matches them
    up (see ``simulate_exchanges``).

    The market owns the minimum and maximum sales prices and passes them to
    producers whenever they calculate an offer price, so producers added at
    any point (before or after the limits are set) are always subject to
    them.

    Attributes:
        num_producers: The number of producers in the market.
        num_consumers: The number of consumers in the market.
        producers: A deque of the market's Producer objects. A producer's
            number is its index in this deque.
        consumers: A deque of the market's Consumer objects. A consumer's
            number is its index in this deque.
        rng: The numpy random number generator used to draw the
            characteristics of new and modified producers and consumers.
        minimum_sales_price: The lowest price at which a sale can take
            place, or NO_PRICE_LIMIT if the market has no minimum.
        maximum_sales_price: The highest price at which a sale can take
            place, or NO_PRICE_LIMIT if the market has no maximum.
        match_history: The MatchHistory of the matches that have been made
            between producers and consumers, which is used for loyalty.
    """

    def __init__(self) -> None:
        """Create a market with no producers or consumers."""
        self.num_producers = 0
        self.num_consumers = 0
        self.producers: deque[Producer] = deque()
        self.consumers: deque[Consumer] = deque()
        self.rng = np.random.default_rng()
        self.minimum_sales_price: float = NO_PRICE_LIMIT
        self.maximum_sales_price: float = NO_PRICE_LIMIT
        self.match_history = MatchHistory()

    def _draw_integer(self, low: float, high: float) -> Any:
        """Draw a random integer from the market's generator.

        The low and high limits are whole numbers that may be stored as
        floats (for example, 0.5 * 100 is 50.0), which numpy accepts but its
        type stubs do not.

        Args:
            low: The lowest value that can be drawn.
            high: The value above the highest that can be drawn (exclusive).
        """
        return self.rng.integers(low=low, high=high)  # type: ignore[call-overload]

    def add_consumers_from_list(self, consumer_list: Sequence[Mapping[str, Any]]) -> None:
        """Add consumers that were saved from a previous simulation.

        Args:
            consumer_list: A list of dicts, one per consumer, holding the
                values that the Consumer constructor takes ('id',
                'intervention_number', 'reservation_price', 'demand',
                'visibility_percent', 'searching', and 'visible_producers').
        """
        self.num_consumers += len(consumer_list)

        for new_consumer in consumer_list:
            self.consumers.append(
                Consumer(
                    new_consumer["id"],
                    new_consumer["intervention_number"],
                    new_consumer["reservation_price"],
                    new_consumer["demand"],
                    new_consumer["visibility_percent"],
                    new_consumer["searching"],
                    new_consumer["visible_producers"],
                )
            )

        self.update_consumer_order_numbers()

    def add_consumers(
        self,
        num_to_add: int,
        reservation_price_min: float,
        reservation_price_max: float,
        demand_min: int,
        demand_max: int,
        visibility_percent_min: float,
        visibility_percent_max: float,
        searching: str,
        intervention_number: int,
    ) -> None:
        """Add consumers with randomly drawn characteristics.

        Each consumer's reservation price, demand, and visibility percent
        are drawn at random from the ranges given, and the consumer can see
        a random sample of the producers that are already in the market.

        Args:
            num_to_add: The number of consumers to add.
            reservation_price_min: The lowest reservation price that can be
                drawn.
            reservation_price_max: The highest reservation price that can be
                drawn.
            demand_min: The lowest demand that can be drawn.
            demand_max: The highest demand that can be drawn.
            visibility_percent_min: The lowest visibility percent that can
                be drawn.
            visibility_percent_max: The highest visibility percent that can
                be drawn.
            searching: The search technique of the new consumers,
                "lowest_visible" or "loyalty_searching".
            intervention_number: The intervention in which the consumers
                are added.
        """
        # New consumer index
        new_consumer_index = self.num_consumers

        # Increment the total number of consumers in this market
        self.num_consumers += num_to_add

        # Create consumers and add them to the deque
        for _ in range(0, num_to_add):
            vis_percent = (
                self._draw_integer(
                    low=visibility_percent_min * VISIBILITY_SCALE,
                    high=(visibility_percent_max * VISIBILITY_SCALE + 1),
                )
                / VISIBILITY_SCALE
            )
            self.consumers.append(
                Consumer(
                    new_consumer_index,
                    intervention_number,
                    self._draw_integer(
                        low=reservation_price_min * PRICE_SCALE,
                        high=(reservation_price_max * PRICE_SCALE + 1),
                    )
                    / PRICE_SCALE,
                    self._draw_integer(low=demand_min, high=demand_max + 1),
                    vis_percent,
                    searching,
                    random.sample(
                        list(range(0, self.num_producers)), int(vis_percent * self.num_producers)
                    ),
                )
            )

            # Increment the new consumer index
            new_consumer_index += 1

        self.update_consumer_order_numbers()

    def update_consumer_order_numbers(self) -> None:
        """Set each consumer's order number.

        The consumers are sorted from highest to lowest reservation price,
        with ties keeping their previous order, and each consumer takes up
        as many positions in the order as it has units of demand.
        """
        consumer_id = []
        consumer_order_number = []
        consumer_reservation_price = []
        for consumer in self.consumers:
            consumer_id.append(consumer.id)
            consumer_order_number.append(consumer.order_number)
            consumer_reservation_price.append(consumer.reservation_price)

        new_rows = {
            "id": consumer_id,
            "order": consumer_order_number,
            "rp": consumer_reservation_price,
        }
        consumer_df = pd.DataFrame(new_rows)
        consumer_df.sort_values("order", inplace=True)
        consumer_df.sort_values("rp", ascending=False, inplace=True, kind="stable")

        current_index = 1
        for consumer_id in consumer_df["id"]:
            self.consumers[consumer_id].order_number = current_index
            current_index += self.consumers[consumer_id].total_demand

    def add_producers_from_list(
        self,
        producer_list: Sequence[Mapping[str, Any]],
        matches_list: Iterable[Mapping[str, Any]],
    ) -> None:
        """Add producers that were saved from a previous simulation.

        Args:
            producer_list: A list of dicts, one per producer, holding the
                values that the Producer constructor takes ('id',
                'intervention_number', 'marginal_cost', 'inventory',
                'visibility_percent', 'pricing', and 'visible_producers').
            matches_list: A list of the matches from the previous
                simulation's last round, used to restore each producer's
                previous price and sales ('seller', 'seller_previous_price',
                and 'seller_sold_previously').
        """
        self.num_producers += len(producer_list)

        for producer_data in producer_list:
            new_producer = Producer(
                producer_data["id"],
                producer_data["intervention_number"],
                producer_data["marginal_cost"],
                producer_data["inventory"],
                producer_data["visibility_percent"],
                producer_data["pricing"],
                producer_data["visible_producers"],
            )

            self.producers.append(new_producer)

        for new_match in matches_list:
            self.producers[new_match["seller"] - 1].previous_price = new_match[
                "seller_previous_price"
            ]
            self.producers[new_match["seller"] - 1].sold_previously = new_match[
                "seller_sold_previously"
            ]

        self.update_producer_order_numbers()

    def add_producers(
        self,
        num_to_add: int,
        marginal_cost_min: float,
        marginal_cost_max: float,
        inventory_min: int,
        inventory_max: int,
        visibility_percent_min: float,
        visibility_percent_max: float,
        pricing: str,
        intervention_number: int,
    ) -> None:
        """Add producers with randomly drawn characteristics.

        Each producer's marginal cost, inventory, and visibility percent are
        drawn at random from the ranges given. The new marginal costs are
        sorted, so the new producers are numbered from lowest cost to
        highest. The existing producers and consumers can also see a random
        sample of the new producers, and each new producer can see a random
        sample of all of the producers.

        Args:
            num_to_add: The number of producers to add.
            marginal_cost_min: The lowest marginal cost that can be drawn.
            marginal_cost_max: The highest marginal cost that can be drawn.
            inventory_min: The lowest inventory that can be drawn.
            inventory_max: The highest inventory that can be drawn.
            visibility_percent_min: The lowest visibility percent that can
                be drawn.
            visibility_percent_max: The highest visibility percent that can
                be drawn.
            pricing: The pricing strategy of the new producers.
            intervention_number: The intervention in which the producers
                are added.
        """
        # Update the visibility of the existing producers and consumers
        self.set_producer_visibility(self.num_producers, self.num_producers + num_to_add - 1)
        self.set_consumer_visibility(self.num_producers, self.num_producers + num_to_add - 1)

        # New producer index
        new_producer_index = self.num_producers

        # Increment the total number of producers in this market
        self.num_producers += num_to_add

        random_marginal_costs = []
        for _ in range(0, num_to_add):
            random_marginal_costs.append(
                self._draw_integer(
                    low=marginal_cost_min * PRICE_SCALE, high=(marginal_cost_max * PRICE_SCALE + 1)
                )
                / PRICE_SCALE
            )
        random_marginal_costs.sort()

        # Create the new producers and add them to the deque
        for current_producer in range(0, num_to_add):
            vis_percent = (
                self._draw_integer(
                    low=visibility_percent_min * VISIBILITY_SCALE,
                    high=(visibility_percent_max * VISIBILITY_SCALE + 1),
                )
                / VISIBILITY_SCALE
            )
            self.producers.append(
                Producer(
                    new_producer_index,
                    intervention_number,
                    random_marginal_costs[current_producer],
                    self._draw_integer(low=inventory_min, high=inventory_max + 1),
                    vis_percent,
                    pricing,
                    random.sample(
                        list(range(0, self.num_producers)), int(vis_percent * self.num_producers)
                    ),
                )
            )

            # Increment the new producer index
            new_producer_index += 1

        self.update_producer_order_numbers()

    def update_producer_order_numbers(self) -> None:
        """Set each producer's order number.

        The producers are sorted from lowest to highest marginal cost, with
        ties keeping their previous order, and each producer takes up as
        many positions in the order as it has units of inventory.
        """
        producer_id = []
        producer_order_number = []
        producer_marginal_cost = []
        for producer in self.producers:
            producer_id.append(producer.id)
            producer_order_number.append(producer.order_number)
            producer_marginal_cost.append(producer.marginal_cost)

        new_rows = {"id": producer_id, "order": producer_order_number, "mc": producer_marginal_cost}
        producer_df = pd.DataFrame(new_rows)
        producer_df.sort_values("order", inplace=True)
        producer_df.sort_values("mc", inplace=True, kind="stable")

        current_index = 1
        for producer_id in producer_df["id"]:
            self.producers[producer_id].order_number = current_index
            current_index += self.producers[producer_id].total_inventory

    def modify_consumers(
        self,
        filter_rp_min: float,
        filter_rp_max: float,
        filter_dem_min: float,
        filter_dem_max: float,
        filter_vis_min: float,
        filter_vis_max: float,
        modify_rp_min: float,
        modify_rp_max: float,
        modify_dem_min: int,
        modify_dem_max: int,
        modify_vis_min: float,
        modify_vis_max: float,
    ) -> None:
        """Give new random characteristics to some of the consumers.

        The consumers that fall within every one of the filter ranges are
        given new values, drawn at random from the modify ranges. A range
        with an unspecified limit (UNSPECIFIED) is skipped.

        Args:
            filter_rp_min: The lowest reservation price to modify.
            filter_rp_max: The highest reservation price to modify.
            filter_dem_min: The lowest demand to modify.
            filter_dem_max: The highest demand to modify.
            filter_vis_min: The lowest visibility percent to modify.
            filter_vis_max: The highest visibility percent to modify.
            modify_rp_min: The lowest new reservation price.
            modify_rp_max: The highest new reservation price.
            modify_dem_min: The lowest new demand.
            modify_dem_max: The highest new demand.
            modify_vis_min: The lowest new visibility percent. The
                consumers can then see a new random sample of the producers.
            modify_vis_max: The highest new visibility percent.
        """
        # Start with the entire list of consumers, then narrow it down to the
        # consumers that fall within each of the filter ranges
        consumer_nums = list(range(0, self.num_consumers))
        consumer_nums = self._filter_by_range(
            self.consumers, consumer_nums, "reservation_price", filter_rp_min, filter_rp_max
        )
        consumer_nums = self._filter_by_range(
            self.consumers, consumer_nums, "total_demand", filter_dem_min, filter_dem_max
        )
        consumer_nums = self._filter_by_range(
            self.consumers, consumer_nums, "visibility_percent", filter_vis_min, filter_vis_max
        )

        # Give the filtered consumers new random values in each of the
        # modify ranges (reservation prices have one decimal place)
        self._randomize_attribute(
            self.consumers,
            consumer_nums,
            "reservation_price",
            modify_rp_min,
            modify_rp_max,
            decimal_scale=PRICE_SCALE,
        )
        self._randomize_attribute(
            self.consumers, consumer_nums, "total_demand", modify_dem_min, modify_dem_max
        )
        self._randomize_visibility(self.consumers, consumer_nums, modify_vis_min, modify_vis_max)

        self.update_consumer_order_numbers()

    def modify_producers(
        self,
        filter_mc_min: float,
        filter_mc_max: float,
        filter_inv_min: float,
        filter_inv_max: float,
        filter_vis_min: float,
        filter_vis_max: float,
        modify_mc_min: float,
        modify_mc_max: float,
        modify_inv_min: int,
        modify_inv_max: int,
        modify_vis_min: float,
        modify_vis_max: float,
    ) -> None:
        """Give new random characteristics to some of the producers.

        The producers that fall within every one of the filter ranges are
        given new values, drawn at random from the modify ranges. A range
        with an unspecified limit (UNSPECIFIED) is skipped.

        Args:
            filter_mc_min: The lowest marginal cost to modify.
            filter_mc_max: The highest marginal cost to modify.
            filter_inv_min: The lowest inventory to modify.
            filter_inv_max: The highest inventory to modify.
            filter_vis_min: The lowest visibility percent to modify.
            filter_vis_max: The highest visibility percent to modify.
            modify_mc_min: The lowest new marginal cost.
            modify_mc_max: The highest new marginal cost.
            modify_inv_min: The lowest new inventory.
            modify_inv_max: The highest new inventory.
            modify_vis_min: The lowest new visibility percent. The
                producers can then see a new random sample of the producers.
            modify_vis_max: The highest new visibility percent.
        """
        # Start with the entire list of producers, then narrow it down to the
        # producers that fall within each of the filter ranges
        producer_nums = list(range(0, self.num_producers))
        producer_nums = self._filter_by_range(
            self.producers, producer_nums, "marginal_cost", filter_mc_min, filter_mc_max
        )
        producer_nums = self._filter_by_range(
            self.producers, producer_nums, "total_inventory", filter_inv_min, filter_inv_max
        )
        producer_nums = self._filter_by_range(
            self.producers, producer_nums, "visibility_percent", filter_vis_min, filter_vis_max
        )

        # Give the filtered producers new random values in each of the
        # modify ranges (marginal costs have one decimal place)
        self._randomize_attribute(
            self.producers,
            producer_nums,
            "marginal_cost",
            modify_mc_min,
            modify_mc_max,
            decimal_scale=PRICE_SCALE,
        )
        self._randomize_attribute(
            self.producers, producer_nums, "total_inventory", modify_inv_min, modify_inv_max
        )
        self._randomize_visibility(self.producers, producer_nums, modify_vis_min, modify_vis_max)

        self.update_producer_order_numbers()

    @staticmethod
    def _filter_by_range(
        entities: Sequence[Producer] | Sequence[Consumer],
        entity_nums: list[int],
        attribute: str,
        low: float,
        high: float,
    ) -> list[int]:
        """Return the numbers of the entities whose attribute is in a range.

        The range includes both limits. The filter is skipped, and every
        number is returned, if either limit is UNSPECIFIED.

        Args:
            entities: The producers or consumers, indexed by number.
            entity_nums: The numbers of the entities to filter.
            attribute: The name of the attribute to test.
            low: The lowest value to keep.
            high: The highest value to keep.
        """
        if low == UNSPECIFIED or high == UNSPECIFIED:
            return entity_nums
        return [
            entity_num
            for entity_num in entity_nums
            if low <= getattr(entities[entity_num], attribute) <= high
        ]

    def _randomize_attribute(
        self,
        entities: Sequence[Producer] | Sequence[Consumer],
        entity_nums: Iterable[int],
        attribute: str,
        low: float,
        high: float,
        decimal_scale: int = 1,
    ) -> None:
        """Give each listed entity a new random value for an attribute.

        The value is drawn from between low and high, inclusive. Nothing
        changes if either limit is UNSPECIFIED.

        Args:
            entities: The producers or consumers, indexed by number.
            entity_nums: The numbers of the entities to change.
            attribute: The name of the attribute to change.
            low: The lowest value that can be drawn.
            high: The highest value that can be drawn.
            decimal_scale: The values drawn are whole multiples of
                1 / decimal_scale. The default of 1 gives whole numbers,
                and PRICE_SCALE gives one decimal place.
        """
        if low == UNSPECIFIED or high == UNSPECIFIED:
            return
        for entity_num in entity_nums:
            new_value = self._draw_integer(low=low * decimal_scale, high=(high * decimal_scale + 1))
            if decimal_scale != 1:
                new_value = new_value / decimal_scale
            setattr(entities[entity_num], attribute, new_value)

    def _randomize_visibility(
        self,
        entities: Sequence[Producer] | Sequence[Consumer],
        entity_nums: Iterable[int],
        low: float,
        high: float,
    ) -> None:
        """Give each listed entity a new random visibility.

        Each entity gets a new visibility percent drawn from between low and
        high (with two decimal places), along with a new random sample of
        the producers, of the matching size, that it can see. Nothing
        changes if either limit is UNSPECIFIED.

        Args:
            entities: The producers or consumers, indexed by number.
            entity_nums: The numbers of the entities to change.
            low: The lowest visibility percent that can be drawn.
            high: The highest visibility percent that can be drawn.
        """
        if low == UNSPECIFIED or high == UNSPECIFIED:
            return
        for entity_num in entity_nums:
            new_vis_percent = (
                self._draw_integer(low=low * VISIBILITY_SCALE, high=(high * VISIBILITY_SCALE + 1))
                / VISIBILITY_SCALE
            )
            entities[entity_num].visibility_percent = new_vis_percent
            entities[entity_num].visible_producers = deque(
                random.sample(
                    list(range(0, self.num_producers)), int(new_vis_percent * self.num_producers)
                )
            )

    def reset_inventories(self) -> None:
        """Restore every producer's inventory to its total.

        A producer that is priced out by the maximum sales price has nothing
        to sell, so its inventory is set to zero and consumers do not see it
        as available.
        """
        for producer in self.producers:
            if producer.is_priced_out(self.maximum_sales_price):
                producer.current_inventory = 0
            else:
                producer.current_inventory = producer.total_inventory

    def reset_demands(self) -> None:
        """Restore every consumer's demand to its total."""
        for consumer in self.consumers:
            consumer.current_demand = consumer.total_demand

    def reset_sold_previously(self) -> None:
        """Reset every producer's sales and profit from the previous round."""
        for producer in self.producers:
            producer.sold_previously = 0
            producer.previous_profit = 0

    def set_consumer_visibility(self, lower_producer_num: int, upper_producer_num: int) -> None:
        """Let every consumer see some of a range of newly added producers.

        Each consumer sees a random sample of the producers in the range,
        with a size based on its visibility percent.

        Args:
            lower_producer_num: The number of the first producer in the
                range.
            upper_producer_num: The number of the last producer in the
                range.
        """
        for consumer in self.consumers:
            new_visibles = random.sample(
                list(range(lower_producer_num, upper_producer_num + 1)),
                int(consumer.visibility_percent * (upper_producer_num - lower_producer_num + 1)),
            )
            consumer.visible_producers.extend(new_visibles)

    def set_producer_visibility(self, lower_producer_num: int, upper_producer_num: int) -> None:
        """Let every producer see some of a range of newly added producers.

        Each producer sees a random sample of the producers in the range,
        with a size based on its visibility percent.

        Args:
            lower_producer_num: The number of the first producer in the
                range.
            upper_producer_num: The number of the last producer in the
                range.
        """
        for producer in self.producers:
            new_visibles = random.sample(
                list(range(lower_producer_num, upper_producer_num + 1)),
                int(producer.visibility_percent * (upper_producer_num - lower_producer_num + 1)),
            )
            producer.visible_producers.extend(new_visibles)

    def update_offer_prices(self, producer_list: Iterable[int], sim_round: int) -> None:
        """Recalculate the offer prices of some of the producers.

        Args:
            producer_list: The numbers of the producers to update.
            sim_round: The current simulation round.
        """
        for producer_num in producer_list:
            self.producers[producer_num].calculate_offer_price(
                self.producers,
                sim_round,
                self.match_history,
                self.minimum_sales_price,
                self.maximum_sales_price,
            )

    def update_bid_prices(self, consumer_list: Iterable[int]) -> None:
        """Recalculate the bid prices of some of the consumers.

        Args:
            consumer_list: The numbers of the consumers to update.
        """
        for consumer_num in consumer_list:
            self.consumers[consumer_num].calculate_bid_price(self.producers, self.match_history)

    def set_minimum_sales_price(self, sales_price: float) -> None:
        """Set the minimum sales price (a price floor) for the market.

        Args:
            sales_price: The lowest price at which a sale can take place,
                or NO_PRICE_LIMIT to remove the minimum.
        """
        self.minimum_sales_price = sales_price

    def set_maximum_sales_price(self, sales_price: float) -> None:
        """Set the maximum sales price (a price ceiling) for the market.

        Args:
            sales_price: The highest price at which a sale can take place,
                or NO_PRICE_LIMIT to remove the maximum.
        """
        self.maximum_sales_price = sales_price

    def demand_schedule(self) -> list[float]:
        """Return the reservation price of every unit that consumers want.

        The prices are sorted from highest to lowest, which is the demand
        "schedule".
        """
        prices: list[float] = []
        for consumer in self.consumers:
            prices.extend([consumer.reservation_price] * consumer.total_demand)
        return sorted(prices, reverse=True)

    def supply_schedule(self) -> list[float]:
        """Return the marginal cost of every unit that producers have.

        The costs are sorted from lowest to highest, which is the supply
        "schedule".
        """
        costs: list[float] = []
        for producer in self.producers:
            costs.extend([producer.marginal_cost] * producer.total_inventory)
        return sorted(costs)

    def find_intersection(self) -> list[float]:
        """Find the equilibrium given by traditional supply and demand analysis.

        Straight lines are fitted to the demand and supply schedules, and
        the equilibrium is found in two ways: where the two fitted lines
        cross (the "curve" equilibrium), and where the schedules themselves
        cross, unit by unit (the "points" equilibrium). With a single unit
        on each side there is no meaningful line to fit, so each line is
        treated as flat at its one price.

        If a minimum sales price is at or above the equilibrium price, the
        induced price is the minimum, and the induced quantity is the
        quantity demanded at that price. If a maximum sales price is below
        the equilibrium price, the induced price is the maximum, and the
        induced quantity is the quantity supplied at that price. Otherwise,
        both are NO_INDUCED_VALUE. They are also NO_INDUCED_VALUE if the
        curve equilibrium quantity is not above zero, since a limit on
        sales prices cannot change an equilibrium where nothing trades.

        Returns:
            A list of the values named in INTERSECTION_KEYS, in order: the
            slope and intercept of the demand line, the slope and intercept
            of the supply line, the curve equilibrium price and quantity,
            the points equilibrium price and quantity, and the induced
            price and quantity. Everything is zero if the market has
            nothing to buy or nothing to sell.
        """
        reservation_prices = self.demand_schedule()
        marginal_costs = self.supply_schedule()

        # Fit a straight line to each schedule
        demand_slope, demand_intercept = fit_line(reservation_prices)
        supply_slope, supply_intercept = fit_line(marginal_costs)

        curve_eq_price: float = 0
        curve_eq_quantity: float = 0
        points_eq_price: float = 0
        points_eq_quantity: float = 0
        curve_induced_price: float = NO_INDUCED_VALUE
        curve_induced_quantity: float = NO_INDUCED_VALUE

        # An equilibrium only exists if there is something to buy and
        # something to sell
        if reservation_prices and marginal_costs:
            # Where the schedules themselves cross, unit by unit
            points_eq_price, points_eq_quantity = points_equilibrium(
                reservation_prices, marginal_costs
            )

            if len(reservation_prices) == 1 and len(marginal_costs) == 1:
                # With a single unit on each side there is no meaningful
                # line to fit, so treat each curve as flat at its one
                # price; the unit trades if the seller's marginal cost is
                # below the buyer's reservation price
                demand_slope, demand_intercept = 0, reservation_prices[0]
                supply_slope, supply_intercept = 0, marginal_costs[0]
                curve_eq_price, curve_eq_quantity = points_eq_price, points_eq_quantity
            else:
                # Where the two fitted lines cross
                curve_eq_price, curve_eq_quantity = curve_equilibrium(
                    supply_slope, supply_intercept, demand_slope, demand_intercept
                )

            # A limit on sales prices can only change the equilibrium if
            # there is an equilibrium, that is, if some quantity trades
            if curve_eq_quantity > 0:
                # If a minimum sales price has been set and if that price is
                # greater than the equilibrium price, set the induced price
                # and determine the induced quantity (the quantity demanded)
                if (
                    self.minimum_sales_price != NO_PRICE_LIMIT
                    and self.minimum_sales_price >= curve_eq_price
                ):
                    curve_induced_price = self.minimum_sales_price
                    curve_induced_quantity = quantity_at_price(
                        demand_slope, demand_intercept, curve_induced_price, curve_eq_quantity, True
                    )
                # If a maximum sales price has been set and if that price is
                # less than the equilibrium price, set the induced price and
                # determine the induced quantity (the quantity supplied)
                elif (
                    self.maximum_sales_price != NO_PRICE_LIMIT
                    and self.maximum_sales_price < curve_eq_price
                ):
                    curve_induced_price = self.maximum_sales_price
                    curve_induced_quantity = quantity_at_price(
                        supply_slope,
                        supply_intercept,
                        curve_induced_price,
                        curve_eq_quantity,
                        False,
                    )

        return [
            demand_slope,
            demand_intercept,
            supply_slope,
            supply_intercept,
            curve_eq_price,
            curve_eq_quantity,
            points_eq_price,
            points_eq_quantity,
            curve_induced_price,
            curve_induced_quantity,
        ]

    def simulate_exchanges(
        self,
        num_rounds: int,
        beginning_round: int,
        intervention: int,
        matches: Sequence[Mapping[str, Any]],
    ) -> list[Any]:
        """Simulate rounds of exchanges between the producers and consumers.

        In each round, the producers and consumers are matched up and trade
        until no producer's offer price is at or below any consumer's bid
        price (see ``_run_round``).

        Args:
            num_rounds: The number of rounds to simulate.
            beginning_round: The round number of the first round, which is
                zero for the first simulation in a market, and which later
                simulations continue on from.
            intervention: The number of the intervention being simulated. A
                producer that is maximizing its profit starts over in every
                intervention after the first one (above zero).
            matches: A list of dicts of the matches from a previous
                simulation (in the form of the match results data frame),
                or an empty list. If matches are given, they are used for
                every round and no additional matches are made.

        Returns:
            A list of six values: the producer data frame and the consumer
            data frame (as of the beginning of the simulation); the match
            results data frame; the list of average exchange prices and the
            list of the number of matches, with one value of each per
            round; and a dict of the supply and demand intersection results
            (see ``find_intersection``). The column labels of the data
            frames use "seller" and "buyer" (for example, "seller" and
            "buyer_order_number") to mean a producer and a consumer,
            respectively.
        """
        # Calculate the intersection of supply and demand that would be
        # found in traditional equilibrium analysis
        intersection = self.find_intersection()

        # Initialize a list to hold the match results (one record per match)
        match_records: list[dict[str, Any]] = []

        if intervention > 0:
            for producer in self.producers:
                producer.reset_profit_observations()

        average_prices: list[float] = []
        total_matches: list[int] = []
        for sim_round in range(0, num_rounds):
            # Make all of the matches for this round
            confirmed_matches = self._run_round(matches, sim_round)

            # WRAP-UP AFTER THE CURRENT ROUND OF SIMULATION

            round_records, average_price = self._close_round(
                confirmed_matches, beginning_round + sim_round
            )
            match_records.extend(round_records)
            average_prices.append(average_price)
            total_matches.append(len(confirmed_matches))

        # WRAP-UP AFTER ALL ROUNDS OF SIMULATION

        # Create a data frame from the match records compiled above, and sort it
        match_results = pd.DataFrame(match_records, columns=MATCH_COLUMNS)
        match_results.sort_values(["round", "seller_order_number"], inplace=True)

        consumer_df = self._consumer_table(beginning_round)
        producer_df = self._producer_table(beginning_round)
        intersection_results = dict(zip(INTERSECTION_KEYS, intersection, strict=True))

        # Return the producer, consumer, and match data frames alongside the
        # lists of average prices and total matches (one value per round) and
        # the supply and demand intersection results
        return [
            producer_df,
            consumer_df,
            match_results,
            average_prices,
            total_matches,
            intersection_results,
        ]

    def _consumer_table(self, beginning_round: int) -> pd.DataFrame:
        """Return a data frame describing every consumer in the market.

        Args:
            beginning_round: The round number to record for the consumers.
        """
        columns = [
            "round",
            "id",
            "intervention_number",
            "buyer",
            "buyer_order_number",
            "reservation_price",
            "demand",
            "visibility_percent",
            "searching",
            "visible_producers",
        ]
        rows = [
            {
                "round": beginning_round,
                "id": consumer.id,
                "intervention_number": consumer.intervention_number,
                "buyer": buyer_number,
                "buyer_order_number": consumer.order_number,
                "reservation_price": consumer.reservation_price,
                "demand": consumer.total_demand,
                "visibility_percent": consumer.visibility_percent,
                "searching": consumer.searching,
                "visible_producers": list(consumer.visible_producers),
            }
            for buyer_number, consumer in enumerate(self.consumers, start=1)
        ]
        return pd.DataFrame(rows, columns=columns)

    def _producer_table(self, beginning_round: int) -> pd.DataFrame:
        """Return a data frame describing every producer in the market.

        Args:
            beginning_round: The round number to record for the producers.
        """
        columns = [
            "round",
            "id",
            "intervention_number",
            "seller",
            "seller_order_number",
            "marginal_cost",
            "inventory",
            "visibility_percent",
            "pricing",
            "visible_producers",
        ]
        rows = [
            {
                "round": beginning_round,
                "id": producer.id,
                "intervention_number": producer.intervention_number,
                "seller": seller_number,
                "seller_order_number": producer.order_number,
                "marginal_cost": producer.marginal_cost,
                "inventory": producer.total_inventory,
                "visibility_percent": producer.visibility_percent,
                "pricing": producer.pricing,
                "visible_producers": list(producer.visible_producers),
            }
            for seller_number, producer in enumerate(self.producers, start=1)
        ]
        return pd.DataFrame(rows, columns=columns)

    def _close_round(
        self, confirmed_matches: Sequence[ProducerConsumerMatch], round_number: int
    ) -> tuple[list[dict[str, Any]], float]:
        """Wrap up a round of simulation.

        The producers' sales counts, profits, and profit observations are
        updated.

        Args:
            confirmed_matches: The matches that were made in the round.
            round_number: The number of the round.

        Returns:
            A list with one record (a dict with the keys in MATCH_COLUMNS)
            per confirmed match, and the average exchange price (zero if
            there were no matches).
        """
        self.reset_sold_previously()
        records: list[dict[str, Any]] = []
        total: float = 0
        for confirmed_match in confirmed_matches:
            producer = confirmed_match.producer
            consumer = confirmed_match.consumer
            producer.sold_previously += 1
            records.append(
                {
                    "round": round_number,
                    "seller": confirmed_match.producer_num + 1,
                    "seller_order_number": producer.order_number,
                    "marginal_cost": producer.marginal_cost,
                    "match_number": confirmed_match.producer_match_num,
                    "seller_previous_price": producer.previous_price,
                    "seller_sold_previously": producer.sold_previously,
                    "buyer": confirmed_match.consumer_num + 1,
                    "buyer_order_number": consumer.order_number,
                    "reservation_price": consumer.reservation_price,
                    "buyer_match_number": confirmed_match.consumer_match_num,
                    "price": confirmed_match.exchange_price,
                }
            )
            total += confirmed_match.exchange_price

        # Update profit for all producers that had one or more
        # matches; this relies on the count in sold_previously,
        # which is updated in the for loop above
        for confirmed_match in confirmed_matches:
            producer = confirmed_match.producer
            producer.previous_profit = (
                producer.previous_price - producer.marginal_cost
            ) * producer.sold_previously

        # Add a profit observation for all producers regardless
        # of whether they made any matches or not
        for producer in self.producers:
            producer.profit_observations.add_profit_observation(
                producer.offer_price, producer.previous_profit
            )

        # If there was at least one match, calculate the
        # average exchange price in the market
        if len(confirmed_matches) > 0:
            average_price: float = round(total / len(confirmed_matches), AVERAGE_PRICE_DECIMALS)
        else:
            average_price = 0
        return records, average_price

    def _run_round(
        self, matches: Sequence[Mapping[str, Any]], sim_round: int
    ) -> deque[ProducerConsumerMatch]:
        """Simulate a single round of exchanges.

        Producers and consumers are matched up repeatedly, in the two phases
        described in ``_match_loyal_consumers`` and ``_match_randomly``,
        until no producer's offer price is at or below any consumer's bid
        price.

        Args:
            matches: A list of dicts of matches from a previous
                simulation, or an empty list. If matches are given, they are
                used for the round and no additional matches are made.
            sim_round: The current simulation round.

        Returns:
            A deque of the confirmed matches.
        """
        # Reset the lists of the unmatched producers and consumers
        unmatched_producers = deque(
            random.sample(list(range(0, self.num_producers)), self.num_producers)
        )
        unmatched_consumers = deque(
            random.sample(list(range(0, self.num_consumers)), self.num_consumers)
        )

        # Reset producers' inventories to their totals
        self.reset_inventories()

        # Keep producers that are priced out by a maximum sales price
        # from being matched (the random sample above is drawn first so
        # that markets without a maximum price draw the same sequence)
        unmatched_producers = deque(
            producer_num
            for producer_num in unmatched_producers
            if not self.producers[producer_num].is_priced_out(self.maximum_sales_price)
        )

        # Reset consumers' demands to their totals
        self.reset_demands()

        # Initialize a deque to hold confirmed matches
        confirmed_matches: deque[ProducerConsumerMatch] = deque()

        # If existing matches were passed in to this simulate_exchanges function
        # call, use those matches for every round
        if len(matches) > 0:
            # Set the unmatched deque objects to be empty so that the
            # algorithm does not attempt to make any additional matches
            unmatched_producers = deque()
            unmatched_consumers = deque()
            confirmed_matches.extend(self._replay_matches(matches))

        # Attempt to continue making matches until all offer prices
        # are greater than all bid prices (see below)
        while True:
            # Initialize empty lists to hold the offer prices and
            # bid prices that are compared to decide whether the
            # market has cleared
            offer_prices: list[float] = []
            bid_prices: list[float] = []

            # Update the offer prices for the producers who have not yet
            # matched at all (a producer that has matched for part, but
            # not all, of its inventory is considered to have matched
            # for the purposes of this offer price update)
            prods_with_none = list(range(0, self.num_producers))
            for confirmed_match in confirmed_matches:
                try:
                    prods_with_none.remove(confirmed_match.producer_num)
                except ValueError:
                    pass
            self.update_offer_prices(prods_with_none, sim_round)

            # Update the bid prices for all consumers, including those
            # that have confirmed matches with one or more producers
            cons_with_none = list(range(0, self.num_consumers))
            self.update_bid_prices(cons_with_none)

            # Phase 1: consumers with a match history try to match directly
            # with their preferred producers
            unmatched_producers, unmatched_consumers = self._match_loyal_consumers(
                unmatched_producers,
                unmatched_consumers,
                confirmed_matches,
                offer_prices,
                bid_prices,
            )

            # Phase 2: everyone else is paired up at random, tentatively
            tentative_matches = self._match_randomly(
                unmatched_producers, unmatched_consumers, offer_prices, bid_prices
            )

            # If no producer's offer price is at or below any consumer's
            # bid price, no further exchanges are possible, so this round
            # of matching is finished
            if not self._trades_still_possible(offer_prices, bid_prices):
                break

            self._confirm_tentative_matches(
                tentative_matches, confirmed_matches, unmatched_producers, unmatched_consumers
            )

            random.shuffle(unmatched_producers)
            random.shuffle(unmatched_consumers)

        return confirmed_matches

    def _replay_matches(self, matches: Iterable[Mapping[str, Any]]) -> list[ProducerConsumerMatch]:
        """Recreate matches that were made in an earlier simulation.

        Args:
            matches: A list of dicts of the matches, in the form of the
                match results data frame.

        Returns:
            A list of the recreated ProducerConsumerMatch objects.
        """
        replayed_matches: list[ProducerConsumerMatch] = []
        for match in matches:
            # Extract the producer and consumer numbers
            producer_num = match["seller"] - 1
            consumer_num = match["buyer"] - 1

            # Create a new ProducerConsumerMatch object
            new_match = ProducerConsumerMatch(
                self.producers[producer_num],
                producer_num,
                self.consumers[consumer_num],
                consumer_num,
            )

            # Set the exchange price value and the match numbers
            new_match.exchange_price = match["price"]
            new_match.producer_match_num = match["match_number"]
            new_match.consumer_match_num = match["buyer_match_number"]

            replayed_matches.append(new_match)
        return replayed_matches

    def _confirm_match(self, match: ProducerConsumerMatch) -> None:
        """Update the producer and consumer in a confirmed match.

        The producer's inventory and the consumer's demand are reduced by
        one unit, the match numbers are set, and the match is recorded in
        the match history.

        Args:
            match: The ProducerConsumerMatch that has been confirmed.
        """
        # Update producer information
        match.producer.current_inventory -= 1
        match.producer.previous_price = match.producer.offer_price
        match.producer_match_num = match.producer.total_inventory - match.producer.current_inventory

        # Update consumer information
        match.consumer.current_demand -= 1
        match.consumer_match_num = match.consumer.total_demand - match.consumer.current_demand

        # Record this producer-consumer pair in the match history
        self.match_history.record_match(match.producer_num, match.consumer_num)

    def _match_loyal_consumers(
        self,
        unmatched_producers: deque[int],
        unmatched_consumers: deque[int],
        confirmed_matches: deque[ProducerConsumerMatch],
        offer_prices: list[float],
        bid_prices: list[float],
    ) -> tuple[deque[int], deque[int]]:
        """Make the matches in Phase 1 of matching, the loyal matching.

        Consumers with match history try to confirm a match directly with
        their preferred available producer before random matching begins.
        The order in which consumers get to attempt this is randomized each
        time so that the same consumers do not always win priority.

        The confirmed matches are added to ``confirmed_matches``, and the
        prices of these matches are added to ``offer_prices`` and
        ``bid_prices`` (both modified in place).

        Args:
            unmatched_producers: A deque of the numbers of the producers
                that can still be matched.
            unmatched_consumers: A deque of the numbers of the consumers
                that can still be matched.
            confirmed_matches: A deque of the matches confirmed so far.
            offer_prices: A list of the offer prices to be compared with
                the bid prices to decide whether trades are still possible.
            bid_prices: A list of the bid prices to be compared with the
                offer prices.

        Returns:
            New deques of the producers and consumers that are still
            unmatched.
        """
        # Fast-lookup set of currently available producer indices
        unmatched_producers_set = set(unmatched_producers)

        # Identify consumers who have at least one match-history entry in their
        # preference list, then shuffle them for random priority ordering
        consumers_with_history = [
            c
            for c in unmatched_consumers
            if any(
                self.match_history.get_match_count(p, self.consumers[c].id) > 0
                for p in self.consumers[c].loyal_preference_order
            )
        ]
        random.shuffle(consumers_with_history)
        phase1_confirmed_consumers: set[int] = set()

        for consumer_num in consumers_with_history:
            consumer = self.consumers[consumer_num]

            # If this consumer does not use loyalty as its search
            # technique, skip to the next consumer
            if consumer.searching != "loyalty_searching":
                continue

            for preferred_prod_num in consumer.loyal_preference_order:
                if preferred_prod_num not in unmatched_producers_set:
                    continue
                producer = self.producers[preferred_prod_num]
                threshold = self.match_history.get_threshold(preferred_prod_num, consumer.id)
                if (
                    producer.offer_price <= consumer.cheapest_visible_price * (1 + threshold)
                    and producer.offer_price <= consumer.reservation_price
                ):
                    # Directly confirm this loyal match — no tentative step
                    # needed
                    loyal_match = ProducerConsumerMatch(
                        producer, preferred_prod_num, consumer, consumer_num
                    )
                    loyal_match.exchange_price = producer.offer_price
                    self._confirm_match(loyal_match)
                    confirmed_matches.append(loyal_match)

                    # Update availability — remove producer then re-add if
                    # inventory remains
                    unmatched_producers_set.remove(preferred_prod_num)
                    if producer.current_inventory > 0:
                        unmatched_producers_set.add(preferred_prod_num)

                    phase1_confirmed_consumers.add(consumer_num)

                    # Track prices for the market-clearing check; use
                    # offer_price as the effective bid price since the
                    # consumer agreed to it
                    offer_prices.append(producer.offer_price)
                    bid_prices.append(producer.offer_price)

                    break  # this consumer is done for Phase 1

        # Rebuild the producer deque from what remains after Phase 1 (shuffled)
        unmatched_producers = deque(
            random.sample(list(unmatched_producers_set), len(unmatched_producers_set))
        )

        # Rebuild the consumer deque: those not confirmed in Phase 1, plus any
        # Phase 1 consumers who still have remaining demand after their match
        phase1_with_remaining_demand = [
            c for c in phase1_confirmed_consumers if self.consumers[c].current_demand > 0
        ]
        remaining_consumers = list(
            [c for c in unmatched_consumers if c not in phase1_confirmed_consumers]
            + phase1_with_remaining_demand
        )
        random.shuffle(remaining_consumers)
        return unmatched_producers, deque(remaining_consumers)

    def _match_randomly(
        self,
        unmatched_producers: deque[int],
        unmatched_consumers: deque[int],
        offer_prices: list[float],
        bid_prices: list[float],
    ) -> deque[ProducerConsumerMatch]:
        """Make the tentative matches in Phase 2 of matching.

        Tentative matches are formed for all of the remaining consumers by
        taking producers and consumers off the front of the deques (which
        are modified in place). The offer and bid prices of the tentative
        matches, and of any producers or consumers left over, are added to
        ``offer_prices`` and ``bid_prices`` (also modified in place).

        Args:
            unmatched_producers: A deque of the numbers of the producers
                that can still be matched.
            unmatched_consumers: A deque of the numbers of the consumers
                that can still be matched.
            offer_prices: A list of the offer prices to be compared with
                the bid prices to decide whether trades are still possible.
            bid_prices: A list of the bid prices to be compared with the
                offer prices.

        Returns:
            A deque of the tentative matches.
        """
        # Initialize a deque to hold tentative matches between
        # consumers and producers
        tentative_matches: deque[ProducerConsumerMatch] = deque()

        while len(unmatched_consumers) > 0:
            # If there are no more producers, iterate through the remainder of
            # the unmatched consumers and add their bid prices to the list;
            # break out of this loop of tentative matching
            if len(unmatched_producers) == 0:
                for unmatched_consumer in unmatched_consumers:
                    bid_prices.append(self.consumers[unmatched_consumer].bid_price)
                break

            # Otherwise, find the next consumer and the next producer to match
            consumer_to_match = unmatched_consumers.popleft()
            producer_to_match = unmatched_producers.popleft()

            # Create a tentative match using this consumer and producer
            tentative_match = ProducerConsumerMatch(
                self.producers[producer_to_match],
                producer_to_match,
                self.consumers[consumer_to_match],
                consumer_to_match,
            )

            # Add this tentative match to the deque
            tentative_matches.append(tentative_match)

            # Calculate the exchange price of this match, which is based
            # on the bid price of the consumer and the offer price of the
            # producer; if the bid price is not at least as large as the
            # offer price, the exchange price will be zero
            [_, offer_price, bid_price] = tentative_match.calculate_exchange_price(
                self.match_history
            )

            # Add the bid price and the offer price to their respective lists
            bid_prices.append(bid_price)
            offer_prices.append(offer_price)

        # After all consumers have been tentatively matched to producers, if
        # there are still unmatched producers, iterate through the remainder of
        # these producers and add their offer prices to the list
        for unmatched_producer in unmatched_producers:
            offer_prices.append(self.producers[unmatched_producer].offer_price)

        return tentative_matches

    @staticmethod
    def _trades_still_possible(offer_prices: Sequence[float], bid_prices: Sequence[float]) -> bool:
        """Return True if any offer price is at or below any bid price.

        Args:
            offer_prices: A list of the offer prices.
            bid_prices: A list of the bid prices.
        """
        return (
            len(offer_prices) > 0 and len(bid_prices) > 0 and min(offer_prices) <= max(bid_prices)
        )

    def _confirm_tentative_matches(
        self,
        tentative_matches: Iterable[ProducerConsumerMatch],
        confirmed_matches: deque[ProducerConsumerMatch],
        unmatched_producers: deque[int],
        unmatched_consumers: deque[int],
    ) -> None:
        """Confirm the tentative matches that can become exchanges.

        A tentative match is confirmed if the consumer will pay the
        producer's offer price. Each producer and consumer that still has
        inventory or demand left, including those whose tentative match
        failed, is returned to the unmatched deques (modified in place).

        Args:
            tentative_matches: A deque of the tentative matches.
            confirmed_matches: A deque of the matches confirmed so far,
                which the newly confirmed matches are added to.
            unmatched_producers: A deque of the numbers of the producers
                that can still be matched.
            unmatched_consumers: A deque of the numbers of the consumers
                that can still be matched.
        """
        for tentative_match in tentative_matches:
            # If the bid price is at least as high as the offer price, the
            # exchange price will be nonzero
            if tentative_match.exchange_price > 0:
                confirmed_matches.append(tentative_match)
                self._confirm_match(tentative_match)

                # Make the producer and the consumer available for
                # further matching if they have inventory or demand left
                if tentative_match.producer.current_inventory > 0:
                    unmatched_producers.append(tentative_match.producer_num)
                if tentative_match.consumer.current_demand > 0:
                    unmatched_consumers.append(tentative_match.consumer_num)
            else:
                unmatched_producers.append(tentative_match.producer_num)
                unmatched_consumers.append(tentative_match.consumer_num)
