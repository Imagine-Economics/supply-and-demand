# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Producers (sellers) in the supply-and-demand market simulation."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from .profit_observations import ProfitObservations

if TYPE_CHECKING:
    from .match_history import MatchHistory

# The value that stands for "no limit" when the market has no minimum or
# maximum sales price
NO_PRICE_LIMIT = -1

# Parameters of the pricing strategies. They are collected here so that the
# behavior of the model can be adjusted in one place. Shares and percentage
# changes are written as fractions: for example, 0.1 means 10 percent.

# "highest_visible": the share of the way from the previous price to the
# highest visible price that the producer moves its offer price each time
HIGHEST_VISIBLE_ADJUSTMENT = 0.1

# "maximize_profit": the granularity of the prices tested while scanning
SCANNING_INCREMENT = 0.5

# "maximize_profit": the number of additional rounds that a price is tested
# while scanning, after the first round at that price, before moving up
SCAN_REPEATS_PER_PRICE = 2

# "maximize_profit": the number of additional rounds a price is tested after
# the producer earns no profit at it, before scanning gives way to refining
ZERO_PROFIT_REPEATS = 2

# "maximize_profit": while refining, the adjustment around the best price is
# multiplied by this factor each time the producer returns to testing above
# the best price, and refining is finished when the adjustment would be
# smaller than the minimum
REFINING_SHRINK_FACTOR = 0.5
REFINING_MIN_ADJUSTMENT = 0.25

# "maximize_profit": the range of prices covered by the profit observations,
# and the number of price bins within it (397 bins from 1 to 100 makes each
# bin 0.25 wide)
PROFIT_OBSERVATION_MIN_PRICE = 1
PROFIT_OBSERVATION_MAX_PRICE = 100
PROFIT_OBSERVATION_BINS = 397

# "always_increase": the percentage by which the offer price rises after the
# producer sells all of its inventory, and falls after it sells only some
ALWAYS_INCREASE_RAISE = 0.03
ALWAYS_INCREASE_LOWER = 0.03

# "always_increase": the share of the way toward the marginal cost that the
# offer price moves after the producer sells no units
ALWAYS_INCREASE_NO_SALES_ADJUSTMENT = 0.1

# "loyalty_pricing": the producer lowers its price if the units it sold last
# round are fewer than this share of its number of loyal consumers, and
# raises its price if they are at least as many as its loyal consumers;
# between the two, it holds its price
LOYALTY_DEFECTION_SHARE = 0.5

# "loyalty_pricing": the percentages by which the offer price falls and rises
LOYALTY_LOWER = 0.05
LOYALTY_RAISE = 0.05

# The number of decimal places that offer prices are rounded to when a
# strategy moves them part of the way toward another price
OFFER_PRICE_DECIMALS = 4


class Producer:
    """A seller in the market.

    Each producer has ``total_inventory`` units to sell per round and will
    not sell any of them for less than its ``marginal_cost``. Before each
    attempt at matching, the producer sets an offer price using its pricing
    strategy (see ``calculate_offer_price``).

    Attributes:
        id: The producer's unique ID number, which is also its position in
            the market's list of producers.
        intervention_number: The intervention in which the producer was added
            to the market.
        order_number: The cardinal order of the producer's first unit when
            all of the units in the market are sorted from lowest to highest
            marginal cost (set by the market, not by the producer). Each
            producer takes up as many positions as it has units of inventory.
        marginal_cost: The cost of producing each unit, and the lowest price
            at which the producer will sell.
        total_inventory: The number of units the producer can sell per round.
        current_inventory: The number of units the producer still has to
            sell in the current round. It is decremented as units are sold
            during the matching process in market.py.
        visibility_percent: The fraction of producers whose prices this
            producer can see when setting its own offer price.
        pricing: The pricing strategy, which determines how the producer
            updates its offer price: "highest_visible", "maximize_profit",
            "always_increase", or "loyalty_pricing".
        visible_producers: The numbers of the producers (their positions in
            the market's list of producers) whose prices this producer can
            see.
        profit_observations: The average profit earned at each of the offer
            prices the producer has tried (used by "maximize_profit").
        profit_approach: The stage of the "maximize_profit" strategy:
            "scanning", "refining", or "stable".
        profit_approach_value: The value used by the current stage of
            "maximize_profit". While scanning, it is the price being tested;
            while refining, it is the size of the adjustment (up or down)
            being tested around the best price.
        last_sim_round_update: The last simulation round in which
            "maximize_profit" updated the offer price. Offer prices are
            recalculated several times within a round, but this strategy
            should only move once per round.
        num_tries: The number of rounds spent at the price currently being
            tested while scanning.
        profit_hit_zero: The number of rounds without profit while scanning.
        offer_price: The price at which the producer is currently offering
            its units. It starts at the marginal cost, which is the lowest
            price the producer will accept.
        previous_profit: The profit earned in the previous round (-1 before
            the first round).
        previous_price: The price at which the producer last sold, which is
            the starting point for the next offer price. It starts at the
            marginal cost, and the "highest_visible" strategy also lowers it
            right away when the producer cuts its price.
        sold_previously: The number of units sold in the previous round.
    """

    def __init__(
        self,
        producer_id: int,
        intervention_number: int,
        marginal_cost: float,
        inventory: int,
        visibility_percent: float,
        pricing: str,
        visible_producers: Iterable[int],
    ) -> None:
        """Create a producer.

        Args:
            producer_id: The producer's unique ID number.
            intervention_number: The intervention in which the producer is
                added to the market.
            marginal_cost: The cost of producing each unit.
            inventory: The number of units the producer can sell per round.
            visibility_percent: The fraction of producers whose prices this
                producer can see.
            pricing: The pricing strategy: "highest_visible",
                "maximize_profit", "always_increase", or "loyalty_pricing".
            visible_producers: The numbers of the producers whose prices this
                producer can see.
        """
        self.id = producer_id
        self.intervention_number = intervention_number
        self.order_number = -1
        self.marginal_cost = marginal_cost
        self.total_inventory = inventory
        self.current_inventory = inventory
        self.visibility_percent = visibility_percent
        self.pricing = pricing
        self.visible_producers = deque(visible_producers)

        # State used by the "maximize_profit" strategy (see
        # calculate_offer_price)
        self.profit_observations = ProfitObservations(
            PROFIT_OBSERVATION_MIN_PRICE,
            PROFIT_OBSERVATION_MAX_PRICE,
            PROFIT_OBSERVATION_BINS,
            marginal_cost,
        )
        self.profit_approach = "scanning"
        self.profit_approach_value: float = -1
        self.last_sim_round_update = -1
        self.num_tries = 0
        self.profit_hit_zero = 0

        # State from the previous round, used by all of the strategies
        self.offer_price: float = self.marginal_cost
        self.previous_profit: float = -1
        self.previous_price: float = self.marginal_cost
        self.sold_previously = 0

    def is_priced_out(self, maximum_sales_price: float = NO_PRICE_LIMIT) -> bool:
        """Return True if the maximum sales price prices this producer out.

        A producer whose marginal cost is above the market's maximum sales
        price cannot sell without taking a loss at the legal price, so it
        stays out of the market while the ceiling is in effect.

        Args:
            maximum_sales_price: The market's maximum sales price, or
                NO_PRICE_LIMIT if the market has no ceiling.
        """
        return maximum_sales_price != NO_PRICE_LIMIT and self.marginal_cost > maximum_sales_price

    def reset_profit_observations(self) -> None:
        """Forget what the "maximize_profit" strategy has learned.

        The strategy starts scanning again from the producer's marginal
        cost. The market does this when a simulation begins as part of an
        intervention after the first one (an intervention number above 0).
        """
        self.profit_observations = ProfitObservations(
            PROFIT_OBSERVATION_MIN_PRICE,
            PROFIT_OBSERVATION_MAX_PRICE,
            PROFIT_OBSERVATION_BINS,
            self.marginal_cost,
        )
        self.profit_approach = "scanning"
        self.profit_approach_value = -1
        self.last_sim_round_update = -1
        self.num_tries = 0
        self.profit_hit_zero = 0

    def calculate_offer_price(
        self,
        producers: Sequence[Producer],
        sim_round: int,
        match_history: MatchHistory,
        minimum_sales_price: float = NO_PRICE_LIMIT,
        maximum_sales_price: float = NO_PRICE_LIMIT,
    ) -> float:
        """Update and return the producer's offer price.

        The new price comes from the producer's pricing strategy (the
        parameters of each strategy are defined at the top of this file):

        - "highest_visible": move part of the way toward the highest price
          at which a visible producer recently sold.
        - "maximize_profit": test a range of prices, then home in on the one
          that earned the most profit.
        - "always_increase": raise the price after selling out, lower it
          after a partial sale, and move toward marginal cost after no sales.
        - "loyalty_pricing": raise or lower the price depending on whether
          the producer is keeping its loyal customers.

        Whatever the strategy chose, the price is then kept at or above the
        marginal cost, at or above the market's minimum sales price, and at
        or below the market's maximum sales price. The market owns the
        minimum and maximum sales prices and passes them in here.

        Args:
            producers: The market's producers, indexed by producer number.
            sim_round: The current simulation round.
            match_history: The market's MatchHistory (used by loyalty
                pricing).
            minimum_sales_price: The market's minimum sales price, or
                NO_PRICE_LIMIT if the market has none.
            maximum_sales_price: The market's maximum sales price, or
                NO_PRICE_LIMIT if the market has none.

        Returns:
            The producer's new offer price.
        """
        if self.pricing == "highest_visible":
            # Initialize the tentative highest price that is visible to this
            # producer to be its own marginal cost; doing this ensures that
            # its offer price will be at least as high as its marginal cost
            highest_price = max(self.previous_price, self.marginal_cost)

            # Loop through the other producers that are visible to self; if
            # one of these other producers previously sold for more than the
            # tentative highest price seen by self, update the tentative
            # highest price to be this previously sold price
            for producer_index in self.visible_producers:
                if (
                    producers[producer_index].previous_price > highest_price
                    and producers[producer_index].sold_previously > 0
                ):
                    highest_price = producers[producer_index].previous_price

            # Set the current offer price to be part of the way (see
            # HIGHEST_VISIBLE_ADJUSTMENT) from the previously offered price to
            # the highest competitor price that this producer can see
            self.offer_price = round(
                self.previous_price
                + (highest_price - self.previous_price) * HIGHEST_VISIBLE_ADJUSTMENT,
                OFFER_PRICE_DECIMALS,
            )

            # If this producer (1) did not sell in the previous round and
            # (2) is about to offer a price that is the same as the price
            # offered in the last round, instead set the "highest price" that
            # the producer can see to its own marginal cost and move the
            # current offer price part of the way in that direction; this
            # addresses a situation where a producer may be near the margin
            # and is not currently selling but could be
            if self.sold_previously == 0 and self.offer_price == self.previous_price:
                highest_price = self.marginal_cost
                self.offer_price = round(
                    self.previous_price
                    + (highest_price - self.previous_price) * HIGHEST_VISIBLE_ADJUSTMENT,
                    OFFER_PRICE_DECIMALS,
                )

            # If the producer is reducing its offer price compared to what it
            # previously offered, immediately update previous_price
            if highest_price - self.previous_price < 0:
                self.previous_price = self.offer_price

        elif self.pricing == "maximize_profit":
            # The producer searches for the price that earns the most profit
            # in three stages, moving on when it has learned enough in the
            # current one:
            #   1. Scanning: starting at the marginal cost, test one price
            #      after another, moving up by SCANNING_INCREMENT, until the
            #      producer stops making a profit
            #   2. Refining: test prices slightly above and below the best
            #      price found while scanning, using smaller and smaller
            #      adjustments
            #   3. Stable: keep offering the best price found

            # Only update the offer price at most once per simulation
            # round, even if the calculate_offer_price method is called more
            # than once within a round
            if sim_round > self.last_sim_round_update and self.profit_approach == "scanning":
                # Record that the offer price was updated
                # in the current simulation round
                self.last_sim_round_update = sim_round

                # In the first round of scanning, start with the marginal cost
                if self.profit_approach_value == -1:
                    self.profit_approach_value = self.marginal_cost
                    self.offer_price = self.profit_approach_value

                elif self.profit_approach_value != -1:
                    # If the producer made a profit at the last price it
                    # tried (or has not yet moved off its marginal cost),
                    # test the current price for SCAN_REPEATS_PER_PRICE more
                    # rounds and then move up by SCANNING_INCREMENT
                    if self.previous_profit != 0 or self.previous_price == self.marginal_cost:
                        if self.num_tries < SCAN_REPEATS_PER_PRICE:
                            self.num_tries = self.num_tries + 1
                            self.offer_price = self.profit_approach_value
                        elif self.num_tries == SCAN_REPEATS_PER_PRICE:
                            self.num_tries = 0
                            self.profit_approach_value = (
                                self.profit_approach_value + SCANNING_INCREMENT
                            )
                            self.offer_price = self.profit_approach_value

                    # If the producer made no profit at a price above its
                    # marginal cost, the price may be too high; keep testing
                    # the price for ZERO_PROFIT_REPEATS more rounds, and if
                    # the producer continues not to make any profit, stop
                    # scanning and start refining using SCANNING_INCREMENT
                    # as the first adjustment
                    elif self.previous_profit == 0 and self.previous_price != self.marginal_cost:
                        if self.profit_hit_zero < ZERO_PROFIT_REPEATS:
                            self.offer_price = self.profit_approach_value
                            self.profit_hit_zero = self.profit_hit_zero + 1
                        elif self.profit_hit_zero == ZERO_PROFIT_REPEATS:
                            self.profit_approach = "refining"
                            self.profit_approach_value = SCANNING_INCREMENT

            if sim_round > self.last_sim_round_update and self.profit_approach == "refining":
                # Record that the offer price was updated
                # in the current simulation round
                self.last_sim_round_update = sim_round

                # Find the price that has earned the most profit so far
                base_price = self.profit_observations.return_best_price()

                # Alternate between testing a price above the best price and a
                # price below it; each time the producer gets back to testing
                # above the best price, the adjustment shrinks (see
                # REFINING_SHRINK_FACTOR)
                if self.profit_approach_value > 0:
                    self.offer_price = base_price + self.profit_approach_value
                    self.profit_approach_value = -self.profit_approach_value

                elif self.profit_approach_value < 0:
                    self.offer_price = base_price + self.profit_approach_value

                    # Keep refining until the adjustment gets smaller than
                    # REFINING_MIN_ADJUSTMENT
                    if abs(self.profit_approach_value) >= REFINING_MIN_ADJUSTMENT:
                        self.profit_approach_value = (
                            -REFINING_SHRINK_FACTOR * self.profit_approach_value
                        )

                    # Otherwise, refining is finished
                    else:
                        self.profit_approach = "stable"
                        self.profit_approach_value = 0

            if sim_round > self.last_sim_round_update and self.profit_approach == "stable":
                # Record that the offer price was updated
                # in the current simulation round
                self.last_sim_round_update = sim_round

                # Set the offer price to be the best
                # price found
                self.offer_price = self.profit_observations.return_best_price()

        elif self.pricing == "always_increase":
            # If this producer previously sold its entire inventory, increase
            # the offer price by ALWAYS_INCREASE_RAISE
            if self.sold_previously == self.total_inventory:
                self.offer_price = self.previous_price * (1 + ALWAYS_INCREASE_RAISE)

            # If this producer previously sold some, but not all, of its
            # inventory, decrease the offer price by ALWAYS_INCREASE_LOWER
            elif self.sold_previously > 0 and self.sold_previously < self.total_inventory:
                self.offer_price = self.previous_price * (1 - ALWAYS_INCREASE_LOWER)

            # If this producer previously did not sell any units, move the
            # offer price part of the way in the direction of the marginal
            # cost (see ALWAYS_INCREASE_NO_SALES_ADJUSTMENT)
            elif self.sold_previously == 0:
                self.offer_price = round(
                    self.previous_price
                    + (self.marginal_cost - self.previous_price)
                    * ALWAYS_INCREASE_NO_SALES_ADJUSTMENT,
                    OFFER_PRICE_DECIMALS,
                )

        elif self.pricing == "loyalty_pricing":
            # Compare the number of distinct loyal consumers (those who have
            # ever matched with this producer) to actual sales last round.
            # If loyal customers are defecting, lower price; if holding or
            # growing the loyal base, raise price slightly
            loyal_count = min(match_history.producer_loyal_count(self.id), self.total_inventory)
            if loyal_count == 0:
                # No history yet — offer the marginal cost to seed prices
                self.offer_price = self.marginal_cost
            elif self.sold_previously < loyal_count * LOYALTY_DEFECTION_SHARE:
                # Losing a large share of the loyal base — lower the price
                self.offer_price = self.previous_price * (1 - LOYALTY_LOWER)
            elif self.sold_previously >= loyal_count:
                # Holding or exceeding the loyal base — raise the price
                self.offer_price = self.previous_price * (1 + LOYALTY_RAISE)
            # else: retaining a moderate share of the loyal base — hold price

        # If the new offer price is lower than the producer's marginal cost,
        # set the offer price to be the marginal cost
        if self.offer_price < self.marginal_cost:
            self.offer_price = self.marginal_cost

        # If a minimum sales price has been established for the market, and if
        # the new offer price is below this threshold, set the offer price
        # equal to this threshold
        if minimum_sales_price != NO_PRICE_LIMIT:
            if self.offer_price < minimum_sales_price:
                self.offer_price = minimum_sales_price

        # If a maximum sales price has been established for the market, and if
        # the new offer price is above this threshold, set the offer price
        # equal to this threshold; a producer whose marginal cost is above
        # the maximum sales price keeps an offer price of at least its
        # marginal cost (it is kept out of the market elsewhere; see
        # is_priced_out)
        if maximum_sales_price != NO_PRICE_LIMIT:
            if self.offer_price > maximum_sales_price:
                self.offer_price = max(maximum_sales_price, self.marginal_cost)

        return self.offer_price
