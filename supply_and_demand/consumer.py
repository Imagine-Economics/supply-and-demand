# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Consumers (buyers) in the supply-and-demand market simulation."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .match_history import MatchHistory
    from .producer import Producer


class Consumer:
    """A buyer in the market.

    Each consumer wants to buy up to ``total_demand`` units and will not pay
    more than its ``reservation_price`` for any of them. Before each attempt
    at matching, the consumer looks at the offer prices of the producers it
    can see and bids the lowest one that it can afford (see
    ``calculate_bid_price``).

    Attributes:
        id: The consumer's unique ID number, which is also its position in
            the market's list of consumers.
        intervention_number: The intervention in which the consumer was added
            to the market.
        order_number: The consumer's cardinal order when all of the market's
            consumers are sorted from highest to lowest reservation price
            (set by the market, not by the consumer).
        reservation_price: The highest price the consumer will pay per unit.
        total_demand: The number of units the consumer wants to buy per round.
        current_demand: The number of units the consumer still wants to buy
            in the current round. It is decremented as demand is fulfilled
            during the matching process in market.py.
        visibility_percent: The fraction of producers the consumer can see
            when searching for the lowest market price.
        searching: The consumer's search technique. "lowest_visible" means
            that the consumer looks for the lowest offer price that it can
            see; "loyalty_searching" means that the consumer also tries to
            buy from producers it has bought from before (see the Phase 1
            matching process in market.py).
        visible_producers: The numbers of the producers (their positions in
            the market's list of producers) whose offer prices the consumer
            can see.
        bid_price: The price the consumer is currently willing to pay,
            recalculated by ``calculate_bid_price``.
        cheapest_visible_price: The lowest affordable offer price the
            consumer can see this round. The loyalty exchange check uses it
            to decide whether each producer's price is acceptable.
        loyal_preference_order: The producers the consumer can currently
            afford, ordered from most to fewest previous matches. It is
            calculated by ``calculate_bid_price`` for use in the Phase 1
            matching process.
    """

    def __init__(
        self,
        consumer_id: int,
        intervention_number: int,
        reservation_price: float,
        demand: int,
        visibility_percent: float,
        searching: str,
        visible_producers: Iterable[int],
    ) -> None:
        """Create a consumer.

        Args:
            consumer_id: The consumer's unique ID number.
            intervention_number: The intervention in which the consumer is
                added to the market.
            reservation_price: The highest price the consumer will pay per
                unit.
            demand: The number of units the consumer wants to buy per round.
            visibility_percent: The fraction of producers the consumer can
                see.
            searching: The search technique, which is either "lowest_visible"
                or "loyalty_searching".
            visible_producers: The numbers of the producers the consumer can
                see.
        """
        self.id = consumer_id
        self.intervention_number = intervention_number
        self.order_number = -1
        self.reservation_price = reservation_price
        self.total_demand = demand
        self.current_demand = demand
        self.visibility_percent = visibility_percent
        self.searching = searching
        self.visible_producers = deque(visible_producers)

        # Before the first bid, the consumer is willing to pay up to its
        # reservation price, but has not yet seen any offers
        self.bid_price: float = 0
        self.cheapest_visible_price = self.reservation_price
        self.loyal_preference_order: list[int] = []

    def calculate_bid_price(
        self, producers: Sequence[Producer], match_history: MatchHistory
    ) -> float:
        """Update and return the consumer's bid price.

        The bid price is the lowest offer price among the visible producers
        that have (1) inventory left and (2) an offer price at or below the
        consumer's reservation price. If there is no such producer, the bid
        price is the reservation price itself. This method also updates
        ``cheapest_visible_price`` and ``loyal_preference_order``.

        Args:
            producers: The market's producers, indexed by producer number.
            match_history: The market's MatchHistory, used to rank the
                affordable producers by how often the consumer has matched
                with each.

        Returns:
            The consumer's new bid price.
        """
        # Collect visible producers that have inventory and an affordable price
        affordable = [
            i
            for i in self.visible_producers
            if producers[i].current_inventory > 0
            and producers[i].offer_price <= self.reservation_price
        ]

        # If no visible producer is both available and affordable, fall back
        # to the reservation price and clear the loyalty information
        if not affordable:
            self.bid_price = self.reservation_price
            self.cheapest_visible_price = self.reservation_price
            self.loyal_preference_order = []
            return self.bid_price

        cheapest_price = min(producers[i].offer_price for i in affordable)

        # bid_price is always the cheapest visible price; loyalty is expressed
        # through Phase 1 matching and the exchange check, not by inflating
        # the bid price
        self.bid_price = cheapest_price
        self.cheapest_visible_price = cheapest_price

        # Pre-sort affordable producers by match count for use in Phase 1
        # matching
        self.loyal_preference_order = match_history.consumer_preferences(self.id, affordable)

        return self.bid_price
