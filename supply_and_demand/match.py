# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""A match between one producer and one consumer."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .consumer import Consumer
    from .match_history import MatchHistory
    from .producer import Producer


class ProducerConsumerMatch:
    """A match between a producer and a consumer.

    A match is first made tentatively. It becomes an exchange if the
    consumer is willing to pay the producer's offer price (see
    ``calculate_exchange_price``).

    Attributes:
        producer: The Producer object in the match.
        producer_num: The producer's number, which is the index of the
            producer in the market's "producers" deque.
        producer_match_num: Which match this is for the producer: 1 for the
            producer's first match, 2 for its second, and so on, until the
            producer makes no more matches or runs out of inventory. It is
            0 until the match is confirmed.
        consumer: The Consumer object in the match.
        consumer_num: The consumer's number, which is the index of the
            consumer in the market's "consumers" deque.
        consumer_match_num: Which match this is for the consumer: 1 for the
            consumer's first match, 2 for its second, and so on, until the
            consumer makes no more matches or runs out of demand. It is
            0 until the match is confirmed.
        exchange_price: The price at which the exchange takes place. It is
            zero until ``calculate_exchange_price`` finds that the consumer
            will pay the producer's offer price, and stays zero otherwise.
    """

    def __init__(
        self, producer: Producer, producer_num: int, consumer: Consumer, consumer_num: int
    ) -> None:
        """Create a match with no exchange price.

        Args:
            producer: The Producer object in the match.
            producer_num: The producer's number.
            consumer: The Consumer object in the match.
            consumer_num: The consumer's number.
        """
        self.producer = producer
        self.producer_num = producer_num
        self.producer_match_num = 0
        self.consumer = consumer
        self.consumer_num = consumer_num
        self.consumer_match_num = 0
        self.exchange_price: float = 0

    def calculate_exchange_price(self, match_history: MatchHistory) -> list[float]:
        """Set the exchange price, and return it with the offer and bid prices.

        The exchange price is the producer's offer price if the consumer
        will pay it, and zero otherwise. A consumer using the
        "loyalty_searching" technique that has matched with this producer
        before will pay up to its loyalty threshold above the cheapest price
        it can see, as long as that is within its reservation price. Any
        other consumer will pay the offer price only if its bid price is at
        least as large.

        Args:
            match_history: The market's MatchHistory.

        Returns:
            A list of the exchange price, the offer price, and the bid price.
            For a loyal match, the offer price is returned as the bid price
            so that the market's clearing check registers the pair as
            matched.
        """
        # Retrieve the producer's offer price
        offer_price = self.producer.offer_price

        # If this producer-consumer pair has a match history, use the
        # loyalty-aware check: the consumer will pay up to their threshold
        # above the cheapest price they could see this round
        match_count = match_history.get_match_count(self.producer_num, self.consumer_num)
        if self.consumer.searching == "loyalty_searching" and match_count > 0:
            threshold = match_history.get_threshold(self.producer_num, self.consumer_num)
            if (
                offer_price <= (self.consumer.cheapest_visible_price * (1 + threshold))
                and offer_price <= self.consumer.reservation_price
            ):
                self.exchange_price = offer_price
                # Return offer_price as the effective bid price so the
                # market-clearing check correctly registers this as a matched
                # pair (offer == bid)
                return [self.exchange_price, offer_price, offer_price]
            else:
                self.exchange_price = 0
                return [0, offer_price, self.consumer.bid_price]

        # For pairs with no match history, use the standard bid-price check
        bid_price = self.consumer.bid_price

        # If the bid price is at least as large as the offer price,
        # set the exchange price to be the offer price
        if bid_price >= offer_price:
            self.exchange_price = offer_price

        # Otherwise, set the exchange price to zero, which indicates
        # that this producer and this consumer will not make an exchange
        else:
            self.exchange_price = 0

        # Return the exchange price, the offer price, and the bid price
        return [self.exchange_price, offer_price, bid_price]
