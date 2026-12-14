# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""The history of matches between producers and consumers."""

import random
from collections.abc import Iterable

# The range from which each producer-consumer pair's loyalty threshold is
# drawn at random when the pair first matches. The threshold is the premium,
# as a fraction of the cheapest price the consumer can see, that the consumer
# will pay to keep buying from this producer (0.1 means 10 percent).
LOYALTY_THRESHOLD_MIN = 0.10
LOYALTY_THRESHOLD_MAX = 0.50


class MatchHistory:
    """The number of matches between each producer-consumer pair.

    The history also holds a loyalty threshold for each pair that has matched,
    which a consumer using the "loyalty_searching" technique uses to decide
    whether to keep buying from a producer that is not the cheapest.
    Producers and consumers are identified by their numbers, which are their
    positions in the market's lists.
    """

    def __init__(self) -> None:
        """Create a history with no matches."""
        # key: (producer_num, consumer_num)
        # value: {"count": int, "threshold": float}
        self._data: dict[tuple[int, int], dict[str, float]] = {}

    def reset(self) -> None:
        """Forget all of the matches that have been recorded."""
        self._data = {}

    def record_match(self, producer_num: int, consumer_num: int) -> None:
        """Record one more match between a producer and a consumer.

        The first time a pair matches, the pair's loyalty threshold is drawn
        at random from the range set by ``LOYALTY_THRESHOLD_MIN`` and
        ``LOYALTY_THRESHOLD_MAX``.

        Args:
            producer_num: The number of the producer in the match.
            consumer_num: The number of the consumer in the match.
        """
        key = (producer_num, consumer_num)
        if key not in self._data:
            self._data[key] = {
                "count": 0,
                "threshold": random.uniform(LOYALTY_THRESHOLD_MIN, LOYALTY_THRESHOLD_MAX),
            }
        self._data[key]["count"] += 1

    def get_match_count(self, producer_num: int, consumer_num: int) -> int:
        """Return the number of matches between a producer and a consumer."""
        return int(self._data.get((producer_num, consumer_num), {}).get("count", 0))

    def get_threshold(self, producer_num: int, consumer_num: int) -> float:
        """Return the loyalty threshold for a producer and a consumer.

        The threshold is the fraction above the cheapest visible price that
        the consumer will pay this producer. It is 0.0 for a pair that has
        never matched.
        """
        return self._data.get((producer_num, consumer_num), {}).get("threshold", 0.0)

    def consumer_preferences(
        self, consumer_num: int, visible_producer_nums: Iterable[int]
    ) -> list[int]:
        """Return producer numbers, most matches with this consumer first.

        Args:
            consumer_num: The number of the consumer.
            visible_producer_nums: The numbers of the producers to sort.
        """
        return sorted(
            visible_producer_nums,
            key=lambda p: self.get_match_count(p, consumer_num),
            reverse=True,
        )

    def producer_loyal_count(self, producer_num: int) -> int:
        """Return how many distinct consumers have matched a producer."""
        return sum(1 for k in self._data if k[0] == producer_num)
