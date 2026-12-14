# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

from helpers import seed_everything

import supply_and_demand as sd


def make_producer(producer_id, offer_price, marginal_cost=1, inventory=1):
    producer = sd.Producer(producer_id, 0, marginal_cost, inventory, 1.0, "fixed", [])
    producer.offer_price = offer_price
    return producer


def make_consumer(
    consumer_id=0, reservation_price=20, visible=(0, 1, 2), searching="lowest_visible"
):
    return sd.Consumer(consumer_id, 0, reservation_price, 1, 1.0, searching, list(visible))


class TestBidPrice:
    def test_bid_is_the_cheapest_affordable_visible_offer(self):
        producers = [make_producer(0, 12), make_producer(1, 9), make_producer(2, 15)]
        consumer = make_consumer(reservation_price=20)
        assert consumer.calculate_bid_price(producers, sd.MatchHistory()) == 9
        assert consumer.bid_price == 9
        assert consumer.cheapest_visible_price == 9

    def test_offers_above_the_reservation_price_are_ignored(self):
        producers = [make_producer(0, 25), make_producer(1, 14), make_producer(2, 30)]
        consumer = make_consumer(reservation_price=20)
        assert consumer.calculate_bid_price(producers, sd.MatchHistory()) == 14

    def test_offer_equal_to_the_reservation_price_is_affordable(self):
        producers = [make_producer(0, 20)]
        consumer = make_consumer(reservation_price=20, visible=[0])
        assert consumer.calculate_bid_price(producers, sd.MatchHistory()) == 20
        assert consumer.loyal_preference_order == [0]

    def test_sold_out_producers_are_ignored(self):
        producers = [make_producer(0, 5), make_producer(1, 11)]
        producers[0].current_inventory = 0
        consumer = make_consumer(reservation_price=20, visible=[0, 1])
        assert consumer.calculate_bid_price(producers, sd.MatchHistory()) == 11

    def test_only_visible_producers_are_considered(self):
        producers = [make_producer(0, 5), make_producer(1, 11)]
        consumer = make_consumer(reservation_price=20, visible=[1])
        assert consumer.calculate_bid_price(producers, sd.MatchHistory()) == 11

    def test_with_nothing_affordable_the_bid_is_the_reservation_price(self):
        producers = [make_producer(0, 30)]
        consumer = make_consumer(reservation_price=20, visible=[0])
        assert consumer.calculate_bid_price(producers, sd.MatchHistory()) == 20
        assert consumer.cheapest_visible_price == 20
        assert consumer.loyal_preference_order == []

    def test_preference_order_follows_match_history(self):
        producers = [make_producer(0, 10), make_producer(1, 11), make_producer(2, 12)]
        history = sd.MatchHistory()
        history.record_match(2, 0)
        history.record_match(2, 0)
        history.record_match(1, 0)
        consumer = make_consumer(consumer_id=0, reservation_price=20)
        consumer.calculate_bid_price(producers, history)
        assert consumer.loyal_preference_order == [2, 1, 0]


class TestExchangePrice:
    def setup_method(self):
        seed_everything(0)

    def match(self, producer, consumer, producer_num=0, consumer_num=0):
        return sd.ProducerConsumerMatch(producer, producer_num, consumer, consumer_num)

    def test_exchange_happens_at_the_offer_price_when_bid_covers_it(self):
        producer = make_producer(0, 12)
        consumer = make_consumer(reservation_price=20, visible=[0])
        history = sd.MatchHistory()
        consumer.calculate_bid_price([producer], history)
        match = self.match(producer, consumer)
        assert match.calculate_exchange_price(history) == [12, 12, 12]
        assert match.exchange_price == 12

    def test_no_exchange_when_the_bid_is_below_the_offer(self):
        producer = make_producer(0, 12)
        consumer = make_consumer(reservation_price=20, visible=[0])
        consumer.bid_price = 10
        match = self.match(producer, consumer)
        assert match.calculate_exchange_price(sd.MatchHistory()) == [0, 12, 10]
        assert match.exchange_price == 0

    def test_exchange_when_bid_exactly_equals_the_offer(self):
        producer = make_producer(0, 12)
        consumer = make_consumer(reservation_price=20, visible=[0])
        consumer.bid_price = 12
        match = self.match(producer, consumer)
        match.calculate_exchange_price(sd.MatchHistory())
        assert match.exchange_price == 12

    def loyal_setup(self, threshold, offer, cheapest=10, searching="loyalty_searching"):
        history = sd.MatchHistory()
        history.record_match(0, 0)
        history._data[(0, 0)]["threshold"] = threshold
        producer = make_producer(0, offer)
        consumer = make_consumer(reservation_price=20, visible=[0], searching=searching)
        consumer.cheapest_visible_price = cheapest
        consumer.bid_price = cheapest
        return producer, consumer, history

    def test_loyal_pair_accepts_a_premium_within_the_threshold(self):
        # cheapest alternative 10, threshold 25% -> will pay up to 12.5
        producer, consumer, history = self.loyal_setup(0.25, offer=12)
        match = self.match(producer, consumer)
        assert match.calculate_exchange_price(history) == [12, 12, 12]
        assert match.exchange_price == 12

    def test_loyal_pair_rejects_a_premium_beyond_the_threshold(self):
        producer, consumer, history = self.loyal_setup(0.25, offer=13)
        match = self.match(producer, consumer)
        assert match.calculate_exchange_price(history) == [0, 13, 10]
        assert match.exchange_price == 0

    def test_loyal_premium_never_exceeds_the_reservation_price(self):
        history = sd.MatchHistory()
        history.record_match(0, 0)
        history._data[(0, 0)]["threshold"] = 0.5
        producer = make_producer(0, 16)
        consumer = make_consumer(reservation_price=15, visible=[0], searching="loyalty_searching")
        consumer.cheapest_visible_price = 12
        consumer.bid_price = 12
        match = self.match(producer, consumer)
        match.calculate_exchange_price(history)
        assert match.exchange_price == 0

    def test_history_is_ignored_for_consumers_who_do_not_search_by_loyalty(self):
        producer, consumer, history = self.loyal_setup(0.25, offer=12, searching="lowest_visible")
        match = self.match(producer, consumer)
        # bid (10) is below the offer (12) and loyalty does not apply
        assert match.calculate_exchange_price(history) == [0, 12, 10]
