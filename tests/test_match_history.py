# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

import random

import supply_and_demand as sd


def test_unknown_pair_has_no_history():
    history = sd.MatchHistory()
    assert history.get_match_count(0, 0) == 0
    assert history.get_threshold(0, 0) == 0.0


def test_first_match_records_count_and_a_threshold():
    history = sd.MatchHistory()
    history.record_match(2, 5)
    assert history.get_match_count(2, 5) == 1
    # The loyalty threshold is a random 10%-50% premium.
    assert 0.10 <= history.get_threshold(2, 5) <= 0.50


def test_repeat_matches_increment_count_but_keep_the_threshold():
    history = sd.MatchHistory()
    history.record_match(2, 5)
    threshold = history.get_threshold(2, 5)
    history.record_match(2, 5)
    history.record_match(2, 5)
    assert history.get_match_count(2, 5) == 3
    assert history.get_threshold(2, 5) == threshold


def test_pairs_are_tracked_independently():
    history = sd.MatchHistory()
    history.record_match(1, 1)
    history.record_match(1, 2)
    history.record_match(1, 2)
    assert history.get_match_count(1, 1) == 1
    assert history.get_match_count(1, 2) == 2
    # (producer, consumer) is not symmetric
    assert history.get_match_count(2, 1) == 0


def test_threshold_is_reproducible_with_a_seeded_generator():
    random.seed(7)
    first = sd.MatchHistory()
    first.record_match(0, 0)
    random.seed(7)
    second = sd.MatchHistory()
    second.record_match(0, 0)
    assert first.get_threshold(0, 0) == second.get_threshold(0, 0)


def test_reset_clears_everything():
    history = sd.MatchHistory()
    history.record_match(1, 1)
    history.reset()
    assert history.get_match_count(1, 1) == 0
    assert history.get_threshold(1, 1) == 0.0
    assert history.producer_loyal_count(1) == 0


def test_consumer_preferences_sort_by_match_count_descending():
    history = sd.MatchHistory()
    for _ in range(3):
        history.record_match(7, 0)
    history.record_match(4, 0)
    for _ in range(2):
        history.record_match(9, 0)
    assert history.consumer_preferences(0, [4, 7, 9]) == [7, 9, 4]


def test_consumer_preferences_keep_given_order_for_ties():
    history = sd.MatchHistory()
    assert history.consumer_preferences(0, [3, 1, 2]) == [3, 1, 2]


def test_consumer_preferences_only_use_that_consumers_history():
    history = sd.MatchHistory()
    history.record_match(5, 1)
    history.record_match(5, 1)
    history.record_match(6, 0)
    assert history.consumer_preferences(0, [5, 6]) == [6, 5]


def test_consumer_preferences_only_return_the_visible_producers():
    history = sd.MatchHistory()
    history.record_match(8, 0)
    assert history.consumer_preferences(0, [1, 2]) == [1, 2]


def test_producer_loyal_count_counts_distinct_consumers():
    history = sd.MatchHistory()
    history.record_match(3, 0)
    history.record_match(3, 0)
    history.record_match(3, 1)
    history.record_match(4, 0)
    assert history.producer_loyal_count(3) == 2
    assert history.producer_loyal_count(4) == 1
    assert history.producer_loyal_count(99) == 0
