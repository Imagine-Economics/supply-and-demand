# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Tests for the small helpers that Market.simulate_exchanges is built from."""

import pytest

import supply_and_demand as sd


class TestTradesStillPossible:
    @pytest.mark.parametrize(
        "offers,bids,expected",
        [
            ([10], [10], True),  # equal prices can trade
            ([10, 30], [5, 12], True),  # one offer is at or below one bid
            ([20, 30], [5, 12], False),  # every offer is above every bid
            ([], [5, 12], False),  # nothing is for sale
            ([10], [], False),  # nobody wants to buy
            ([], [], False),
        ],
    )
    def test_any_offer_at_or_below_any_bid(self, offers, bids, expected):
        assert sd.Market._trades_still_possible(offers, bids) is expected
