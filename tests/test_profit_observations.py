# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

import supply_and_demand as sd


def make(marginal_cost=10):
    # The same configuration Producer uses: 397 bins covering 1 to 100,
    # so the bin centers are 1.00, 1.25, 1.50, ..., 100.00.
    return sd.ProfitObservations(1, 100, 397, marginal_cost)


def bin_for(observations, center):
    return next(b for b in observations.observation_list if b["price_center"] == center)


class TestConstruction:
    def test_bin_count_and_span(self):
        obs = make()
        centers = [b["price_center"] for b in obs.observation_list]
        assert len(centers) == 397
        assert centers[0] == 1.0
        assert centers[-1] == 100.0

    def test_bins_are_a_quarter_dollar_apart(self):
        centers = [b["price_center"] for b in make().observation_list]
        gaps = {round(b - a, 2) for a, b in zip(centers, centers[1:], strict=False)}
        assert gaps == {0.25}

    def test_bins_start_empty(self):
        for b in make().observation_list:
            assert b["num_obs"] == 0
            assert b["profit_total"] == 0
            assert b["current_average"] == 0

    def test_bin_ranges_are_contiguous(self):
        bins = make().observation_list
        for lower, upper in zip(bins, bins[1:], strict=False):
            assert lower["price_range_max"] == upper["price_range_min"]


class TestAddObservation:
    def test_observation_lands_in_the_bin_containing_the_price(self):
        obs = make()
        obs.add_profit_observation(5.0, 7.0)
        b = bin_for(obs, 5.0)
        assert b["num_obs"] == 1
        assert b["profit_total"] == 7.0
        assert b["current_average"] == 7.0

    def test_price_between_centers_goes_to_the_nearer_bin(self):
        obs = make()
        obs.add_profit_observation(5.1, 3.0)
        assert bin_for(obs, 5.0)["num_obs"] == 1
        assert bin_for(obs, 5.25)["num_obs"] == 0

    def test_only_one_bin_changes(self):
        obs = make()
        obs.add_profit_observation(20.0, 4.0)
        assert sum(b["num_obs"] for b in obs.observation_list) == 1

    def test_average_is_total_over_count(self):
        obs = make()
        obs.add_profit_observation(5.0, 2.0)
        obs.add_profit_observation(5.0, 4.0)
        obs.add_profit_observation(5.0, 9.0)
        b = bin_for(obs, 5.0)
        assert b["num_obs"] == 3
        assert b["profit_total"] == 15.0
        assert b["current_average"] == 5.0

    def test_zero_profit_observations_still_count(self):
        obs = make()
        obs.add_profit_observation(5.0, 6.0)
        obs.add_profit_observation(5.0, 0.0)
        assert bin_for(obs, 5.0)["current_average"] == 3.0

    def test_price_outside_the_range_is_ignored(self):
        # Documents current behavior: prices above the top bin (about 100.12)
        # or below the bottom bin (about 0.88) are silently dropped.
        obs = make()
        obs.add_profit_observation(150.0, 5.0)
        obs.add_profit_observation(0.5, 5.0)
        assert sum(b["num_obs"] for b in obs.observation_list) == 0


class TestReturnBestPrice:
    def test_returns_marginal_cost_when_nothing_has_been_observed(self):
        assert make(marginal_cost=10).return_best_price() == 10

    def test_returns_marginal_cost_when_all_profits_are_zero(self):
        obs = make(marginal_cost=10)
        obs.add_profit_observation(15.0, 0.0)
        assert obs.return_best_price() == 10

    def test_returns_center_of_the_most_profitable_bin(self):
        obs = make(marginal_cost=10)
        obs.add_profit_observation(12.0, 3.0)
        obs.add_profit_observation(18.0, 8.0)
        obs.add_profit_observation(25.0, 5.0)
        assert obs.return_best_price() == 18.0

    def test_uses_average_profit_not_total_profit(self):
        obs = make(marginal_cost=10)
        # Bin at 12 has the larger total but the smaller average.
        for _ in range(4):
            obs.add_profit_observation(12.0, 3.0)
        obs.add_profit_observation(20.0, 5.0)
        assert obs.return_best_price() == 20.0

    def test_never_returns_less_than_marginal_cost(self):
        obs = make(marginal_cost=30)
        obs.add_profit_observation(12.0, 9.0)
        assert obs.return_best_price() == 30

    def test_ties_go_to_the_lower_price(self):
        obs = make(marginal_cost=10)
        obs.add_profit_observation(14.0, 5.0)
        obs.add_profit_observation(22.0, 5.0)
        assert obs.return_best_price() == 14.0
