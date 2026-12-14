# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Records of the profit that a producer earns at each price it tries."""

import numpy as np

# The number of decimal places that the edges of the price bins, the profit
# totals, and the average profits are rounded to
BIN_EDGE_DECIMALS = 2
PROFIT_TOTAL_DECIMALS = 2
AVERAGE_PROFIT_DECIMALS = 6


class ProfitObservations:
    """The average profit that a producer has earned at each offer price.

    The range of possible offer prices is divided into equal-sized bins,
    centered on evenly spaced prices. Each time the producer observes the
    profit it earned at an offer price, the observation is added to the bin
    that contains that price, and the bin's average profit is updated.

    Attributes:
        observation_list: A list of dicts, one per price bin, in order from
            lowest to highest price. Each dict has the keys 'price_center',
            'price_range_min' (inclusive), 'price_range_max' (exclusive),
            'num_obs' (the number of observations), 'profit_total' (the sum
            of the observed profits), and 'current_average' (the average
            observed profit, or 0 if there are no observations).
        marginal_cost: The producer's marginal cost, which is the lowest
            price that ``return_best_price`` will return.
    """

    def __init__(
        self, minimum_price: float, maximum_price: float, num_obs: int, marginal_cost: float
    ) -> None:
        """Create the price bins, with no observations in any of them.

        Args:
            minimum_price: The center of the lowest price bin.
            maximum_price: The center of the highest price bin.
            num_obs: The number of price bins, which must be at least 2.
            marginal_cost: The producer's marginal cost.
        """
        # Create an empty list to hold the observation dicts
        observation_list: list[dict[str, float]] = []

        # This is half the size of each observation bin,
        # with this amount being added to, and subtracted
        # from, each center to make the full range
        half_range = (maximum_price - minimum_price) / (num_obs - 1) / 2

        # Loop through the center points of each of the bins,
        # adding a new object to the list for each
        for obs_center in list(np.linspace(minimum_price, maximum_price, num_obs)):
            # Create a new object that represents this
            # observation bin
            new_object = {
                "price_center": round(float(obs_center), BIN_EDGE_DECIMALS),
                "price_range_min": round(float(obs_center - half_range), BIN_EDGE_DECIMALS),
                "price_range_max": round(float(obs_center + half_range), BIN_EDGE_DECIMALS),
                "num_obs": 0,
                "profit_total": 0,
                "current_average": 0,
            }

            # Add the object to the list
            observation_list.append(new_object)

        self.observation_list = observation_list
        self.marginal_cost = marginal_cost

    def add_profit_observation(self, price: float, profit: float) -> None:
        """Add an observed profit to the bin that contains the given price.

        A price that falls outside every bin is ignored.

        Args:
            price: The offer price at which the profit was earned.
            profit: The profit that the producer earned.
        """
        # Loop through the observation bins
        for price_bucket in self.observation_list:
            # If the given price falls within the price range
            # covered by this bin, place the observed offer
            # price and resulting profit into this bin
            if price >= price_bucket["price_range_min"] and price < price_bucket["price_range_max"]:
                # Increase the number of observations for this bin
                price_bucket["num_obs"] = price_bucket["num_obs"] + 1

                # Add in the given profit
                price_bucket["profit_total"] = round(
                    float(price_bucket["profit_total"] + profit), PROFIT_TOTAL_DECIMALS
                )

                # Recalculate the average profit for this bin
                price_bucket["current_average"] = round(
                    price_bucket["profit_total"] / price_bucket["num_obs"], AVERAGE_PROFIT_DECIMALS
                )
                return

    def return_best_price(self) -> float:
        """Return the offer price with the highest recorded average profit.

        If several bins tie for the highest average profit, the lowest price
        wins. The price returned is never lower than the producer's marginal
        cost.

        Returns:
            The center of the bin with the highest average profit, or the
            producer's marginal cost if that bin's price is lower.
        """
        # Initialize variables to track the highest
        # profit and the associated best price
        tentative_best_price: float = -1
        tentative_best_profit: float = -1

        # Loop through the observation bins
        for price_bucket in self.observation_list:
            # If the average profit in this observation bin is
            # greater than the highest profit found so far,
            # record the price and profit from this bin
            if price_bucket["current_average"] > tentative_best_profit:
                tentative_best_price = price_bucket["price_center"]
                tentative_best_profit = price_bucket["current_average"]

        # If, after looping through all observation bins, the
        # best price is lower than the producer's marginal
        # cost, return the marginal cost as the best price;
        # this can occur if the profit associated with all
        # bins is zero (either because the producer has
        # failed to make any matches or because the only
        # matches were with an offer price set to its
        # marginal cost)
        if tentative_best_price < self.marginal_cost:
            return self.marginal_cost
        # Otherwise, return the offer price that is associated
        # with the highest recorded average profit
        else:
            return tentative_best_price
