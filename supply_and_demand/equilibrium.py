# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Supply and demand lines, and the equilibrium of supply and demand."""

from collections.abc import Sequence

import numpy as np

# The number of decimal places that fitted lines, equilibrium values, and
# quantities are rounded to
EQUILIBRIUM_DECIMALS = 2


def fit_line(prices: Sequence[float]) -> tuple[float, float]:
    """Fit a straight line to a list of prices.

    The first price is treated as the value at quantity 1, the second at
    quantity 2, and so on. For example, a sorted list of reservation prices
    is a demand curve.

    Args:
        prices: The prices to fit a line to.

    Returns:
        The slope and intercept of the line, rounded to
        ``EQUILIBRIUM_DECIMALS`` decimal places, or zeros if there are no
        prices.
    """
    if len(prices) == 0:
        return 0, 0

    # Create an array with the quantities 1, 2, 3, ...
    x = np.arange(1, len(prices) + 1)

    # Create a matrix that has the quantities as the first column
    # and 1's as the second column
    A = np.vstack([x, np.ones(len(x))]).T

    # Run a linear regression of the prices (dependent variable)
    # against the variables in the A coefficient matrix
    slope, intercept = np.linalg.lstsq(A, np.array(prices), rcond=None)[0]

    return round(slope, EQUILIBRIUM_DECIMALS), round(intercept, EQUILIBRIUM_DECIMALS)


def curve_equilibrium(
    supply_slope: float, supply_intercept: float, demand_slope: float, demand_intercept: float
) -> tuple[float, float]:
    """Find where a supply line crosses a demand line.

    Each line has the form price = slope * quantity + intercept.

    Args:
        supply_slope: The slope of the supply line.
        supply_intercept: The intercept of the supply line.
        demand_slope: The slope of the demand line.
        demand_intercept: The intercept of the demand line.

    Returns:
        The price and quantity at which the lines cross, rounded to
        ``EQUILIBRIUM_DECIMALS`` decimal places. Parallel lines never cross,
        so zeros are returned for them.
    """
    if supply_slope - demand_slope == 0:
        return 0, 0

    quantity = round(
        (demand_intercept - supply_intercept) / (supply_slope - demand_slope), EQUILIBRIUM_DECIMALS
    )
    price = round(
        (supply_slope * demand_intercept - supply_intercept * demand_slope)
        / (supply_slope - demand_slope),
        EQUILIBRIUM_DECIMALS,
    )
    return price, quantity


def points_equilibrium(
    reservation_prices: Sequence[float], marginal_costs: Sequence[float]
) -> tuple[float, float]:
    """Find the equilibrium of the schedules themselves, not of fitted lines.

    The quantity is the number of units for which the buyer's reservation
    price is above the seller's marginal cost. The price is halfway between
    the reservation price and marginal cost of the last pair that trades.

    Args:
        reservation_prices: The reservation prices of the units demanded,
            sorted from highest to lowest.
        marginal_costs: The marginal costs of the units supplied, sorted
            from lowest to highest.

    Returns:
        The price and quantity, or zeros if either list is empty or if no
        unit trades (that is, if the first seller's marginal cost is not
        below the first buyer's reservation price).
    """
    num_pairs = min(len(reservation_prices), len(marginal_costs))
    if num_pairs == 0:
        return 0, 0

    quantity = 0
    while quantity < num_pairs and reservation_prices[quantity] > marginal_costs[quantity]:
        quantity += 1

    # If no unit trades, there is no equilibrium price
    if quantity == 0:
        return 0, 0

    marginal_pair = quantity - 1
    price = (marginal_costs[marginal_pair] + reservation_prices[marginal_pair]) / 2
    return price, quantity


def quantity_at_price(
    slope: float, intercept: float, price: float, fallback_quantity: float, is_demand: bool
) -> float:
    """Find the quantity at which a line is at the given price.

    The line has the form price = slope * quantity + intercept, and the
    quantity is never less than zero.

    A flat line has no single answer. A flat demand line means that buyers
    want the good at any price up to the line's height (and none above it),
    and a flat supply line means that sellers offer it at any price from the
    line's height up (and none below it). Within that range every quantity
    works, so the fallback quantity is returned, and outside it the quantity
    is zero.

    Args:
        slope: The slope of the line.
        intercept: The intercept of the line.
        price: The price at which to find the quantity.
        fallback_quantity: The quantity to return for a flat line when the
            price is within the range where the line applies.
        is_demand: True for a demand line, False for a supply line.

    Returns:
        The quantity, rounded to ``EQUILIBRIUM_DECIMALS`` decimal places.
    """
    if slope == 0:
        in_range = price <= intercept if is_demand else price >= intercept
        return fallback_quantity if in_range else 0

    return max(0, round((price - intercept) / slope, EQUILIBRIUM_DECIMALS))
