# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Example: an increase in demand raises both the price and the quantity traded.

Run from the repository root, after installing the package with
`pip install -e .`:

    python examples/example_market.py

See the "Example" section of the README for a walkthrough.
"""

import random

import numpy as np

import supply_and_demand as sd

# Seed both random number generators so that every run gives the same results.
random.seed(1)
market = sd.Market()
market.rng = np.random.default_rng(1)

# Add 20 producers. Each is given a random marginal cost between 1 and 20 and a
# random inventory of 1 to 3 units, uses the "highest_visible" pricing
# strategy, and can see every other producer (a visibility of 1.0 is 100%).
# The intervention number labels the stage of the simulation, starting at 0.
market.add_producers(
    num_to_add=20,
    marginal_cost_min=1,
    marginal_cost_max=20,
    inventory_min=1,
    inventory_max=3,
    visibility_percent_min=1.0,
    visibility_percent_max=1.0,
    pricing="highest_visible",
    intervention_number=0,
)

# Add 20 consumers. Each is given a random reservation price (the most it will
# pay per unit) between 5 and 30 and a random demand of 1 to 3 units, searches
# for the lowest price it can see, and can see every producer.
market.add_consumers(
    num_to_add=20,
    reservation_price_min=5,
    reservation_price_max=30,
    demand_min=1,
    demand_max=3,
    visibility_percent_min=1.0,
    visibility_percent_max=1.0,
    searching="lowest_visible",
    intervention_number=0,
)

# Simulate 50 rounds of trading, starting at round 0. This returns the producer
# and consumer tables, one row per exchange, the average price and the number of
# exchanges in each round, and the textbook equilibrium for comparison.
producers, consumers, matches, average_prices, total_matches, equilibrium = (
    market.simulate_exchanges(num_rounds=50, beginning_round=0, intervention=0, matches=[])
)

# Report the textbook equilibrium and the average over the last 10 rounds
print("Intervention 0")
print(
    "  Equilibrium price and quantity: "
    f"{equilibrium['points_eq_price']:.2f}, {equilibrium['points_eq_quantity']:.0f}"
)
print(
    "  Simulated price and quantity: "
    f"{np.mean(average_prices[-10:]):.2f}, {np.mean(total_matches[-10:]):.1f}"
)

# Increase demand by adding 20 more consumers in intervention 1. The producers
# and their current prices stay as they are.
market.add_consumers(
    num_to_add=20,
    reservation_price_min=5,
    reservation_price_max=30,
    demand_min=1,
    demand_max=3,
    visibility_percent_min=1.0,
    visibility_percent_max=1.0,
    searching="lowest_visible",
    intervention_number=1,
)

# Simulate 50 more rounds, continuing the round numbering from round 50.
(producers_2, consumers_2, matches_2, average_prices_2, total_matches_2, equilibrium_2) = (
    market.simulate_exchanges(num_rounds=50, beginning_round=50, intervention=1, matches=[])
)

# Report the new equilibrium and the new average over the last 10 rounds; the
# higher demand raises both the price and the quantity.
print("Intervention 1")
print(
    "  Equilibrium price and quantity: "
    f"{equilibrium_2['points_eq_price']:.2f}, {equilibrium_2['points_eq_quantity']:.0f}"
)
print(
    "  Simulated price and quantity: "
    f"{np.mean(average_prices_2[-10:]):.2f}, {np.mean(total_matches_2[-10:]):.1f}"
)
