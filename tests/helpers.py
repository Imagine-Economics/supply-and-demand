# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Shared helpers for the supply_and_demand tests.

Randomness: the supply_and_demand package draws from both Python's global
``random`` module and the ``Market.rng`` numpy generator.
``seed_everything`` and ``build_random_market`` seed both so a scenario can
be reproduced exactly.
"""

import random

import numpy as np

import supply_and_demand as sd

# A pricing label that matches no branch in Producer.calculate_offer_price, so a
# producer using it keeps whatever ``offer_price`` the test gives it. This lets
# a test control prices exactly while still using the real matching engine.
FIXED_PRICING = "fixed"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def producer_dict(
    producer_id,
    marginal_cost,
    inventory=1,
    pricing=FIXED_PRICING,
    visible_producers=(),
    visibility_percent=1.0,
    intervention_number=0,
):
    """A producer in the dict form used by Market.add_producers_from_list."""
    return {
        "id": producer_id,
        "intervention_number": intervention_number,
        "marginal_cost": marginal_cost,
        "inventory": inventory,
        "visibility_percent": visibility_percent,
        "pricing": pricing,
        "visible_producers": list(visible_producers),
    }


def consumer_dict(
    consumer_id,
    reservation_price,
    demand=1,
    searching="lowest_visible",
    visible_producers=(),
    visibility_percent=1.0,
    intervention_number=0,
):
    """A consumer in the dict form used by Market.add_consumers_from_list."""
    return {
        "id": consumer_id,
        "intervention_number": intervention_number,
        "reservation_price": reservation_price,
        "demand": demand,
        "visibility_percent": visibility_percent,
        "searching": searching,
        "visible_producers": list(visible_producers),
    }


def build_market(producers, consumers, seed=0):
    """Build a Market with no randomness in its setup.

    ``producers`` and ``consumers`` are lists of dicts (see producer_dict and
    consumer_dict). Any consumer or producer without an explicit
    ``visible_producers`` list sees every producer.
    """
    seed_everything(seed)
    market = sd.Market()
    market.rng = np.random.default_rng(seed)

    all_ids = [p["id"] for p in producers]
    for entity in list(producers) + list(consumers):
        if not entity["visible_producers"]:
            entity["visible_producers"] = list(all_ids)

    market.add_consumers_from_list(consumers)
    market.add_producers_from_list(producers, [])
    return market


def build_random_market(
    seed,
    num_producers=30,
    num_consumers=30,
    pricing="highest_visible",
    searching="lowest_visible",
    mc=(1, 20),
    rp=(5, 30),
    inventory=(1, 3),
    demand=(1, 3),
    visibility=(0.5, 1.0),
):
    """Build a market with randomly drawn producers and consumers."""
    seed_everything(seed)
    market = sd.Market()
    market.rng = np.random.default_rng(seed)
    market.add_producers(
        num_producers,
        mc[0],
        mc[1],
        inventory[0],
        inventory[1],
        visibility[0],
        visibility[1],
        pricing,
        0,
    )
    market.add_consumers(
        num_consumers,
        rp[0],
        rp[1],
        demand[0],
        demand[1],
        visibility[0],
        visibility[1],
        searching,
        0,
    )
    return market


class SimulationOutput:
    """Named access to the list that simulate_exchanges returns."""

    def __init__(self, raw):
        (
            self.sellers,
            self.buyers,
            self.matches,
            self.average_prices,
            self.total_matches,
            self.intersection,
        ) = raw


def run_simulation(market, num_rounds=50, beginning_round=0, intervention=0, matches=()):
    return SimulationOutput(
        market.simulate_exchanges(num_rounds, beginning_round, intervention, list(matches))
    )
