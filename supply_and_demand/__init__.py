# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Imagine Economics supply-and-demand market simulation.

The public names below are re-exported so that
``import supply_and_demand as sd; sd.Market()`` can be used to create a market.
"""

from .consumer import Consumer
from .equilibrium import curve_equilibrium, fit_line, points_equilibrium, quantity_at_price
from .market import UNSPECIFIED, Market
from .match import ProducerConsumerMatch
from .match_history import MatchHistory
from .producer import NO_PRICE_LIMIT, Producer
from .profit_observations import ProfitObservations

__all__ = [
    "NO_PRICE_LIMIT",
    "UNSPECIFIED",
    "Consumer",
    "Market",
    "MatchHistory",
    "Producer",
    "ProducerConsumerMatch",
    "ProfitObservations",
    "curve_equilibrium",
    "fit_line",
    "points_equilibrium",
    "quantity_at_price",
]
