# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Seeded scenarios whose complete output is recorded in tests/golden/*.json.

These are "golden master" (characterization) tests: they do not say the output
is correct, only that it has not changed. They exist so that any major updates
to the supply_and_demand package can be shown to preserve behavior exactly.
When behavior is changed on purpose, review the difference and regenerate
the files with:

    python tests/generate_golden.py

Exact floating-point equality is expected, which holds for the numpy and pandas
versions pinned in requirements.txt. A different numpy or pandas version may
legitimately change the random stream, in which case regenerate and review.
"""

import json

from helpers import build_random_market, run_simulation


def to_plain(output):
    """Reduce a simulation result to JSON-friendly Python values."""

    def frame(df):
        return {"columns": list(df.columns), "rows": df.values.tolist()}

    plain = {
        "average_prices": [float(x) for x in output.average_prices],
        "total_matches": [int(x) for x in output.total_matches],
        "intersection": {k: float(v) for k, v in output.intersection.items()},
        "matches": frame(output.matches),
        "sellers": frame(output.sellers),
        "buyers": frame(output.buyers),
    }
    # Normalize numpy scalars, tuples, etc. exactly as a save/load would.
    return json.loads(json.dumps(plain, default=_default))


def _default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def _simple(
    seed, pricing, searching="lowest_visible", rounds=30, producers=8, consumers=8, floor=None
):
    market = build_random_market(seed, producers, consumers, pricing, searching)
    if floor is not None:
        market.set_minimum_sales_price(floor)
    return to_plain(run_simulation(market, rounds))


def highest_visible():
    return _simple(101, "highest_visible")


def maximize_profit():
    return _simple(102, "maximize_profit", rounds=60, producers=6, consumers=6)


def always_increase():
    return _simple(103, "always_increase")


def loyalty():
    return _simple(104, "loyalty_pricing", "loyalty_searching")


def price_floor():
    return _simple(105, "always_increase", floor=12)


def price_ceiling():
    market = build_random_market(108, 8, 8, "maximize_profit")
    market.set_maximum_sales_price(8)
    return to_plain(run_simulation(market, 40))


def mid_run_modification():
    """Run, change the producers (a new 'intervention'), run again."""
    market = build_random_market(106, 8, 8, "maximize_profit")
    run_simulation(market, 20)
    market.modify_producers(-1, -1, -1, -1, -1, -1, 15, 15, -1, -1, -1, -1)  # every cost becomes 15
    return to_plain(run_simulation(market, 20, beginning_round=20, intervention=1))


def replayed_matches():
    market = build_random_market(107, 8, 8, "highest_visible")
    first = run_simulation(market, 15)
    last = first.matches[first.matches["round"] == first.matches["round"].max()]
    return to_plain(run_simulation(market, 5, beginning_round=15, matches=last.to_dict("records")))


SCENARIOS = {
    "highest_visible": highest_visible,
    "maximize_profit": maximize_profit,
    "always_increase": always_increase,
    "loyalty": loyalty,
    "price_floor": price_floor,
    "price_ceiling": price_ceiling,
    "mid_run_modification": mid_run_modification,
    "replayed_matches": replayed_matches,
}
