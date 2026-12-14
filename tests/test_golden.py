# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Golden-master tests: seeded scenarios must reproduce recorded output.

See golden_scenarios.py for what these are for and how to regenerate them.
"""

import json
import os

import pytest
from golden_scenarios import SCENARIOS

GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_matches_recorded_output(name):
    path = os.path.join(GOLDEN_DIR, name + ".json")
    if not os.path.exists(path):
        pytest.fail(f"No recorded output at {path}. Run: python tests/generate_golden.py")
    with open(path) as handle:
        expected = json.load(handle)

    actual = SCENARIOS[name]()

    assert actual["intersection"] == expected["intersection"]
    assert actual["average_prices"] == expected["average_prices"]
    assert actual["total_matches"] == expected["total_matches"]
    assert actual["matches"] == expected["matches"]
    assert actual["sellers"] == expected["sellers"]
    assert actual["buyers"] == expected["buyers"]


def test_every_recorded_file_has_a_scenario():
    recorded = {f[:-5] for f in os.listdir(GOLDEN_DIR) if f.endswith(".json")}
    assert recorded <= set(SCENARIOS)
