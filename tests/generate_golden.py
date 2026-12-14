# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Imagine Economics

"""Regenerate the golden-master files in tests/golden/.

    python tests/generate_golden.py

This should only be run when a change in behavior is intended and has been
reviewed (via the diff of the .json output files).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from golden_scenarios import SCENARIOS  # noqa: E402


def main():
    golden_dir = os.path.join(HERE, "golden")
    os.makedirs(golden_dir, exist_ok=True)
    for name, scenario in SCENARIOS.items():
        path = os.path.join(golden_dir, name + ".json")
        with open(path, "w", newline="\n") as handle:
            json.dump(scenario(), handle, indent=0, sort_keys=True)
            handle.write("\n")
        print("wrote", os.path.relpath(path))


if __name__ == "__main__":
    main()
