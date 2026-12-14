# Contributing

Thank you for your interest in Imagine Economics.

**We are not accepting pull requests at this time.** The code is published so
that anyone can read, run, study, and adapt it under the terms of the
[GNU Affero General Public License v3.0](LICENSE), and we may open the
project to outside contributions later.

We do welcome bug reports, questions about how the model works, and suggestions.
For a bug, please include the Python, numpy, and pandas versions, the seed (if
you set one), and the smallest script that shows the problem. You are free to
fork the repository and make your own changes, as long as you follow the
license.

## Working on a fork

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt

pytest                                # the test suite
ruff check . ; ruff format --check .  # lint and formatting
mypy                                  # static type checking
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

The "golden" tests compare seeded simulations with recorded outputs and expect
exact floating-point equality. That holds for the numpy and pandas versions
pinned in `requirements.txt`; with other versions those tests may fail even
though nothing is wrong. Please see `tests/golden_scenarios.py` for details.
