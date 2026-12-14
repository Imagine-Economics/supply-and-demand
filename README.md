# supply-and-demand

[![CI](https://github.com/Imagine-Economics/supply-and-demand/actions/workflows/ci.yml/badge.svg)](https://github.com/Imagine-Economics/supply-and-demand/actions/workflows/ci.yml)

This repository contains the simulation engine behind the supply-and-demand
modules on [Imagine Economics](https://imagineeconomics.org/). The engine
simulates a market in which individual producers set prices, consumers search
for the best purchasing options, and trades occur over many rounds. Learners can
watch supply-and-demand outcomes emerge from the decisions of, and the
interactions among, individual agents in the market. The goals of this teaching
approach include: introducing computational thinking for economic systems;
building intuition about how markets work; and exploring how fundamental
assumptions impact model results.

This repository contains only the simulation engine and its tests. The Imagine
Economics website, its front-end interface and visualizations, and its back-end
web service and command parser remain private.

## What the simulation models

- **Producers** (sellers) that each have a marginal cost, an inventory (i.e.,
  number of units to sell each round), and a pricing strategy. The possible
  pricing strategies are:
  - `highest_visible` moves toward the highest price at which a visible rival
    recently sold.
  - `maximize_profit` tests a range of prices and focuses in on the one that
    earns the most.
  - `always_increase` raises the price if all inventory is sold and lowers it
    if only some inventory is sold.
  - `loyalty_pricing` raises or lowers the price depending on whether the
    producer is keeping its loyal customers.
- **Consumers** (buyers) that each have a reservation price, a demand (i.e.,
  number of units to buy each round), and a search technique. The possible
  search techniques are:
  - `lowest_visible` buys at the lowest price the consumer can see.
  - `loyalty_searching` attempts to keep buying from producers it has
  bought from before.
- **Visibility.** Each producer and consumer can be restricted to see only
  some of the producers, so markets can be fragmented or well connected.
- **Price limits.** A market can have a minimum sales price (a price floor)
  or a maximum sales price (a price ceiling).
- **Equilibrium.** The textbook equilibrium, found both from fitted supply and
  demand lines and from the schedules themselves, is reported alongside the
  simulated outcome so the two can be compared.

## Installation

Python 3.12 or newer is required.

```powershell
git clone https://github.com/Imagine-Economics/supply-and-demand.git
cd supply-and-demand
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

The last command installs the `supply_and_demand` package in editable mode so
that Python can import it from anywhere, including the example below.

## Example

This example (1) builds a market with 20 producers and 20 consumers, (2)
simulates 50 rounds, (3) increases demand by adding 20 more consumers, and (4)
simulates an additional 50 rounds. As in the traditional supply and demand
model, where an increase in demand raises both the equilibrium price and
equilibrium quantity, here we expect the average price and the total number
of units traded to also increase.

The code for this simulation is shown below and is also in
[`examples/example_market.py`](examples/example_market.py).
After installing as described above, run it from the repository root:

```powershell
python examples/example_market.py
```

The same example is also available as a step-by-step Jupyter notebook,
[`examples/example_market.ipynb`](examples/example_market.ipynb), which adds a
chart of price and quantity by round. The notebook needs a few extra packages;
install them and open it with:

```powershell
pip install -e ".[examples]"
jupyter lab examples/example_market.ipynb
```

The code is as follows:

```python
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
```

Each call to `simulate_exchanges` returns the producer and consumer tables (as
pandas data frames), a data frame with one row per exchange, the average
exchange price and the number of exchanges in each round, and a dict describing
the textbook equilibrium. The `intervention` number identifies the stage of the
simulation. It is recorded for each producer and consumer when it is added, and
the simulation uses it to mark the start of a new stage: for example, producers
using the `maximize_profit` strategy restart their search for the best price
whenever `intervention` is above zero. Setting `beginning_round` to the next
round number keeps the round numbering continuous across stages. Note that the
columns of the returned data frames have labels that say "seller" and "buyer"
(for example, `seller_order_number`), which mean producer and consumer,
respectively.

In the example above, because both random number generators are seeded, you
should see output that looks similar to what is shown below (with some possible
differences based on your exact Python and computing environment). In each
stage, the simulated price and quantity land close to the textbook equilibrium.
And as expected, comparing the outcomes between Intervention 0 and Intervention
1 shows how adding consumers can raise both price and quantity.

```text
Intervention 0
  Equilibrium price and quantity: 12.20, 28
  Simulated price and quantity: 12.97, 26.3
Intervention 1
  Equilibrium price and quantity: 18.05, 37
  Simulated price and quantity: 18.86, 36.0
```

The simulation engine supports commands beyond adding producers and consumers.
Calling `market.set_minimum_sales_price(...)` or
`market.set_maximum_sales_price(...)` before simulating adds a price floor or
ceiling, respectively. For example:

```python
# Add a price floor of 22: no sale can take place below this price. The floor
# is above the equilibrium price of about 18, so it limits trading.
market.set_minimum_sales_price(22)
results = market.simulate_exchanges(num_rounds=50, beginning_round=100, intervention=2, matches=[])

# Remove the floor, and add a price ceiling of 10 (below the equilibrium price)
# before the next simulation.
market.set_minimum_sales_price(sd.NO_PRICE_LIMIT)
market.set_maximum_sales_price(10)
```

Calling `market.modify_producers(...)` and `market.modify_consumers(...)`
changes the existing producers and consumers between simulations, respectively.
For example:

```python
# Give the producers whose marginal cost is between 15 and 20 a new random
# marginal cost between 5 and 10, as if they had adopted a cheaper technology.
# A range limit of sd.UNSPECIFIED is skipped, so no other characteristic is
# filtered on or changed.
market.modify_producers(
    filter_mc_min=15,
    filter_mc_max=20,
    filter_inv_min=sd.UNSPECIFIED,
    filter_inv_max=sd.UNSPECIFIED,
    filter_vis_min=sd.UNSPECIFIED,
    filter_vis_max=sd.UNSPECIFIED,
    modify_mc_min=5,
    modify_mc_max=10,
    modify_inv_min=sd.UNSPECIFIED,
    modify_inv_max=sd.UNSPECIFIED,
    modify_vis_min=sd.UNSPECIFIED,
    modify_vis_max=sd.UNSPECIFIED,
)

# Let every consumer see only half of the producers, chosen at random. This
# makes the market more fragmented.
market.modify_consumers(
    filter_rp_min=sd.UNSPECIFIED,
    filter_rp_max=sd.UNSPECIFIED,
    filter_dem_min=sd.UNSPECIFIED,
    filter_dem_max=sd.UNSPECIFIED,
    filter_vis_min=sd.UNSPECIFIED,
    filter_vis_max=sd.UNSPECIFIED,
    modify_rp_min=sd.UNSPECIFIED,
    modify_rp_max=sd.UNSPECIFIED,
    modify_dem_min=sd.UNSPECIFIED,
    modify_dem_max=sd.UNSPECIFIED,
    modify_vis_min=0.5,
    modify_vis_max=0.5,
)
```

The docstrings in `supply_and_demand/` describe every class, method, and tuning
parameter. The parameters of the pricing strategies are named constants at the
top of `supply_and_demand/producer.py`.

## Tests

```powershell
pip install -r requirements-dev.txt
pytest
```

The tests include unit tests for each part of the model, invariants that every
simulation must satisfy (such as no one trading at a loss and no seller
selling more than its inventory), and recorded "golden" runs that detect any
change in behavior. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the lint and type-checking commands.

## License

The code in this repository is licensed under the
[GNU Affero General Public License, version 3](LICENSE) only
(`AGPL-3.0-only`). If you run a modified version of the
program as a network service, the AGPL requires you to offer your users the
source code of your modified version.

The following are outside this license and are not part of this repository:

- The Imagine Economics website, its front-end interface and visualizations,
  and its back-end web service and command parser. These remain private; this
  license grants no rights to them.
- The educational text and other content on the Imagine Economics website,
  which are licensed separately under
  [Creative Commons Attribution-NonCommercial-ShareAlike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- The Imagine Economics name and logo. This license does not grant permission
  to use them. If you build on this code, please give your project its own
  name and do not imply that it is endorsed by Imagine Economics.

Copyright (C) 2026 Imagine Economics.
