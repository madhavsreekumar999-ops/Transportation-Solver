# Transportation-Solver: Maddy's Solver (CVRP route planning)

A decision-support web app for delivery route planning. You upload a capacitated vehicle routing problem (CVRP) file, and the app builds a route plan for a fleet of identical vehicles leaving from one depot. It checks the plan independently, shows it on a map, vehicle by vehicle, and lets you test "what-if" scenarios against the benchmark plan.

- **Live app:** https://qm2-group27-project.streamlit.app/
- **Repository:** https://github.com/madhavsreekumar999-ops/Transportation-Solver
- **Group 27:** Harigovind C B and Madhav Sreekumar (QM-II project)

The routing algorithm was written by the group with AI assistance. The project uses no ready-made routing algorithms or optimisation solvers (no OR-Tools, PyVRP, Gurobi, CPLEX or similar) and no external optimisation services.

---

## What the app does

1. **Upload** a TSPLIB CVRP file (`.vrp`, any filename). It is read in memory for your browser session only.
2. **Solve (benchmark)** runs the solver for 30 seconds with fixed settings. A small truck drives along the road in the top bar and reaches its end when the time is up; the elapsed and remaining seconds are also shown as text.
3. **Explore the results** in four tabs:

| Tab | What you see |
|---|---|
| **Overview** | A one-sentence summary, KPI cards (total distance, vehicles used, average utilization, feasibility, run time), a fleet strip with one truck per vehicle and its load bar, the route map and a glossary. |
| **Routes** | Pick a vehicle to highlight its route on the map with numbered stops. **▶ Play route** animates a truck along it. There is a dispatch card per vehicle (stops, distance, load out of capacity, status), the stop sequence, a sortable table and a CSV download. |
| **Scenarios** | What-if runs with smaller or larger vehicles, a demand change or a fleet-size cap (presets fill the inputs). Results are compared with the benchmark, with ▲/▼ changes and an optional cost model. Scenario results are labelled as solver estimates and kept separate from the benchmark. |
| **Method** | How the plan is built, the distance rule, units, limits and privacy. |

**Utilization status** is always shown as text and a symbol as well as a colour: ✓ green for healthy (50–95%), ▲ amber for near full (above 95%), ▼ amber for under-used (below 50%), and ✗ red only for a capacity breach.

**Units:** distances are in the coordinate units of the file. TSPLIB files do not state a physical unit, so the app calls them *map units*.

---

## How the solver works (`cvrp/solver.py`, version 3.0)

The objective is the minimum total travel distance. Each edge uses the TSPLIB EUC_2D rule `floor(sqrt(dx² + dy²) + 0.5)`, rounded per edge, and the total includes both legs to and from the depot. Every customer is served exactly once, by one vehicle, without exceeding its capacity, and every route starts and ends at the depot.

1. **Preprocessing:** an integer distance matrix and nearest-neighbour lists (20 neighbours for local search, 100 for the large neighbourhood search).
2. **Construction:** Clarke–Wright parallel savings.
3. **Local search:** intra-route 2-opt, plus inter-route *relocate* and *swap* restricted to each customer's 20 nearest neighbours. Moves are evaluated incrementally and only improving, capacity-feasible moves are applied.
4. **Large neighbourhood search (ruin and recreate)**, in the style of the SISR method, for the rest of the time:
   - **Ruin:** remove strings of adjacent customers (sometimes "split strings") around a random seed customer, about 10 customers on average.
   - **Recreate:** greedy cheapest insertion in a random, demand, far-first or near-first order, skipping each position with probability 0.01 ("blinks").
   - **Acceptance:** simulated annealing whose temperature falls exponentially from 100 to 1 over the remaining time.
   - Every new best solution is polished with the local search.
   - *Version 3.0* makes each search iteration cheaper without changing the method or its settings. Blinks are drawn as random gaps between skipped positions, which keeps the same 0.01 probability with far fewer random draws, and accepting a change no longer recomputes every route's load. This gives about 40% more iterations in the same 30 s.
5. **Deadline:** a monotonic clock starts when `solve()` is called and covers preprocessing, construction and search. The search stops 10 ms before the limit, so the reported time stays within 30 s. The best feasible solution and the time it was found are returned.

### Benchmark mode (default)

Original capacity · unlimited identical vehicles · total integer distance · no extra constraints · **30-second limit** · **seed 42**. The same settings are used for every instance. Every run starts fresh from the input file, with no cached solutions or warm starts.

### Independent validation (`cvrp/validator.py`)

Each plan is rechecked against the input data:
- every customer is served exactly once
- node IDs are valid
- every route starts and ends at the depot
- no route load exceeds capacity
- the total distance, recomputed from scratch, matches

A plan is labelled feasible only if all checks pass.

---

## Performance

All results are from benchmark mode (30 s, seed 42) on the group's laptop: Intel Core i7-11800H (8 cores / 16 threads), Windows 11, Python 3.15. Every plan passed the independent validator, and every run stopped at 29.99 s.

### Solver 3.0: official command-line run (one instance at a time)

| Instance | Customers | Capacity | Vehicles (lower bound) | Clarke–Wright | After local search | Benchmark result | Reference value | Gap |
|---|---|---|---|---|---|---|---|---|
| Instance_1 | 400 | 745 | 29 (29) | 68,975 | 68,540 | **66,664** | 66,154 | +0.77% |
| Instance_2 | 410 | 216 | 19 (19) | 21,716 | 21,370 | **19,920** | 19,712 | +1.06% |
| Instance_3 | 428 | 536 | 62 (61) | 68,622 | 68,318 | **66,110** | 65,449 | +1.01% |

- The best plans were found at 26.7 s, 24.8 s and 16.0 s, after 562,834, 409,662 and 654,595 search iterations. Other programs were using about 39% of the CPU before the runs.
- The **reference values** are best-known objective values given to the group. They are used for comparison only, and they do not appear anywhere in the solver code.
- The Clarke–Wright and local-search figures are deterministic: they repeat exactly on every run, in both solver versions.

### Solver 3.0 compared with 2.0

| Instance | 2.0, seed 42 | 3.0, seed 42 | 2.0, mean gap over 4 seeds | 3.0, mean gap over 4 seeds |
|---|---|---|---|---|
| Instance_1 | 66,592 (+0.66%) | 66,537 (+0.58%) | +0.73% | +0.61% |
| Instance_2 | 19,946 (+1.19%) | 19,867 (+0.79%) | +2.21% | +1.97% |
| Instance_3 | 65,958 (+0.78%) | 65,871 (+0.64%) | +1.07% | +0.99% |

The seed-42 columns ran three instances at once, so each run had a CPU core to itself. The 4-seed means (seeds 42, 1, 2 and 3) ran 12 runs at once on 16 threads, so each run got fewer iterations than in a solo run. Both versions were measured under the same conditions in each comparison.

**Run-to-run variation.** The annealing temperature follows elapsed time, so the final result depends on how fast the machine runs, even with seed 42. A single 30 s run varies by about ±0.3%. That is more than the average gain from version 3.0, so one run of 3.0 can come out worse than a lucky run of 2.0. For example, the official 3.0 runs of Instances 1 and 3 above are longer than the best 2.0 runs. Four recorded 2.0 runs ranged from 66,554 to 66,656, 19,926 to 20,184, and 65,958 to 66,517. On a slower machine, such as the free Streamlit Community Cloud, the app may return slightly longer plans than the command line on a fast laptop.

---

## Run it locally

Developed and tested with Python 3.15 (other versions have not been tested). In PowerShell, from the project folder:

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt pytest
```
```powershell
.venv\Scripts\python -m streamlit run streamlit_app.py
```

### Command line (same solver and defaults as the app, no browser)

```powershell
.venv\Scripts\python -m cvrp path\to\file.vrp --json result.json --routes
```

The CLI prints the total distance, vehicles used, elapsed optimisation time, when the best plan was found, the iteration counts and the validator verdict. `--json` writes the complete routes, timings and improvement history. The options are `--time-limit`, `--seed`, `--k`, `--moves`, `--no-lns` and `--routes`; any change from the defaults is reported as "custom" mode rather than benchmark mode.

From Python, call the same solver and validator directly:

```python
from cvrp import parse_vrp
from cvrp.solver import solve
from cvrp.validator import validate_solution

inst = parse_vrp(open("file.vrp", "rb").read())
sol = solve(inst)                       # benchmark defaults: 30 s, seed 42
report = validate_solution(inst, sol.routes, sol.total_distance)
print(sol.total_distance, sol.elapsed_time, sol.time_to_best, report.status)
```

### Tests

```powershell
.venv\Scripts\python -m pytest
```

The suite has 95 tests when the three instance files are in the project folder. They cover the parser (key formats, node IDs, the distance rounding rule, malformed files), the validator (missing or duplicate customers, overloads, wrong totals, bad IDs and endpoints) and the solver (feasibility, default benchmark settings, the 30 s deadline, the reported elapsed time and the blink rate of version 3.0). The instance files are not in Git, so without them the tests that need them are skipped.

`scripts/instance_summary.py FILE ...` prints a summary table for `.vrp` files.

---

## Project structure

```
streamlit_app.py        Streamlit app (Material Design 3 look, transport visuals)
assets/m3_theme.css     the one static stylesheet loaded by the app
.streamlit/config.toml  theme settings only (no secrets)
cvrp/parser.py          TSPLIB CVRP parser (EUC_2D, one depot, any filename)
cvrp/distance.py        integer EUC_2D distance matrix
cvrp/solver.py          savings + local search + ruin-and-recreate LNS with simulated annealing
cvrp/scenario.py        what-if scenarios (capacity %, demand %, fleet cap) and the cost model
cvrp/validator.py       independent solution checker
cvrp/solution.py        solution container (routes, timings, settings, history)
cvrp/cli.py             command-line entry point (python -m cvrp)
scripts/                helper script for instance summaries
tests/                  pytest suite
requirements.txt        streamlit==1.68.0 (pinned), numpy, pandas, plotly
```

## Scenarios

A scenario changes the operating conditions and is run and reported separately from the benchmark.
- **Vehicle capacity change (%):** new capacity = floor(capacity × (1 + %/100)).
- **Demand change for all customers (%):** new demand = floor(demand × (1 + %/100) + 0.5), with a minimum of 1 for positive demands.
- **Maximum fleet size.**
- **Cost model:** a fixed cost per vehicle plus a cost per map unit. Your own assumptions only re-price a plan; routes are still optimised for distance.

Before solving, a quick check rejects invalid inputs and reports cases that are *proven* infeasible, for example a fleet too small to carry the total demand. If the solver finds no plan, that is not treated as proof that none exists.

## Data handling and privacy

- Uploaded files are processed **in memory, per browser session**. They are never written to disk and never shared between users. **Reset** in the side panel, or closing the tab, clears them.
- The page loads the Roboto font from Google Fonts; no file data is sent with that request. No other external services are used.
- Problem files, private project records, logs and the virtual environment are kept out of this repository (see `.gitignore`).

## Known limits

- Pure Python, single process: one 30 s run reaches roughly 0.6–1.1% above the reference values on the three course instances.
- Supports only TSPLIB `TYPE: CVRP` with `EDGE_WEIGHT_TYPE: EUC_2D` and a single depot. There are no time windows, split deliveries or road distances.
- Some Streamlit widgets (tables, inputs, sliders) take the theme colours but not every Material Design 3 detail.
