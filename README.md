# Session-20 — Vehicle Routing Decision-Support System (CVRP)

**Status: MVP (data foundation).** Upload a TSPLIB CVRP file, get it validated and parsed, and inspect instance statistics and an interactive depot/customer map. Route optimization is not implemented yet.

## Contents
- `cvrp/parser.py` — TSPLIB CVRP parser (str/bytes, any filename, EUC_2D, single depot)
- `cvrp/distance.py` — integer EUC_2D distances: `floor(sqrt(dx² + dy²) + 0.5)` per edge
- `cvrp/validator.py` — independent solution validator (coverage, IDs, depot, capacity, total distance)
- `cvrp/solution.py` — solution container (routes, distance, timings, settings)
- `streamlit_app.py` — Streamlit MVP app

## Run locally
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt pytest
.venv\Scripts\python -m streamlit run streamlit_app.py
.venv\Scripts\python -m pytest
```
Instance files are not included in this repository; upload your own `.vrp` file in the app.
