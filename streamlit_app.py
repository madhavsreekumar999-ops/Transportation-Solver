"""Vehicle Routing Decision-Support System (CVRP) — Streamlit app.

Uploads are processed in memory and kept only in this browser session's
``st.session_state``. The solver, its benchmark defaults and the validator live
in the ``cvrp`` package and are the same code the command line uses.
"""
from __future__ import annotations

import hashlib
import threading
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cvrp import (DEFAULT_SETTINGS, CostModel, ScenarioSpec, VRPParseError, parse_vrp, precheck,
                  run_scenario, solve, validate_solution)

st.set_page_config(page_title="Route Planner — CVRP Decision Support", page_icon="🚚", layout="wide")

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D",
           "#EECA3B", "#79706E", "#2F8F9D", "#D37295", "#8CD17D", "#B6992D", "#499894", "#A0CBE8"]
DEPOT_COLOR = "#111111"
BENCH_TL = DEFAULT_SETTINGS["time_limit"]
BENCH_SEED = DEFAULT_SETTINGS["seed"]


# ----------------------------------------------------------------------------- helpers
def fmt_int(x) -> str:
    return "—" if x is None else f"{int(round(x)):,}"


def fmt_pct(x, signed=False) -> str:
    if x is None:
        return "—"
    return f"{x:+.1f}%" if signed else f"{x:.1f}%"


def run_with_progress(fn, time_limit: float, label: str):
    """Run ``fn`` (a solver call) in a worker thread and show a time-based progress bar.

    The bar reflects elapsed time against the run's time limit (the solver always
    stops at its limit). The main thread only wakes every 0.25 s, so the solver is
    not measurably slowed. A live best distance would need a callback inside the
    solver, so it is not shown.
    """
    box: dict = {}

    def work():
        try:
            box["result"] = fn()
        except Exception as exc:  # surfaced to the user below
            box["error"] = exc

    th = threading.Thread(target=work, daemon=True)
    bar = st.progress(0.0, text=label)
    t0 = time.perf_counter()
    th.start()
    while th.is_alive():
        el = time.perf_counter() - t0
        bar.progress(min(el / max(time_limit, 1e-9), 1.0),
                     text=f"{label} — {el:,.0f} s of {time_limit:,.0f} s")
        time.sleep(0.25)
    th.join()
    bar.empty()
    if "error" in box:
        raise box["error"]
    return box["result"]


def route_rows(inst, sol, rep):
    rows = []
    for i, (r, chk) in enumerate(zip(sol.routes, rep.routes), start=1):
        util = 100.0 * chk.load / inst.capacity
        flag = "Near full (>95%)" if util > 95 else ("Under-used (<50%)" if util < 50 else "")
        rows.append({"Vehicle": i, "Stops": chk.customers, "Distance": chk.distance, "Load": chk.load,
                     "Capacity": inst.capacity, "Utilization %": round(util, 1), "Flag": flag,
                     "Visit sequence": " → ".join(map(str, r))})
    return pd.DataFrame(rows)


def kpis(inst, sol, rep, cost_model: CostModel | None = None) -> dict:
    v = rep.vehicles_used
    util = 100.0 * inst.total_demand / (v * inst.capacity) if v else None
    out = {"distance": rep.recomputed_total if rep.feasible else sol.total_distance, "vehicles": v,
           "util": util, "feasible": rep.feasible}
    if cost_model is not None:
        out["cost"] = cost_model.cost(v, out["distance"])
    return out


def route_key(n_routes: int) -> str:
    """Colour key for route_map, shown ABOVE the map (not beside it) so the map keeps the full
    width on every screen. Plain HTML that wraps to the screen width; one swatch per vehicle."""
    chip = ('<span style="display:inline-flex;align-items:center;gap:4px;margin:0 10px 4px 0;'
            'font-size:0.8rem;white-space:nowrap">{sym}{label}</span>')
    items = [chip.format(sym=f'<span style="color:{DEPOT_COLOR};font-size:1rem">&#9733;</span>', label="Depot")]
    for i in range(1, n_routes + 1):
        col = PALETTE[(i - 1) % len(PALETTE)]
        sym = f'<span style="display:inline-block;width:16px;height:4px;border-radius:2px;background:{col}"></span>'
        items.append(chip.format(sym=sym, label=i))
    return ('<div style="line-height:1.2"><div style="font-size:0.8rem;color:#555;margin-bottom:4px">'
            'Map key: route colour by vehicle number</div>'
            '<div style="display:flex;flex-wrap:wrap">' + "".join(items) + "</div></div>")


def route_map(inst, routes, title="", highlight: int | None = None, height=620):
    """Interactive map, one trace per route. Its colour key is route_key(), shown above the map."""
    fig = go.Figure()
    xy = inst.coords
    for i, r in enumerate(routes, start=1):
        xs = [xy[n][0] for n in r]
        ys = [xy[n][1] for n in r]
        col = PALETTE[(i - 1) % len(PALETTE)]
        dim = highlight is not None and highlight != i
        hl = highlight == i
        stops = r[1:-1]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers+text" if hl else "lines+markers",
            name=f"Vehicle {i}",
            line=dict(color="#D0D0D0" if dim else col, width=4 if hl else (1 if dim else 2)),
            marker=dict(size=9 if hl else 5, color="#D0D0D0" if dim else col),
            text=[""] + [str(k) for k in range(1, len(stops) + 1)] + [""] if hl else None,
            textposition="top center", textfont=dict(size=11, color="#000"),
            customdata=[[n, inst.demands[n]] for n in r],
            hovertemplate=f"Vehicle {i}<br>node %{{customdata[0]}} · demand %{{customdata[1]}}<extra></extra>",
            opacity=0.35 if dim else 1.0,
        ))
    dx, dy = xy[inst.depot]
    fig.add_trace(go.Scatter(x=[dx], y=[dy], mode="markers", name="Depot",
                             marker=dict(symbol="star", size=22, color=DEPOT_COLOR, line=dict(width=2, color="white")),
                             hovertemplate=f"Depot (node {inst.depot})<extra></extra>"))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      showlegend=False,   # the key is shown above the map instead (route_key)
                      plot_bgcolor="white", xaxis=dict(showgrid=True, gridcolor="#EEE", zeroline=False),
                      yaxis=dict(showgrid=True, gridcolor="#EEE", zeroline=False))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)        # equal x and y scale
    return fig


def customers_map(inst):
    fig = go.Figure()
    cs = inst.customers
    fig.add_trace(go.Scatter(x=[inst.coords[c][0] for c in cs], y=[inst.coords[c][1] for c in cs],
                             mode="markers", name="Customers",
                             marker=dict(size=6, color=PALETTE[0], opacity=0.8),
                             customdata=[[c, inst.demands[c]] for c in cs],
                             hovertemplate="node %{customdata[0]} · demand %{customdata[1]}<extra></extra>"))
    dx, dy = inst.coords[inst.depot]
    fig.add_trace(go.Scatter(x=[dx], y=[dy], mode="markers", name="Depot",
                             marker=dict(symbol="star", size=22, color=DEPOT_COLOR, line=dict(width=2, color="white"))))
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      xaxis=dict(gridcolor="#EEE"), yaxis=dict(gridcolor="#EEE"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# ----------------------------------------------------------------------------- sidebar
ss = st.session_state
with st.sidebar:
    st.title("🚚 Route Planner")
    st.caption("Plan delivery routes from one depot with limited vehicle capacity.")
    upload = st.file_uploader("1 · Upload a problem file", type=None,
                              help="A standard CVRP file in TSPLIB format (usually .vrp). Any file name works. "
                                   "The file is read in memory for your session only and is not stored.")
    st.subheader("2 · Run settings")
    st.markdown(f"**Benchmark run** · time limit **{BENCH_TL:.0f} s** · random seed **{BENCH_SEED}** · "
                "original capacity · unlimited identical vehicles")
    run_clicked = st.button("Plan routes (benchmark)", type="primary", width="stretch",
                            disabled=upload is None)
    st.caption("Benchmark settings are fixed so results are comparable. "
               "Use the **Scenarios** tab to explore other conditions.")

# ----------------------------------------------------------------------------- empty state
if upload is None:
    st.header("Welcome")
    st.markdown(
        "This tool builds delivery routes that **serve every customer exactly once**, never overload a vehicle, "
        "and keep the **total travel distance** as low as possible.\n\n"
        "**How to start**\n"
        "1. Upload a problem file in the sidebar (TSPLIB CVRP format).\n"
        "2. Click **Plan routes (benchmark)**. A run takes about 30 seconds.\n"
        "3. Review the **Overview** and **Routes** tabs, then try what-if questions in **Scenarios**.")
    st.info("No file uploaded yet. Your data stays in this browser session only.")
    st.stop()

data = upload.getvalue()
digest = hashlib.sha256(data).hexdigest()
if ss.get("digest") != digest:                     # new file: reset this session's results
    ss.clear()
    ss["digest"] = digest
    try:
        ss["instance"], ss["error"] = parse_vrp(data), None
    except VRPParseError as exc:
        ss["instance"], ss["error"] = None, str(exc)
    ss["saved"] = []

if ss.get("error"):
    st.error(f"**{upload.name}** could not be read: {ss['error']}")
    st.stop()

inst = ss["instance"]

if run_clicked:
    try:
        sol = run_with_progress(lambda: solve(inst), BENCH_TL, "Planning routes (benchmark)")
        rep = validate_solution(inst, sol.routes, sol.total_distance)
        sol.feasible = rep.feasible
        ss["bench"] = (sol, rep)
    except Exception as exc:
        st.error(f"The run failed: {exc}")

bench = ss.get("bench")

st.title(f"{inst.name}")
st.caption(f"{inst.n_customers:,} customers · vehicle capacity {inst.capacity:,} · total demand "
           f"{inst.total_demand:,} · at least {inst.min_vehicles_lb} vehicles needed · file: {upload.name}")

TAB_NAMES = ["Overview", "Routes", "Scenarios", "Method and assumptions"]
try:
    # Keep the open tab when an input (e.g. a cost assumption) reruns the page (Streamlit >= 1.68).
    tab_over, tab_routes, tab_scen, tab_method = st.tabs(TAB_NAMES, key="main_tabs", on_change="rerun")
except TypeError:  # older Streamlit without stateful tabs
    tab_over, tab_routes, tab_scen, tab_method = st.tabs(TAB_NAMES)

# ----------------------------------------------------------------------------- Overview
with tab_over:
    if bench is None:
        st.info("Click **Plan routes (benchmark)** in the sidebar to build a routing plan. "
                "Below are the depot (★) and the customers.")
        st.plotly_chart(customers_map(inst), width="stretch")
    else:
        sol, rep = bench
        k = kpis(inst, sol, rep)
        if rep.feasible:
            st.success(f"**{k['vehicles']} vehicles** serve all {inst.n_customers:,} customers with a total distance of "
                       f"**{fmt_int(k['distance'])} units**; on average vehicles are **{k['util']:.0f}% full**, "
                       "and the plan passed every feasibility check.")
        else:
            st.error("The plan did **not** pass the feasibility check: " +
                     "; ".join(v.message for v in rep.violations[:3]))
        c = st.columns(3) + st.columns(2)          # two rows: readable on laptops and phones
        c[0].metric("Total distance", f"{fmt_int(k['distance'])}",
                    help="Sum of all route lengths in map units, depot legs included. Each leg is rounded to a whole number.")
        c[1].metric("Vehicles used", f"{k['vehicles']}",
                    help=f"Number of routes. At least {inst.min_vehicles_lb} are needed to carry the total demand.")
        c[2].metric("Average fill", fmt_pct(k["util"]),
                    help="Total demand divided by the capacity of the vehicles used.")
        c[3].metric("Feasible", "Yes" if rep.feasible else "No",
                    help="Checked independently: every customer once, no overloaded vehicle, routes start and end at the depot, distance recomputed.")
        c[4].metric("Run time", f"{sol.elapsed_time:,.1f} s",
                    help=f"Optimization time, limit {BENCH_TL:.0f} s. The best plan was found after {sol.time_to_best:,.1f} s.")
        names = [f"Vehicle {i}" for i in range(1, len(sol.routes) + 1)]
        pick = st.selectbox("Highlight one route (shows its stop order)", ["None"] + names, key="hl_over")
        hl = None if pick == "None" else names.index(pick) + 1
        st.html(route_key(len(sol.routes)))
        st.plotly_chart(route_map(inst, sol.routes, highlight=hl), width="stretch")
        st.caption("Tip: hover over a line to see its vehicle; use the box above the map to highlight one route.")

# ----------------------------------------------------------------------------- Routes
with tab_routes:
    if bench is None:
        st.info("No plan yet. Click **Plan routes (benchmark)** in the sidebar.")
    else:
        sol, rep = bench
        df = route_rows(inst, sol, rep)
        st.markdown(f"**{len(df)} routes.** Click a column header to sort. "
                    "Rows in **amber** are near full (above 95%); rows in **blue** are under-used (below 50%).")

        def shade(row):
            u = row["Utilization %"]
            colr = "background-color: #FFF4D6" if u > 95 else ("background-color: #E3EEFA" if u < 50 else "")
            return [colr] * len(row)

        st.dataframe(
            df.style.apply(shade, axis=1).format({"Distance": "{:,}", "Load": "{:,}", "Capacity": "{:,}"}),
            hide_index=True, width="stretch",
            column_config={
                "Utilization %": st.column_config.ProgressColumn("Utilization", min_value=0, max_value=100,
                                                                 format="%.1f%%", help="Load ÷ capacity"),
                "Distance": st.column_config.NumberColumn("Distance (units)"),
                "Visit sequence": st.column_config.TextColumn("Visit sequence (node IDs, depot first and last)",
                                                              width="large"),
            })
        st.download_button("Download routes (CSV)", df.to_csv(index=False).encode(),
                           file_name=f"{inst.name}_benchmark_routes.csv", mime="text/csv")

# ----------------------------------------------------------------------------- Scenarios
with tab_scen:
    st.warning("**Scenario results are estimates from the solver, not guarantees.** They are always labelled as "
               "scenarios and kept separate from the benchmark plan.")
    st.markdown("##### Cost assumptions")
    cc = st.columns(2)
    fixed = cc[0].number_input("Fixed cost per vehicle used", min_value=0.0, value=float(ss.get("fixed", 0.0)),
                               step=10.0, help="Your assumption, e.g. daily cost of one vehicle and driver.")
    perd = cc[1].number_input("Cost per distance unit", min_value=0.0, value=float(ss.get("perd", 1.0)),
                              step=0.1, help="Your assumption, e.g. fuel and wear per map unit.")
    ss["fixed"], ss["perd"] = fixed, perd
    cm = CostModel(fixed, perd)
    st.caption("Costs only re-price a plan; routes are still optimised for distance.")

    st.markdown("##### New scenario")
    with st.form("scenario_form"):
        f = st.columns(4)
        name = f[0].text_input("Name", value=f"Scenario {len(ss.get('saved', [])) + 1}")
        cap_pct = f[1].number_input("Vehicle capacity change (%)", value=0.0, step=5.0,
                                    help="−10 means vehicles carry 10% less. New capacity is rounded down.")
        dem_pct = f[2].number_input("Demand change, all customers (%)", value=0.0, step=5.0,
                                    help="+10 means every customer orders 10% more (rounded to whole units).")
        use_fleet = f[3].checkbox("Limit fleet size")
        fleet = f[3].number_input("Maximum vehicles", min_value=0, value=int(inst.min_vehicles_lb), step=1)
        tl = st.slider("Time limit for this scenario (s)", 5, 30, 30, step=5)
        go_run = st.form_submit_button("Check and run scenario", type="primary")

    if go_run:
        spec = ScenarioSpec(name or "Scenario", cap_pct, dem_pct, int(fleet) if use_fleet else None)
        pc = precheck(inst, spec)
        if pc["status"] == "invalid":
            st.error("Invalid input: " + " ".join(pc["messages"]))
            ss["last"] = None
        elif pc["status"] == "proven_infeasible":
            st.error("**Proven infeasible — no plan can exist under these conditions.** " + " ".join(pc["messages"]))
            ss["last"] = {"spec": spec, "status": "proven_infeasible", "messages": pc["messages"]}
        else:
            res = run_with_progress(lambda: run_scenario(inst, spec, time_limit=tl), tl, f"Running {spec.name}")
            ss["last"] = {"spec": spec, "status": res.status, "messages": res.messages, "res": res}

    last = ss.get("last")
    if last:
        spec = last["spec"]
        if last["status"] == "feasible":
            res = last["res"]
            k = kpis(res.instance, res.solution, res.report, cm)
            st.success(f"**{spec.name}** ({spec.describe()}): feasible plan with **{k['vehicles']} vehicles**, "
                       f"distance **{fmt_int(k['distance'])}**, average fill **{k['util']:.0f}%**, "
                       f"run time {res.solution.elapsed_time:,.1f} s. *(Scenario estimate)*")
        elif last["status"] == "not_found":
            st.warning(f"**{spec.name}**: " + " ".join(last["messages"]))
        if st.button("Save this scenario for comparison"):
            ss["saved"].append(last)
            ss["last"] = None
            st.rerun()

    st.markdown("##### Compare with the benchmark")
    saved = ss.get("saved", [])
    if bench is None:
        st.info("Run the benchmark first (sidebar) to compare scenarios against it.")
    elif not saved:
        st.info("No saved scenarios yet.")
    else:
        bsol, brep = bench
        bk = kpis(inst, bsol, brep, cm)
        rows = [{"Name": "Benchmark (baseline)", "Type": "Benchmark", "Conditions": "original data",
                 "Status": "Feasible" if brep.feasible else "Infeasible", "Distance": bk["distance"],
                 "Vehicles": bk["vehicles"], "Avg fill %": bk["util"], "Cost": bk["cost"],
                 "Δ Distance %": 0.0, "Δ Vehicles": 0, "Δ Cost %": 0.0}]
        for s in saved:
            sp = s["spec"]
            row = {"Name": sp.name, "Type": "Scenario", "Conditions": sp.describe()}
            if s["status"] == "feasible":
                r = s["res"]
                k = kpis(r.instance, r.solution, r.report, cm)
                row.update({"Status": "Feasible", "Distance": k["distance"], "Vehicles": k["vehicles"],
                            "Avg fill %": k["util"], "Cost": k["cost"],
                            "Δ Distance %": 100 * (k["distance"] - bk["distance"]) / bk["distance"],
                            "Δ Vehicles": k["vehicles"] - bk["vehicles"],
                            "Δ Cost %": 100 * (k["cost"] - bk["cost"]) / bk["cost"] if bk["cost"] else None})
            else:
                row.update({"Status": "Proven infeasible" if s["status"] == "proven_infeasible"
                            else "Not found in time limit"})
            rows.append(row)
        cmp = pd.DataFrame(rows)

        def color_delta(v):
            if v is None or pd.isna(v) or v == 0:
                return ""
            return "color: #1B7F3B; font-weight: 600" if v < 0 else "color: #B42318; font-weight: 600"

        st.dataframe(
            cmp.style.map(color_delta, subset=["Δ Distance %", "Δ Vehicles", "Δ Cost %"]).format(
                {"Distance": lambda v: fmt_int(v) if pd.notna(v) else "—",
                 "Vehicles": lambda v: fmt_int(v) if pd.notna(v) else "—",
                 "Avg fill %": lambda v: fmt_pct(v) if pd.notna(v) else "—",
                 "Cost": lambda v: f"{v:,.0f}" if pd.notna(v) else "—",
                 "Δ Distance %": lambda v: fmt_pct(v, True) if pd.notna(v) else "—",
                 "Δ Vehicles": lambda v: f"{int(v):+d}" if pd.notna(v) else "—",
                 "Δ Cost %": lambda v: fmt_pct(v, True) if pd.notna(v) else "—"}),
            hide_index=True, width="stretch")
        st.caption("Green = lower than the benchmark, red = higher. Costs use the assumptions above. "
                   "All scenario figures are solver estimates, not guarantees.")

        feas = cmp[(cmp["Type"] == "Scenario") & (cmp["Status"] == "Feasible")]
        if len(feas):
            fig = go.Figure()
            for col, colr in [("Δ Distance %", "#4C78A8"), ("Δ Cost %", "#F58518")]:
                fig.add_trace(go.Bar(name=col.replace("Δ ", "Change in ").replace(" %", " (%)"),
                                     x=feas["Name"], y=feas[col], marker_color=colr))
            fig.add_trace(go.Bar(name="Change in vehicles (%)", x=feas["Name"],
                                 y=100 * feas["Δ Vehicles"] / bk["vehicles"], marker_color="#54A24B"))
            fig.update_layout(barmode="group", height=360, yaxis_title="Change vs benchmark (%)",
                              margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                              title="Scenarios compared with the benchmark")
            fig.add_hline(y=0, line_color="#888")
            st.plotly_chart(fig, width="stretch")

        st.markdown("##### View a plan on the map")
        options = ["Benchmark (baseline)"] + [s["spec"].name for s in saved if s["status"] == "feasible"]
        view = st.selectbox("Plan", options, key="view_plan")
        if view == "Benchmark (baseline)":
            st.html(route_key(len(bsol.routes)))
            st.plotly_chart(route_map(inst, bsol.routes, title="Benchmark plan", height=520), width="stretch")
        else:
            s = next(s for s in saved if s["status"] == "feasible" and s["spec"].name == view)
            r = s["res"]
            st.html(route_key(len(r.solution.routes)))
            st.plotly_chart(route_map(r.instance, r.solution.routes,
                                      title=f"Scenario: {view} ({s['spec'].describe()}) — estimate", height=520),
                            width="stretch")
        if st.button("Clear saved scenarios"):
            ss["saved"] = []
            st.rerun()

# ----------------------------------------------------------------------------- Method
with tab_method:
    st.markdown(f"""
#### What the tool optimises
- **Goal:** the shortest total travel distance. Every customer is visited exactly once, by one vehicle, and no
  vehicle carries more than its capacity. All routes start and end at the depot.
- **Distance:** straight-line distance between map coordinates, with **each leg rounded to the nearest whole
  number** (TSPLIB EUC_2D rule), summed over all legs including the trips to and from the depot.

#### How the plan is built
1. **Starting plan:** Clarke–Wright *savings* (joins customers whose combined trip saves the most distance).
2. **Improvement:** small changes inside and between routes — reversing a section of a route (2-opt),
   moving one customer to another route, and swapping two customers — using each customer's 20 nearest neighbours.
3. **Large neighbourhood search:** repeatedly removes a group of nearby customers and re-inserts them in the
   cheapest places, sometimes accepting a slightly worse plan to escape dead ends (simulated annealing),
   until the time limit.

#### Benchmark settings (fixed)
- Time limit **{BENCH_TL:.0f} seconds** (includes all preparation), random seed **{BENCH_SEED}**, original capacity,
  unlimited identical vehicles, total distance objective, no extra constraints.
- Results can differ slightly between computers, because a faster computer does more search steps in 30 seconds.
- Solver version 2.0: the search stops 10 milliseconds before the limit, so the reported run time never exceeds it.

#### Checks
- Every plan is re-checked by an **independent validator** that recomputes coverage, loads, depot rules and the
  total distance from the uploaded data. Plans that fail are never labelled feasible.

#### Scenario assumptions
- Capacity change: new capacity = old capacity × (1 + change), **rounded down**.
- Demand change: each positive demand × (1 + change), **rounded to the nearest whole unit** (at least 1).
- Fleet limit: plans may use at most the given number of vehicles.
- **Proven infeasible** is shown only when it is certain (a customer needs more than a vehicle carries, or total
  demand exceeds the fleet's total capacity). If the search simply does not find a plan in time, the app says
  **"not found within the time limit"** — this is not proof that no plan exists.
- Costs = fixed cost × vehicles + cost per unit × distance, using **your** assumptions; routes are optimised for
  distance, not cost.

#### Limits
- Scenario and benchmark results are solver estimates, not guaranteed optima.
- Uploaded files are kept in memory for your browser session only and are not stored.
""")
