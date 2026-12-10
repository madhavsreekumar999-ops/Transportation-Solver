"""CVRP Decision-Support System — MVP (data foundation only).

Current scope: upload a TSPLIB CVRP file (processed in memory, per session),
validate and parse it, show instance statistics and an interactive map of the
depot and customers. Route optimization is not implemented yet.
"""
from __future__ import annotations

import hashlib

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cvrp import VRPParseError, parse_vrp

st.set_page_config(page_title="CVRP Decision Support — MVP", layout="wide")

st.title("Vehicle Routing Decision-Support System")
st.caption("MVP · data foundation · route optimization not yet implemented")

with st.sidebar:
    st.header("Input")
    upload = st.file_uploader(
        "Upload a CVRP file (TSPLIB format, EUC_2D)",
        type=None,  # any filename/extension is accepted; content is validated
        accept_multiple_files=False,
        help="The file is read in memory for your session only; it is not stored.",
    )
    st.divider()
    st.subheader("Progress")
    st.markdown(
        "- ✅ TSPLIB parser (string/bytes, any filename)\n"
        "- ✅ Integer EUC_2D distances\n"
        "- ✅ Independent solution validator\n"
        "- ⏳ Construction heuristic\n"
        "- ⏳ Improvement / metaheuristic (30 s limit)\n"
        "- ⏳ Route visualisation & KPIs\n"
        "- ⏳ Scenario comparison"
    )

if upload is None:
    st.info("Upload a `.vrp` file in the sidebar to inspect it.")
    st.stop()

data = upload.getvalue()
digest = hashlib.sha256(data).hexdigest()

# Parse once per distinct upload, kept in this user's session only.
if st.session_state.get("digest") != digest:
    st.session_state["digest"] = digest
    try:
        st.session_state["instance"] = parse_vrp(data)
        st.session_state["error"] = None
    except VRPParseError as exc:
        st.session_state["instance"] = None
        st.session_state["error"] = str(exc)

if st.session_state.get("error"):
    st.error(f"Could not read **{upload.name}**: {st.session_state['error']}")
    st.stop()

inst = st.session_state["instance"]

st.subheader(f"Instance: {inst.name}")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Customers", f"{inst.n_customers:,}")
c2.metric("Vehicle capacity", f"{inst.capacity:,}")
c3.metric("Total demand", f"{inst.total_demand:,}")
c4.metric("Largest demand", f"{inst.max_demand:,}")
c5.metric("Min. vehicles (LB)", f"{inst.min_vehicles_lb:,}",
          help="Ceiling of total demand ÷ capacity: no feasible plan can use fewer vehicles.")
c6.metric("Depot node ID", str(inst.depot))
st.caption(f"File: {upload.name} · edge weight type {inst.edge_weight_type} · "
           f"distances are rounded per edge: floor(√(dx²+dy²) + 0.5)")

rows = [{"node": i, "x": inst.coords[i][0], "y": inst.coords[i][1], "demand": inst.demands[i],
         "type": "Depot" if i == inst.depot else "Customer"} for i in inst.node_ids]
df = pd.DataFrame(rows)
cust = df[df["type"] == "Customer"]
dep = df[df["type"] == "Depot"]

left, right = st.columns([3, 1])
with left:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cust["x"], y=cust["y"], mode="markers", name="Customers",
        marker=dict(size=6 + 10 * cust["demand"] / max(inst.max_demand, 1),
                    color=cust["demand"], colorscale="Blues", showscale=True,
                    colorbar=dict(title="Demand"), line=dict(width=0.5, color="#333")),
        customdata=cust[["node", "demand"]],
        hovertemplate="Customer %{customdata[0]}<br>demand %{customdata[1]}<br>(%{x}, %{y})<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=dep["x"], y=dep["y"], mode="markers", name="Depot",
        marker=dict(symbol="star", size=20, color="#d62728", line=dict(width=1, color="black")),
        customdata=dep[["node"]],
        hovertemplate="Depot %{customdata[0]}<br>(%{x}, %{y})<extra></extra>",
    ))
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04),
                      xaxis_title="x", yaxis_title="y")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, width="stretch")

with right:
    st.markdown("**Demand distribution**")
    hist = go.Figure(go.Histogram(x=cust["demand"], nbinsx=20, marker_color="#1f77b4"))
    hist.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="demand", yaxis_title="customers")
    st.plotly_chart(hist, width="stretch")
    st.markdown("**Summary**")
    st.dataframe(pd.DataFrame({
        "value": [inst.dimension, inst.n_customers, inst.capacity, inst.total_demand,
                  int(cust["demand"].min()), round(float(cust["demand"].mean()), 2), inst.max_demand,
                  inst.min_vehicles_lb, round(inst.total_demand / (inst.min_vehicles_lb * inst.capacity), 3)]},
        index=["Nodes (incl. depot)", "Customers", "Capacity", "Total demand", "Min demand",
               "Mean demand", "Max demand", "Vehicle lower bound", "Avg. fill at LB"]),
        width="stretch")

with st.expander("Node data"):
    st.dataframe(df, width="stretch", hide_index=True)

st.warning("Optimization is not available in this MVP. Routing plans, KPIs and scenarios will be "
           "added in the next development steps.")
