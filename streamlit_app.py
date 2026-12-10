"""Maddy's Solver: vehicle routing decision support (CVRP), Streamlit app.

Uploads are processed in memory and kept only in this browser session's
``st.session_state``. The solver, its benchmark defaults and the validator live
in the ``cvrp`` package and are the same code the command line uses. This file
only handles presentation: layout, wording, colours and charts.

Safety: the only CSS is the static file assets/m3_theme.css. Custom HTML comes
from fixed templates in this file, and every value placed in it is passed
through html.escape. Text from the uploaded file is shown only as plain text
(st.code / escaped HTML), never as raw HTML or Markdown.
"""
from __future__ import annotations

import base64
import hashlib
import html
import math
import re
import threading
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from cvrp import (DEFAULT_SETTINGS, CostModel, ScenarioSpec, VRPParseError, parse_vrp, precheck,
                  run_scenario, solve, validate_solution)

APP_NAME = "Maddy's Solver"
st.set_page_config(page_title=f"{APP_NAME} · Route planning", page_icon=":material/local_shipping:",
                   layout="wide")
st.html(Path(__file__).parent / "assets" / "m3_theme.css")       # the one static style sheet

BENCH_TL = DEFAULT_SETTINGS["time_limit"]
BENCH_SEED = DEFAULT_SETTINGS["seed"]

# M3 colour roles used in charts and HTML templates (same values as assets/m3_theme.css). The scheme is
# the M3 baseline, with the tertiary roles set to a high-visibility amber (road signage) accent.
M3 = {"primary": "#6750A4", "primary_container": "#EADDFF", "secondary": "#625B71",
      "secondary_container": "#E8DEF8", "tertiary": "#8B5000", "tertiary_container": "#FFDDB8",
      "on_tertiary_container": "#2D1600", "signal_amber": "#FFB300", "on_surface": "#1D1B20",
      "on_surface_variant": "#49454F", "outline_variant": "#CAC4D0", "surface_variant": "#E7E0EC",
      "grid": "#ECE6F0", "success": "#386A20", "success_container": "#B8F397", "error": "#B3261E",
      "error_container": "#F9DEDC"}


def util_status(load: int, capacity: int) -> dict:
    """Utilization cue for one vehicle: green when healthy, amber above 95% or below 50%, error colour
    only for a capacity breach. Every cue also carries a text label and a symbol (never colour alone)."""
    u = 100.0 * load / capacity
    if load > capacity:
        return {"u": u, "kind": "breach", "label": "Over capacity", "sym": "✗",
                "bar": M3["error"], "bg": M3["error_container"]}
    if u > 95:
        return {"u": u, "kind": "amber", "label": "Near full", "sym": "▲",
                "bar": M3["tertiary"], "bg": M3["tertiary_container"]}
    if u < 50:
        return {"u": u, "kind": "amber", "label": "Under-used", "sym": "▼",
                "bar": M3["tertiary"], "bg": M3["tertiary_container"]}
    return {"u": u, "kind": "ok", "label": "Healthy", "sym": "✓", "bar": M3["success"], "bg": "#DCF5C8"}
# 20 distinguishable route colours (Kelly's colours of maximum contrast, white and black left out)
ROUTE_COLORS = ["#0067A5", "#F38400", "#008856", "#BE0032", "#875692", "#882D17", "#E68FAC", "#2B3D26",
                "#F6A600", "#604E97", "#8DB600", "#E25822", "#A1CAF1", "#B3446C", "#654522", "#C2B280",
                "#DCD300", "#848482", "#F99379", "#1E1E1E"]
DEPOT_COLOR = M3["on_surface"]
DIM_COLOR = M3["outline_variant"]

# One Plotly template for every chart: Roboto, light gridlines, the route colours.
pio.templates["m3"] = go.layout.Template(layout=dict(
    font=dict(family="Roboto, Arial, sans-serif", size=13, color=M3["on_surface"]),
    title=dict(font=dict(family="Roboto, Arial, sans-serif", size=16, color=M3["on_surface"]), x=0, xanchor="left"),
    colorway=ROUTE_COLORS, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    xaxis=dict(automargin=True, showgrid=True, gridcolor=M3["grid"], zeroline=False, linecolor=M3["outline_variant"],
               tickfont=dict(color=M3["on_surface_variant"])),
    yaxis=dict(automargin=True, showgrid=True, gridcolor=M3["grid"], zeroline=False, linecolor=M3["outline_variant"],
               tickfont=dict(color=M3["on_surface_variant"])),
    hoverlabel=dict(font=dict(family="Roboto, Arial, sans-serif", size=13), bgcolor="#322F35",
                    font_color="#F5EFF7", bordercolor="#322F35"),
    legend=dict(font=dict(size=12)),
))
pio.templates.default = "m3"


def show_chart(fig, key=None):
    """All charts go through here: theme=None keeps our M3 template (not Streamlit's chart theme)."""
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


# ----------------------------------------------------------------------------- helpers
def fmt_int(x) -> str:
    return "—" if x is None else f"{int(round(x)):,}"


def fmt_pct(x, signed=False) -> str:
    if x is None:
        return "—"
    return f"{x:+.1f}%" if signed else f"{x:.1f}%"


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def md_escape(text: str) -> str:
    """Make user-typed text (e.g. a scenario name) safe to place inside Markdown."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def stops_text(n) -> str:
    return f"{int(n)} stop" + ("" if int(n) == 1 else "s")


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def run_with_progress(fn, time_limit: float, label: str, road=None):
    """Run ``fn`` (a solver call) in a worker thread while a small truck drives along a road.

    The truck is a CSS animation that lasts exactly the run's time limit, so it reaches the end
    of the road when the solver stops. ``road`` is a placeholder on the app-bar road (benchmark
    solves); without one, a small road is drawn here (scenario runs, which start further down
    the page). Progress is also given as text (elapsed and remaining seconds), never by motion
    alone. The main thread only wakes every 0.25 s, so the solver is not measurably slowed.
    """
    box: dict = {}

    def work():
        try:
            box["result"] = fn()
        except Exception as exc:  # surfaced to the user below
            box["error"] = exc

    mini = road is None
    if mini:
        road = st.empty()
    road.html(truck_run_html(time_limit, mini=mini))
    status = st.empty()
    safe_label = md_escape(label)
    th = threading.Thread(target=work, daemon=True)
    t0 = time.perf_counter()
    th.start()
    synced = 0.0
    while th.is_alive():
        el = time.perf_counter() - t0
        left = max(time_limit - el, 0.0)
        if el - synced >= 1.0:          # re-sync the truck each second (browsers pause animations in hidden tabs)
            road.html(truck_run_html(time_limit, mini=mini, elapsed=el))
            synced = el
        status.caption(f":material/local_shipping: {safe_label}: {el:,.0f} s elapsed, about {left:,.0f} s left "
                       f"(limit {time_limit:,.0f} s)")
        time.sleep(0.25)
    th.join()
    road.empty()
    status.empty()
    if "error" in box:
        raise box["error"]
    return box["result"]


def route_rows(inst, sol, rep):
    rows = []
    for i, (r, chk) in enumerate(zip(sol.routes, rep.routes), start=1):
        stt = util_status(chk.load, inst.capacity)
        rows.append({"Vehicle": i, "Stops": chk.customers, "Distance": chk.distance, "Load": chk.load,
                     "Capacity": inst.capacity, "Utilization %": round(stt["u"], 1),
                     "Flag": f"{stt['sym']} {stt['label']}",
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


def route_color(i: int) -> str:
    return ROUTE_COLORS[(i - 1) % len(ROUTE_COLORS)]


# ----------------------------------------------------------------------------- fixed HTML templates
def route_key_html(n_routes: int, highlight: int | None = None) -> str:
    """Colour key shown ABOVE a route map (the map keeps the full width). Integers only."""
    items = [f'<span class="md-key-item">{DEPOT_KEY_ICON}Depot</span>']
    for i in range(1, n_routes + 1):
        col = M3["primary"] if highlight == i else (DIM_COLOR if highlight else route_color(i))
        items.append(f'<span class="md-key-item"><span class="md-key-swatch" style="background:{esc(col)}">'
                     f'</span>{int(i)}</span>')
    title = ("Map key: route colour by vehicle number" if highlight is None
             else f"Map key: vehicle {int(highlight)} is highlighted in purple; other routes are grey")
    return f'<div class="md-key-title">{esc(title)}</div><div class="md-key">{"".join(items)}</div>'


def facts_html(facts: list[tuple[str, str]]) -> str:
    """A row of outlined chips with file facts. Every label and value is escaped."""
    return '<div class="md-facts">' + "".join(
        f'<span class="md-fact">{esc(k)} <b>{esc(v)}</b></span>' for k, v in facts) + "</div>"


def step_card_html(num: int, title: str, body: str) -> str:
    return (f'<div class="md-step-num">{int(num)}</div><p class="md-card-title">{esc(title)}</p>'
            f'<p class="md-card-body">{esc(body)}</p>')


# Our own simple shapes (no copied artwork): a depot building, a road with lane markings, a truck and pins.
HERO_SVG = """
<svg viewBox="0 0 800 190" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="800" height="190" rx="16" fill="#EADDFF"/>
  <circle cx="700" cy="44" r="22" fill="#FFDDB8"/>
  <path d="M0 120 Q200 96 400 118 T800 112 L800 190 L0 190 Z" fill="#E8DEF8"/>
  <g>
    <rect x="40" y="70" width="150" height="70" fill="#4A4458"/>
    <polygon points="30,72 115,30 200,72" fill="#625B71"/>
    <rect x="62" y="96" width="44" height="44" fill="#FFB300"/>
    <line x1="62" y1="107" x2="106" y2="107" stroke="#8B5000" stroke-width="3"/>
    <line x1="62" y1="118" x2="106" y2="118" stroke="#8B5000" stroke-width="3"/>
    <line x1="62" y1="129" x2="106" y2="129" stroke="#8B5000" stroke-width="3"/>
    <rect x="124" y="90" width="48" height="18" fill="#EADDFF"/>
    <text x="148" y="103" font-family="Roboto, Arial, sans-serif" font-size="11" font-weight="700" fill="#21005D" text-anchor="middle">DEPOT</text>
  </g>
  <rect x="0" y="146" width="800" height="30" fill="#3B3A40"/>
  <line x1="0" y1="161" x2="800" y2="161" stroke="#FFB300" stroke-width="4" stroke-dasharray="28 18"/>
  <g transform="translate(330 104)">
    <rect x="0" y="0" width="98" height="46" rx="4" fill="#6750A4"/>
    <rect x="10" y="10" width="78" height="6" rx="3" fill="#EADDFF"/>
    <path d="M98 12 L126 12 L142 30 L142 46 L98 46 Z" fill="#4F378B"/>
    <rect x="106" y="17" width="20" height="13" rx="2" fill="#D0BCFF"/>
    <rect x="138" y="36" width="6" height="5" fill="#FFB300"/>
    <circle cx="26" cy="48" r="10" fill="#1D1B20"/><circle cx="26" cy="48" r="4" fill="#CAC4D0"/>
    <circle cx="118" cy="48" r="10" fill="#1D1B20"/><circle cx="118" cy="48" r="4" fill="#CAC4D0"/>
  </g>
  <g fill="#8B5000">
    <path d="M560 96 a14 14 0 1 1 28 0 c0 12 -14 26 -14 26 s-14 -14 -14 -26z"/>
    <path d="M640 84 a12 12 0 1 1 24 0 c0 10 -12 22 -12 22 s-12 -12 -12 -22z"/>
    <path d="M722 100 a12 12 0 1 1 24 0 c0 10 -12 22 -12 22 s-12 -12 -12 -22z"/>
  </g>
  <g fill="#FFFFFF"><circle cx="574" cy="96" r="5"/><circle cx="652" cy="84" r="4.5"/><circle cx="734" cy="100" r="4.5"/></g>
  <path d="M440 132 C500 128 520 112 560 120 S640 104 652 108 S710 124 734 124" fill="none" stroke="#6750A4" stroke-width="3" stroke-dasharray="6 6"/>
</svg>
"""

def svg_img(svg: str, cls: str, alt: str = "") -> str:
    """Static SVG shown as an <img> data URI (Streamlit's HTML sanitizer removes inline <svg>)."""
    b64 = base64.b64encode(svg.strip().encode()).decode()
    return f'<img class="{esc(cls)}" alt="{esc(alt)}" src="data:image/svg+xml;base64,{b64}">'


def _truck_svg(body: str) -> str:
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 20">'
            f'<rect x="0" y="2" width="20" height="13" rx="2" fill="{body}"/>'
            f'<path d="M20 6 H26 L31 11 V15 H20 Z" fill="{body}"/>'
            '<rect x="22" y="7.5" width="4" height="3.5" fill="#FFFFFF"/>'
            '<circle cx="7" cy="16.5" r="3" fill="#1D1B20"/><circle cx="25" cy="16.5" r="3" fill="#1D1B20"/></svg>')


# The truck that drives along the road while the solver runs (light body, so it shows on the dark road).
ROAD_TRUCK_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 20">'
                  '<rect x="0" y="2" width="20" height="13" rx="2" fill="#FFFFFF"/>'
                  '<path d="M20 6 H26 L31 11 V15 H20 Z" fill="#D0BCFF"/>'
                  '<rect x="22" y="7.5" width="4" height="3.5" fill="#4F378B"/>'
                  '<rect x="3" y="5" width="14" height="3" rx="1.5" fill="#6750A4"/>'
                  '<circle cx="7" cy="16.5" r="3" fill="#1D1B20" stroke="#CAC4D0" stroke-width="1"/>'
                  '<circle cx="25" cy="16.5" r="3" fill="#1D1B20" stroke="#CAC4D0" stroke-width="1"/></svg>')
ROAD_TRUCK_SRC = "data:image/svg+xml;base64," + base64.b64encode(ROAD_TRUCK_SVG.encode()).decode()


def truck_run_html(time_limit: float, mini: bool = False, elapsed: float = 0.0) -> str:
    """Fixed template: the truck animation lasts exactly the time limit; a negative delay of the elapsed
    time places it where it should be now (numbers only, formatted here)."""
    img = (f'<img class="md-road-truck" src="{ROAD_TRUCK_SRC}" style="animation-duration:{float(time_limit):.2f}s;'
           f'animation-delay:-{max(float(elapsed), 0.0):.2f}s" '
           f'alt="Solving: the truck reaches the end of the road when the {float(time_limit):.0f} s time limit is up">')
    run = f'<div class="md-road-run">{img}</div>'
    return f'<div class="md-mini-road">{run}</div>' if mini else run


HERO_IMG = svg_img(HERO_SVG, "md-hero", "Illustration: a truck leaving the depot on a road towards delivery stops")
TRUCK_ICON_SVG = svg_img(_truck_svg(M3["secondary"]), "md-fleet-truck")
TRUCK_ICON_SEL = svg_img(_truck_svg(M3["primary"]), "md-fleet-truck")
DEPOT_KEY_ICON = svg_img('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12">'
                         '<path d="M0 12 V4.5 L6 0 L12 4.5 V12 Z" fill="#1D1B20"/>'
                         '<rect x="4" y="7" width="4" height="5" fill="#FFB300"/></svg>', "md-key-house")


def fleet_strip_html(rows: list[tuple[int, int, int]], capacity: int, selected: int | None) -> str:
    """One small truck per vehicle with a fill bar (load as a share of capacity). Integers only."""
    tiles = []
    for v, load, stops in rows:
        s = util_status(load, capacity)
        sel = " md-fleet-sel" if selected == v else ""
        tiles.append(
            f'<div class="md-fleet-tile md-fleet-{esc(s["kind"])}{sel}" title="Vehicle {int(v)}: load {int(load)} '
            f'of {int(capacity)} ({s["u"]:.0f}%), {stops_text(stops)}, {esc(s["label"])}">'
            f'{TRUCK_ICON_SEL if selected == v else TRUCK_ICON_SVG}<div class="md-fleet-num">{int(v)}</div>'
            f'<div class="md-fleet-bar"><span style="width:{min(s["u"], 100):.1f}%;background:{esc(s["bar"])}"></span></div>'
            f'<div class="md-fleet-pct">{esc(s["sym"])} {s["u"]:.0f}%</div></div>')
    return f'<div class="md-fleet">{"".join(tiles)}</div>'


def dispatch_card_html(v: int, stops: int, load: int, capacity: int, distance: int, depot: int) -> str:
    """Dispatch card for one route. Integers only; every value is escaped anyway."""
    s = util_status(load, capacity)
    return (
        f'<div class="md-disp-head"><span class="md-disp-veh">{TRUCK_ICON_SEL} Vehicle {int(v)}</span>'
        f'<span class="md-disp-flag md-disp-{esc(s["kind"])}">{esc(s["sym"])} {esc(s["label"])}</span></div>'
        f'<div class="md-disp-grid">'
        f'<div><span class="md-disp-k">Stops</span><span class="md-disp-v">{int(stops)}</span></div>'
        f'<div><span class="md-disp-k">Distance</span><span class="md-disp-v">{int(distance):,}</span></div>'
        f'<div><span class="md-disp-k">Load / capacity</span><span class="md-disp-v">{int(load):,} / {int(capacity):,}</span></div>'
        f'</div>'
        f'<div class="md-fleet-bar md-disp-bar"><span style="width:{min(s["u"], 100):.1f}%;background:{esc(s["bar"])}"></span></div>'
        f'<div class="md-disp-foot">{s["u"]:.0f}% of capacity · starts and ends at the depot (node {int(depot)})</div>')


# ----------------------------------------------------------------------------- charts
def add_depot(fig, inst):
    """Depot as a small warehouse-style marker of FIXED screen size (Plotly markers and text are sized
    in pixels, so it stays small at every zoom level): a dark square body, a roof glyph placed just
    above it, an amber door, and a 'Depot' label."""
    x, y = inst.coords[inst.depot]
    fig.add_trace(go.Scatter(                       # body + roof (text sits a fixed few pixels above)
        x=[x], y=[y], mode="markers+text", name="Depot", showlegend=False,
        marker=dict(symbol="square", size=11, color=DEPOT_COLOR, line=dict(color="#FFFFFF", width=1)),
        text=["▲"], textposition="top center", textfont=dict(size=13, color=DEPOT_COLOR),
        hovertemplate=f"Depot (node {inst.depot})<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", hoverinfo="skip", showlegend=False,   # door
                             marker=dict(symbol="square", size=4, color=M3["signal_amber"])))
    fig.add_annotation(x=x, y=y, yshift=26, text="<b>Depot</b>", showarrow=False,
                       font=dict(size=11, color=M3["on_tertiary_container"]), bgcolor=M3["tertiary_container"],
                       bordercolor=M3["tertiary"], borderwidth=1, borderpad=1)


def _arrows(xs, ys):
    """Leg midpoints and headings (degrees clockwise from up) for direction arrows."""
    mx, my, ang = [], [], []
    for a in range(len(xs) - 1):
        dx, dy = xs[a + 1] - xs[a], ys[a + 1] - ys[a]
        if dx == 0 and dy == 0:
            continue
        mx.append((xs[a] + xs[a + 1]) / 2)
        my.append((ys[a] + ys[a + 1]) / 2)
        ang.append(math.degrees(math.atan2(dx, dy)))
    return mx, my, ang


def route_map(inst, routes, title="", highlight: int | None = None, height=620, play=False):
    """Interactive map, equal x and y scale. Each route is a line with direction arrows; customers are
    small pins; the depot is a warehouse marker. The highlighted route is drawn in the primary colour on
    top with its stop numbers, the others turn grey. With play=True a Play button moves a truck marker
    along the highlighted route. The colour key is route_key_html()."""
    fig = go.Figure()
    xy = inst.coords
    order = [i for i in range(1, len(routes) + 1) if i != highlight] + ([highlight] if highlight else [])
    for i in order:
        r = routes[i - 1]
        xs = [xy[n][0] for n in r]
        ys = [xy[n][1] for n in r]
        dim = highlight is not None and highlight != i
        hl = highlight == i
        col = M3["primary"] if hl else (DIM_COLOR if dim else route_color(i))
        stops = r[1:-1]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", name=f"Vehicle {i}", hoverinfo="skip",
            line=dict(color=col, width=4 if hl else (1 if dim else 2)), opacity=0.6 if dim else 1.0))
        mx, my, ang = _arrows(xs, ys)
        fig.add_trace(go.Scatter(
            x=mx, y=my, mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(symbol="arrow", size=13 if hl else 10, angle=ang, color=col, line=dict(width=0)),
            opacity=0.5 if dim else 1.0))
        fig.add_trace(go.Scatter(          # customers on this route: small pins
            x=xs[1:-1], y=ys[1:-1], mode="markers+text" if hl else "markers", name=f"Vehicle {i} stops",
            marker=dict(size=10 if hl else 6, color=col, line=dict(color="#FFFFFF", width=1)),
            text=[str(k) for k in range(1, len(stops) + 1)] if hl else None,
            textposition="top center", textfont=dict(size=12, color=M3["on_surface"]),
            customdata=[[k, n, inst.demands[n]] for k, n in enumerate(stops, start=1)],
            hovertemplate=f"Vehicle {i} · stop %{{customdata[0]}}<br>node %{{customdata[1]}} · "
                          f"load at stop %{{customdata[2]}}<extra></extra>",
            opacity=0.6 if dim else 1.0))
    add_depot(fig, inst)
    if play and highlight:
        r = routes[highlight - 1]
        pts = [xy[n] for n in r]
        path = []                                       # 4 steps per leg for a smooth, light animation
        for a in range(len(pts) - 1):
            for t in range(4):
                path.append((pts[a][0] + (pts[a + 1][0] - pts[a][0]) * t / 4,
                             pts[a][1] + (pts[a + 1][1] - pts[a][1]) * t / 4))
        path.append(pts[-1])
        truck_idx = len(fig.data)
        fig.add_trace(go.Scatter(x=[path[0][0]], y=[path[0][1]], mode="markers", name="Truck",
                                 hoverinfo="skip", showlegend=False,
                                 marker=dict(symbol="square", size=16, color=M3["signal_amber"],
                                             line=dict(color=M3["on_surface"], width=2))))
        fig.frames = [go.Frame(data=[go.Scatter(x=[px], y=[py])], traces=[truck_idx], name=str(f))
                      for f, (px, py) in enumerate(path)]
        fig.update_layout(updatemenus=[dict(
            type="buttons", direction="left", x=0, y=1.0, xanchor="left", yanchor="bottom", pad=dict(t=0, b=6),
            bgcolor=M3["primary_container"], bordercolor=M3["primary"], font=dict(color="#21005D"),
            buttons=[dict(label="▶ Play route", method="animate",
                          args=[None, dict(frame=dict(duration=90, redraw=False), fromcurrent=False,
                                           transition=dict(duration=0), mode="immediate")]),
                     dict(label="❚❚ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
    top = 40 if (title or (play and highlight)) else 10
    fig.update_layout(title=title or None, height=height, margin=dict(l=10, r=10, t=top, b=10), showlegend=False)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)        # equal x and y scale
    return fig


def customers_map(inst):
    fig = go.Figure()
    cs = inst.customers
    fig.add_trace(go.Scatter(x=[inst.coords[c][0] for c in cs], y=[inst.coords[c][1] for c in cs],
                             mode="markers", name="Customers (stops)",
                             marker=dict(size=8, color=M3["primary"], line=dict(color="#FFFFFF", width=1)),
                             customdata=[[c, inst.demands[c]] for c in cs],
                             hovertemplate="node %{customdata[0]} · demand %{customdata[1]}<extra></extra>"))
    add_depot(fig, inst)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# ----------------------------------------------------------------------------- plain-language errors
def explain_parse_error(detail: str) -> tuple[str, str]:
    """Turn a parser message into (what is wrong, what to do next) for a non-technical user."""
    d = detail.lower()
    if "empty" in d:
        return ("The file is empty.", "Choose the .vrp file again; it may not have saved or downloaded fully.")
    if "only cvrp" in d or "edge_weight_type" in d or "not supported" in d:
        return ("This file describes a kind of routing problem this tool does not handle.",
                "Use a capacitated vehicle routing file (TYPE: CVRP) with straight-line distances "
                "(EDGE_WEIGHT_TYPE: EUC_2D) and one depot.")
    if "missing" in d:
        return ("A required part of the file is missing.",
                "Check that the file has DIMENSION, CAPACITY, EDGE_WEIGHT_TYPE, NODE_COORD_SECTION, "
                "DEMAND_SECTION and DEPOT_SECTION (ending with -1). Re-export the file from its source if needed.")
    if "duplicate" in d or "appears more than once" in d:
        return ("Something in the file is listed twice.", "Remove the repeated line or section, then upload again.")
    if "depot" in d:
        return ("The depot is not set up correctly.",
                "The DEPOT_SECTION must name one location from the coordinate list, end with -1, "
                "and the depot's demand must be 0.")
    if "demand" in d or "capacity" in d:
        return ("A demand or capacity value is not usable.",
                "Demands must be whole numbers of 0 or more, and the vehicle capacity a positive whole number.")
    if "not a number" in d or "integer" in d or "finite" in d:
        return ("A value in the file is not a valid number.", "Correct the value on the line shown below, then upload again.")
    return ("The file is not in the expected route-problem format.",
            "Upload a TSPLIB CVRP text file (usually ending in .vrp). See 'What a compatible file contains'.")


def show_error(title: str, what: str, todo: str, detail: str | None = None):
    st.error(f"**{title}**  \n{what}  \n**What to do:** {todo}", icon=":material/error:")
    if detail:
        st.caption("Technical detail from the file check (shown as plain text):")
        st.code(detail, language=None, wrap_lines=True)


# ----------------------------------------------------------------------------- session reset
ss = st.session_state


def reset_session():
    """Clear everything this browser session holds, including the uploaded file."""
    n = ss.get("upload_nonce", 0) + 1
    ss.clear()
    ss["upload_nonce"] = n          # a new key empties the file uploader


def load_upload(upload):
    """Read a newly uploaded file once per session (in memory). A new file resets this session's results."""
    if upload is None:
        return
    data = upload.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if ss.get("digest") != digest:
        nonce = ss.get("upload_nonce", 0)
        ss.clear()
        ss["upload_nonce"], ss["digest"] = nonce, digest
        try:
            ss["instance"], ss["error"] = parse_vrp(data), None
        except VRPParseError as exc:
            ss["instance"], ss["error"] = None, str(exc)
        ss["saved"] = []


# ----------------------------------------------------------------------------- navigation drawer
with st.sidebar:
    st.html('<div class="md-drawer-headline">Plan delivery routes</div>')
    st.caption("From one depot, with vehicles of limited capacity.")
    st.markdown("##### 1 · Upload a problem file")
    upload = st.file_uploader("Problem file (.vrp)", type=None, key=f"upload_{ss.get('upload_nonce', 0)}",
                              help="A TSPLIB CVRP text file, usually ending in .vrp. Read in memory for this "
                                   "browser session only; never saved.")
    load_upload(upload)
    file_ok = upload is not None and not ss.get("error")
    st.markdown("##### 2 · Solve")
    st.caption(f"Benchmark settings: {BENCH_TL:.0f} s time limit · random seed {BENCH_SEED} · original "
               "capacity · unlimited identical vehicles. Fixed, so results are comparable.")
    run_clicked = st.button("Solve (benchmark)", type="primary", icon=":material/play_arrow:",
                            width="stretch", disabled=not file_ok,
                            help=f"Builds the shortest-distance plan within {BENCH_TL:.0f} seconds.")
    st.markdown("##### 3 · Explore the results")
    st.caption("Use the tabs: Overview, Routes, Scenarios, Method.")
    st.divider()
    with st.container(key="reset"):
        st.button("Reset: clear file and results", icon=":material/restart_alt:", width="stretch",
                  on_click=reset_session,
                  help="Removes the uploaded file, the plan and all saved scenarios from this session.")

# ----------------------------------------------------------------------------- top app bar
with st.container(key="appbar", horizontal=True, vertical_alignment="center", gap="small"):
    with st.container(gap=None):
        st.markdown(f":material/local_shipping: <span class='md-appbar-title'>{esc(APP_NAME)}</span>",
                    unsafe_allow_html=True)
        st.html('<span class="md-appbar-sub">Delivery route planning for capacity-limited vehicles '
                'from one depot</span>')
    chip_slot = st.container(key="modechip", width="content")
    with st.container(key="roadslot"):          # laid over the road at the bottom of the app bar
        road_slot = st.empty()


def show_mode_chip(scenario_mode: bool):
    with chip_slot:
        if scenario_mode:
            st.badge("Scenario mode", icon=":material/science:", color="orange")
        else:
            st.badge("Benchmark mode", icon=":material/verified:", color="violet")


# ----------------------------------------------------------------------------- first-run screen
if upload is None:
    show_mode_chip(False)
    st.html(HERO_IMG)
    st.markdown("#### Get started in three steps")
    steps = [("Upload a .vrp file", "Open the side panel (on a phone, tap » at the top left) and choose a "
                                    "route-problem file."),
             ("Solve", f"Click Solve (benchmark). The tool searches for {BENCH_TL:.0f} seconds and keeps the "
                       "shortest plan it finds."),
             ("Explore the results", "See the summary and map, check each vehicle's route, and test what-if "
                                     "scenarios against the benchmark.")]
    cols = st.columns(3)
    for i, (t, b) in enumerate(steps, start=1):
        with cols[i - 1], st.container(key=f"card_step{i}"):
            st.html(step_card_html(i, t, b))
    c1, c2 = st.columns(2)
    with c1, st.container(key="card_file"):
        st.markdown("###### :material/description: What a compatible file contains")
        st.markdown(
            "A plain-text **TSPLIB CVRP** file (usually `.vrp`) with:\n"
            "- `TYPE : CVRP`, `DIMENSION` (number of locations) and `CAPACITY` (what one vehicle carries)\n"
            "- `EDGE_WEIGHT_TYPE : EUC_2D` (straight-line distances between coordinates)\n"
            "- `NODE_COORD_SECTION`: one line per location, *id x y*\n"
            "- `DEMAND_SECTION`: one line per location, *id demand* (the depot's demand is 0)\n"
            "- `DEPOT_SECTION`: the depot's id, then `-1`")
    with c2, st.container(key="card_privacy"):
        st.markdown("###### :material/lock: Privacy")
        st.markdown(
            "- Your file is sent to the server running this app and **read in memory for your browser "
            "session only**. It is not saved to disk, not shared with other users and not used for anything else.\n"
            "- **Reset** in the side panel, or closing the tab, clears the file and all results.\n"
            "- The page loads the Roboto font from Google Fonts; no file data is sent with that request.")
    st.stop()

if ss.get("error"):
    show_mode_chip(False)
    what, todo = explain_parse_error(ss["error"])
    show_error("This file could not be read", what, todo, detail=ss["error"])
    st.caption("Nothing from this file was kept. Choose another file in the side panel, or press Reset.")
    st.stop()

inst = ss["instance"]

if run_clicked:
    try:
        sol = run_with_progress(lambda: solve(inst), BENCH_TL, "Solving (benchmark)", road=road_slot)
        rep = validate_solution(inst, sol.routes, sol.total_distance)
        sol.feasible = rep.feasible
        ss["bench"] = (sol, rep)
    except Exception as exc:
        show_error("The solve did not finish", "Something went wrong while planning the routes.",
                   "Press Solve again. If it keeps failing, press Reset and upload the file again.",
                   detail=f"{type(exc).__name__}: {exc}")

bench = ss.get("bench")

st.html(facts_html([("Problem", inst.name), ("File", upload.name), ("Customers", f"{inst.n_customers:,}"),
                    ("Vehicle capacity", f"{inst.capacity:,}"), ("Total demand", f"{inst.total_demand:,}"),
                    ("Fewest vehicles possible", f"{inst.min_vehicles_lb:,}")]))
st.caption("Distances are in the coordinate units of the file. The file does not state a physical unit "
           "(such as km), so read them as map units.")

TAB_NAMES = [":material/dashboard: Overview", ":material/route: Routes", ":material/science: Scenarios",
             ":material/menu_book: Method"]
try:
    # Keep the open tab when an input (e.g. a cost assumption) reruns the page (Streamlit >= 1.68).
    tab_over, tab_routes, tab_scen, tab_method = st.tabs(TAB_NAMES, key="main_tabs", on_change="rerun")
except TypeError:  # older Streamlit without stateful tabs
    tab_over, tab_routes, tab_scen, tab_method = st.tabs(TAB_NAMES)
show_mode_chip(bool(getattr(tab_scen, "open", False)))

NO_PLAN = "No plan yet. Click **Solve (benchmark)** in the side panel (on a phone, tap » first)."

# ----------------------------------------------------------------------------- Overview
with tab_over:
    if bench is None:
        st.info(NO_PLAN + " Below are the depot and the customers' stops.", icon=":material/info:")
        show_chart(customers_map(inst), key="map_customers")
    else:
        sol, rep = bench
        k = kpis(inst, sol, rep)
        if rep.feasible:
            st.success(f"**{k['vehicles']} vehicles** serve all {inst.n_customers:,} customers with a total "
                       f"distance of **{fmt_int(k['distance'])} map units**. The fewest vehicles that could carry "
                       f"this demand is {inst.min_vehicles_lb}; on average the vehicles are **{k['util']:.0f}% "
                       "full**, and the plan passed every feasibility check.", icon=":material/check_circle:")
        else:
            st.error("**The plan did not pass the feasibility check**, so it must not be used: " +
                     "; ".join(v.message for v in rep.violations[:3]), icon=":material/error:")
        fs = util_status(inst.total_demand, k["vehicles"] * inst.capacity) if k["vehicles"] else None
        c = st.columns(3) + st.columns(2)          # two rows: readable on laptops and phones
        with c[0], st.container(key="kpi_distance"):
            st.metric(":material/route: Total distance", f"{fmt_int(k['distance'])}",
                      help="All route lengths added up, trips to and from the depot included, in the file's "
                           "coordinate units (map units).")
            st.caption("map units")
        with c[1], st.container(key="kpi_vehicles"):
            st.metric(":material/local_shipping: Vehicles used", f"{k['vehicles']}",
                      help=f"One vehicle per route. At least {inst.min_vehicles_lb} are needed for the total demand.")
            st.caption(f"lower bound {inst.min_vehicles_lb}")
        with c[2], st.container(key="kpi_fill_ok" if fs and fs["kind"] == "ok" else "kpi_fill_warn"):
            st.metric(":material/inventory_2: Average utilization", fmt_pct(k["util"]),
                      help="Total load ÷ total capacity of the vehicles used. Green 50–95%, amber above 95% "
                           "(near full) or below 50% (under-used).")
            st.caption(f"{fs['sym']} {fs['label'].lower()}" if fs else "")
        with c[3], st.container(key="kpi_feas_ok" if rep.feasible else "kpi_feas_bad"):
            st.metric((":material/verified: Feasibility" if rep.feasible else ":material/error: Feasibility"),
                      "✓ Feasible" if rep.feasible else "✗ Not feasible",
                      help="Independent check: every customer served once, no vehicle over capacity, "
                           "all routes start and end at the depot.")
            st.caption("passed every check" if rep.feasible else "do not use this plan")
        with c[4], st.container(key="kpi_time"):
            st.metric(":material/timer: Run time", f"{sol.elapsed_time:,.1f} s",
                      help=f"Limit {BENCH_TL:.0f} s. The best plan was found after {sol.time_to_best:,.1f} s.")
            st.caption(f"best plan found at {sol.time_to_best:,.1f} s")

        st.markdown("###### :material/local_shipping: Fleet")
        loads = [(i, chk.load, chk.customers) for i, chk in enumerate(rep.routes, start=1)]
        fleet_labels = ["None (show all routes)"] + [
            f"Vehicle {v}: {stops_text(st_)}, load {ld:,} of {inst.capacity:,} ({100 * ld / inst.capacity:.0f}%)"
            for v, ld, st_ in loads]
        fpick = st.selectbox("Select a vehicle to highlight its route on the map", fleet_labels, key="fleet_pick")
        fhl = None if fpick == fleet_labels[0] else fleet_labels.index(fpick)
        st.html(fleet_strip_html(loads, inst.capacity, fhl))
        st.caption("Each truck is one vehicle; its bar is the load as a share of capacity. "
                   "✓ green = healthy, ▲ amber = near full (over 95%), ▼ amber = under-used (under 50%), "
                   "✗ red = over capacity.")
        st.markdown("###### :material/map: Map of all routes")
        st.html(route_key_html(len(sol.routes), highlight=fhl))
        show_chart(route_map(inst, sol.routes, highlight=fhl), key="map_overview")
        st.caption("Arrows show the driving direction. Hover over a stop to see its vehicle and load. "
                   "The Routes tab has a dispatch card for every vehicle and can play a route.")
        with st.expander("Glossary", icon=":material/menu_book:"):
            st.markdown(
                "- **Capacity utilization (fill):** how much of a vehicle's capacity its deliveries use. "
                "100% means the vehicle is full.\n"
                f"- **Lower bound:** the fewest vehicles that could carry the total demand "
                f"(total demand ÷ capacity, rounded up); here {inst.min_vehicles_lb}. A plan cannot use fewer.\n"
                "- **Feasibility:** a plan is feasible when every customer is served exactly once, no vehicle "
                "carries more than its capacity, and every route starts and ends at the depot.\n"
                f"- **Benchmark mode:** the fixed standard run ({BENCH_TL:.0f} s, seed {BENCH_SEED}, original data, "
                "unlimited identical vehicles), so results can be compared fairly. Scenarios are separate.")

# ----------------------------------------------------------------------------- Routes
with tab_routes:
    if bench is None:
        st.info(NO_PLAN, icon=":material/info:")
    else:
        sol, rep = bench
        df = route_rows(inst, sol, rep)
        labels = ["All routes (none highlighted)"] + [
            f"Vehicle {v}: {stops_text(s)}, {u:.0f}% full"
            for v, s, u in zip(df["Vehicle"], df["Stops"], df["Utilization %"])]
        pick = st.selectbox("Choose a vehicle to highlight its route on the map and list its stops", labels,
                            key="route_pick")
        hl = None if pick == labels[0] else labels.index(pick)
        st.html(route_key_html(len(sol.routes), highlight=hl))
        show_chart(route_map(inst, sol.routes, highlight=hl, play=hl is not None), key="map_routes")
        if hl is not None:
            r = sol.routes[hl - 1]
            stops = r[1:-1]
            load = 0
            seq = []
            for n_, node in enumerate(stops, start=1):
                load += inst.demands[node]
                seq.append({"Stop": n_, "Customer node": node, "Load delivered here": inst.demands[node],
                            "Load delivered so far": load})
            chk = rep.routes[hl - 1]
            st.markdown(f"###### Stop order for vehicle {hl}")
            st.caption(f"Press ▶ Play route on the map to watch the truck drive it. Starts and ends at the depot "
                       f"(node {inst.depot}). {stops_text(len(stops))}, load {chk.load:,} of {inst.capacity:,}, "
                       f"distance {chk.distance:,} map units.")
            st.dataframe(pd.DataFrame(seq), hide_index=True, width="stretch", height=min(38 + 35 * len(seq), 360))

        n_full = int(df["Flag"].str.contains("Near full").sum())
        n_low = int(df["Flag"].str.contains("Under-used").sum())
        st.markdown("###### :material/assignment: Dispatch cards")
        st.caption(f"{len(df)} routes · {n_full} near full (▲ over 95%) · {n_low} under-used (▼ under 50%). "
                   "Distances are in map units.")
        for i, (r, chk) in enumerate(zip(sol.routes, rep.routes), start=1):
            if (i - 1) % 3 == 0:            # one row of three cards at a time, so phones list 1, 2, 3 ...
                cols = st.columns(3)
            with cols[(i - 1) % 3], st.container(key=f"dispatch_{i}"):
                st.html(dispatch_card_html(i, chk.customers, chk.load, inst.capacity, chk.distance, inst.depot))
                with st.expander(f"Stop sequence ({stops_text(chk.customers)})", icon=":material/format_list_numbered:"):
                    st.text("Depot → " + " → ".join(f"{k}. node {n}" for k, n in enumerate(r[1:-1], start=1))
                            + " → Depot")

        with st.expander("Table view of all routes (sortable)", icon=":material/table:"):
            def shade(row):
                stt = row["Flag"]
                colr = (f"background-color: {M3['error_container']}" if stt.startswith("✗") else
                        f"background-color: {M3['tertiary_container']}" if stt.startswith(("▲", "▼")) else
                        "background-color: #DCF5C8")
                return [colr if c == "Flag" else "" for c in row.index]

            st.dataframe(
                df.style.apply(shade, axis=1).format({"Distance": "{:,}", "Load": "{:,}", "Capacity": "{:,}"}),
                hide_index=True, width="stretch",
                column_config={
                    "Utilization %": st.column_config.ProgressColumn("Utilization", min_value=0, max_value=100,
                                                                     format="%.1f%%", help="Load ÷ capacity"),
                    "Distance": st.column_config.NumberColumn("Distance (map units)"),
                    "Flag": st.column_config.TextColumn("Load status",
                                                        help="✓ healthy · ▲ over 95% full · ▼ under 50% full · "
                                                             "✗ over capacity"),
                    "Visit sequence": st.column_config.TextColumn("Route (node IDs, depot first and last)",
                                                                  width="large"),
                })
        st.download_button("Download route list (CSV, one row per vehicle)", df.to_csv(index=False).encode(),
                           file_name=f"{inst.name}_benchmark_routes.csv", mime="text/csv",
                           icon=":material/download:")

# ----------------------------------------------------------------------------- Scenarios
PRESETS = {
    "smaller": ("Smaller vehicles", -10.0, 0.0, False),
    "peak": ("Demand peak", 0.0, 10.0, False),
    "fleet": ("Fleet cap", 0.0, 0.0, True),
    "clear": (None, 0.0, 0.0, False),
}


def apply_preset(which: str, lb: int):
    """Fill the scenario inputs (runs before the page is redrawn). It does not run anything."""
    name, cap, dem, use_fleet = PRESETS[which]
    n = len(ss.get("saved", [])) + 1
    ss["sc_name"] = f"{name} ({n})" if name else f"Scenario {n}"
    ss["sc_cap"], ss["sc_dem"], ss["sc_usefleet"] = cap, dem, use_fleet
    ss["sc_fleet"] = int(lb)


def save_last():
    ss["saved"].append(ss["last"])
    ss["last"] = None
    ss["sc_name"] = f"Scenario {len(ss['saved']) + 1}"


def fmt_delta_pct(v):
    if v is None or pd.isna(v):
        return "—"
    return "● 0.0%" if v == 0 else ("▼ " if v < 0 else "▲ ") + fmt_pct(v, True)


def fmt_delta_int(v):
    if v is None or pd.isna(v):
        return "—"
    return "● 0" if v == 0 else ("▼ " if v < 0 else "▲ ") + f"{int(v):+d}"


with tab_scen:
    st.warning("**Scenario results are solver estimates, not guarantees.** They are labelled as scenarios and "
               "kept separate from the benchmark plan.", icon=":material/science:")
    st.markdown("###### Cost assumptions")
    cc = st.columns(2)
    fixed = cc[0].number_input("Fixed cost per vehicle used", min_value=0.0, value=float(ss.get("fixed", 0.0)),
                               step=10.0, help="Your assumption, e.g. the daily cost of one vehicle and driver.")
    perd = cc[1].number_input("Cost per map unit of distance", min_value=0.0, value=float(ss.get("perd", 1.0)),
                              step=0.1, help="Your assumption, e.g. fuel and wear per map unit.")
    ss["fixed"], ss["perd"] = fixed, perd
    cm = CostModel(fixed, perd)
    st.caption("Costs only re-price a plan; routes are still optimised for distance.")

    st.markdown("###### New scenario")
    st.caption("Start from a preset (it only fills in the inputs), adjust if needed, then click Run scenario.")
    lb = int(inst.min_vehicles_lb)
    with st.container(key="presets", horizontal=True, gap="small"):
        st.button("Smaller vehicles (−10% capacity)", icon=":material/local_shipping:",
                  on_click=apply_preset, args=("smaller", lb))
        st.button("Demand peak (+10% demand)", icon=":material/trending_up:", on_click=apply_preset, args=("peak", lb))
        st.button(f"Fleet cap ({lb} vehicles, the minimum)", icon=":material/garage:",
                  on_click=apply_preset, args=("fleet", lb))
        st.button("Clear inputs", icon=":material/backspace:", on_click=apply_preset, args=("clear", lb))
    ss.setdefault("sc_name", f"Scenario {len(ss.get('saved', [])) + 1}")
    ss.setdefault("sc_cap", 0.0)
    ss.setdefault("sc_dem", 0.0)
    ss.setdefault("sc_usefleet", False)
    ss.setdefault("sc_fleet", lb)
    with st.form("scenario_form"):
        f = st.columns(4)
        name = f[0].text_input("Name", key="sc_name")
        cap_pct = f[1].number_input("Vehicle capacity change (%)", step=5.0, key="sc_cap",
                                    help="−10 means vehicles carry 10% less. New capacity is rounded down.")
        dem_pct = f[2].number_input("Demand change, all customers (%)", step=5.0, key="sc_dem",
                                    help="+10 means every customer orders 10% more (rounded to whole units).")
        use_fleet = f[3].checkbox("Limit fleet size", key="sc_usefleet")
        fleet = f[3].number_input("Maximum vehicles", min_value=0, step=1, key="sc_fleet")
        tl = st.slider("Time limit for this scenario (s)", 5, 30, 30, step=5, key="sc_tl",
                       help="Up to 30 s, the project's limit for any optimization run.")
        go_run = st.form_submit_button("Run scenario", type="primary", icon=":material/play_arrow:")

    if go_run:
        spec = ScenarioSpec(name or "Scenario", cap_pct, dem_pct, int(fleet) if use_fleet else None)
        pc = precheck(inst, spec)
        if pc["status"] == "invalid":
            show_error("These scenario inputs cannot be used", " ".join(pc["messages"]),
                       "Change the input named above (for example a capacity change above −100%) and run again.")
            ss["last"] = None
        elif pc["status"] == "proven_infeasible":
            show_error("No plan can exist under these conditions (proven infeasible)", " ".join(pc["messages"]),
                       "Allow more vehicles, more capacity or less demand, then run again.")
            ss["last"] = {"spec": spec, "status": "proven_infeasible", "messages": pc["messages"]}
        else:
            try:
                res = run_with_progress(lambda: run_scenario(inst, spec, time_limit=tl), tl,
                                        f"Running scenario '{spec.name}'")
                ss["last"] = {"spec": spec, "status": res.status, "messages": res.messages, "res": res}
            except Exception as exc:
                show_error("The scenario run did not finish", "Something went wrong while planning the routes.",
                           "Run the scenario again. If it keeps failing, press Reset.",
                           detail=f"{type(exc).__name__}: {exc}")

    last = ss.get("last")
    if last:
        spec = last["spec"]
        if last["status"] == "feasible":
            res = last["res"]
            k = kpis(res.instance, res.solution, res.report, cm)
            st.success(f"**Scenario estimate · {md_escape(spec.name)}** ({spec.describe()}): feasible plan with "
                       f"**{k['vehicles']} vehicles**, distance **{fmt_int(k['distance'])} map units**, average "
                       f"fill **{k['util']:.0f}%**, run time {res.solution.elapsed_time:,.1f} s.",
                       icon=":material/check_circle:")
        elif last["status"] == "not_found":
            st.warning(f"**{md_escape(spec.name)}:** " + " ".join(last["messages"]) +
                       " This is not proof that no plan exists; try a longer time limit (up to 30 s) or looser "
                       "conditions.", icon=":material/help:")
        st.button("Save this scenario for comparison", icon=":material/bookmark_add:", on_click=save_last)

    st.markdown("###### Compare with the benchmark")
    saved = ss.get("saved", [])
    if bench is None:
        st.info("Solve the benchmark first (side panel) to compare scenarios against it.", icon=":material/info:")
    elif not saved:
        st.info("No saved scenarios yet. Run a scenario, then click **Save this scenario for comparison**.",
                icon=":material/info:")
    else:
        bsol, brep = bench
        bk = kpis(inst, bsol, brep, cm)
        rows = [{"Name": "Benchmark (baseline)", "Type": "Benchmark", "Conditions": "original data",
                 "Status": "✓ Feasible" if brep.feasible else "✗ Infeasible", "Distance": bk["distance"],
                 "Vehicles": bk["vehicles"], "Avg fill %": bk["util"], "Cost": bk["cost"],
                 "Δ Distance %": 0.0, "Δ Vehicles": 0, "Δ Cost %": 0.0}]
        for s in saved:
            sp = s["spec"]
            row = {"Name": sp.name, "Type": "Scenario (estimate)", "Conditions": sp.describe()}
            if s["status"] == "feasible":
                r = s["res"]
                k = kpis(r.instance, r.solution, r.report, cm)
                row.update({"Status": "✓ Feasible", "Distance": k["distance"], "Vehicles": k["vehicles"],
                            "Avg fill %": k["util"], "Cost": k["cost"],
                            "Δ Distance %": 100 * (k["distance"] - bk["distance"]) / bk["distance"],
                            "Δ Vehicles": k["vehicles"] - bk["vehicles"],
                            "Δ Cost %": 100 * (k["cost"] - bk["cost"]) / bk["cost"] if bk["cost"] else None})
            else:
                row.update({"Status": "✗ Proven infeasible" if s["status"] == "proven_infeasible"
                            else "? Not found in time limit"})
            rows.append(row)
        cmp = pd.DataFrame(rows)

        def color_delta(v):
            if v is None or pd.isna(v) or v == 0:
                return ""
            return (f"color: {M3['success']}; font-weight: 600" if v < 0
                    else f"color: {M3['error']}; font-weight: 600")

        st.dataframe(
            cmp.style.map(color_delta, subset=["Δ Distance %", "Δ Vehicles", "Δ Cost %"]).format(
                {"Distance": lambda v: fmt_int(v) if pd.notna(v) else "—",
                 "Vehicles": lambda v: fmt_int(v) if pd.notna(v) else "—",
                 "Avg fill %": lambda v: fmt_pct(v) if pd.notna(v) else "—",
                 "Cost": lambda v: f"{v:,.0f}" if pd.notna(v) else "—",
                 "Δ Distance %": fmt_delta_pct, "Δ Vehicles": fmt_delta_int, "Δ Cost %": fmt_delta_pct}),
            hide_index=True, width="stretch",
            column_order=["Name", "Status", "Distance", "Δ Distance %", "Vehicles", "Δ Vehicles", "Cost",
                          "Δ Cost %", "Avg fill %", "Type", "Conditions"],
            column_config={"Distance": st.column_config.Column("Distance (map units)"),
                           "Avg fill %": st.column_config.Column("Average utilization")})
        st.caption("Changes versus the benchmark: ▼ green = lower, ▲ red = higher, ● = no change. Costs use the "
                   "assumptions above. All scenario figures are solver estimates, not guarantees.")

        feas = cmp[(cmp["Type"] != "Benchmark") & (cmp["Status"] == "✓ Feasible")]
        if len(feas):
            fig = go.Figure()
            for col, colr in [("Δ Distance %", M3["primary"]), ("Δ Cost %", M3["tertiary"])]:
                fig.add_trace(go.Bar(name=col.replace("Δ ", "Change in ").replace(" %", " (%)"),
                                     x=feas["Name"].map(esc), y=feas[col], marker_color=colr))
            fig.add_trace(go.Bar(name="Change in vehicles (%)", x=feas["Name"].map(esc),
                                 y=100 * feas["Δ Vehicles"] / bk["vehicles"], marker_color=M3["secondary"]))
            fig.update_layout(barmode="group", height=360, yaxis_title="Change vs benchmark (%)",
                              margin=dict(l=10, r=10, t=40, b=10),
                              title="Change vs benchmark (estimates)",
                              legend=dict(orientation="h", x=0, y=-0.15, yanchor="top"))
            fig.add_hline(y=0, line_color=M3["on_surface_variant"])
            show_chart(fig, key="chart_compare")

        st.markdown("###### View a plan on the map")
        options = ["Benchmark (baseline)"] + [s["spec"].name for s in saved if s["status"] == "feasible"]
        view = st.selectbox("Plan", options, key="view_plan")
        if view == "Benchmark (baseline)":
            st.html(route_key_html(len(bsol.routes)))
            show_chart(route_map(inst, bsol.routes, title="Benchmark plan", height=520), key="map_scen_bench")
        else:
            s = next(s for s in saved if s["status"] == "feasible" and s["spec"].name == view)
            r = s["res"]
            st.html(route_key_html(len(r.solution.routes)))
            show_chart(route_map(r.instance, r.solution.routes,
                                 title=f"Scenario estimate: {esc(view)} ({esc(s['spec'].describe())})", height=520),
                       key="map_scen")
        cdl, cclr = st.columns(2)
        cdl.download_button("Download comparison table (CSV)", cmp.to_csv(index=False).encode(),
                            file_name=f"{inst.name}_scenario_comparison.csv", mime="text/csv",
                            icon=":material/download:")
        if cclr.button("Clear saved scenarios", icon=":material/delete:"):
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
- **Units:** distances are in the coordinate units of the uploaded file. TSPLIB files do not state a physical
  unit, so the app calls them map units.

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
- Solver version 3.0: the search stops 10 milliseconds before the limit, so the reported run time never exceeds it,
  and each search step is cheaper than in version 2.0, so about 40% more steps fit into the same time.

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

#### Limits and privacy
- Scenario and benchmark results are solver estimates, not guaranteed optima.
- Uploaded files are kept in memory for your browser session only and are not stored. **Reset** clears them.
""")
