"""Independent solution validator.

Deliberately self-contained: it does not import the distance module or any
solver code. It recomputes every edge distance, route load and the total from
the parsed input data only, so a bug in solver-side bookkeeping cannot hide
itself here.

Routes are full node-ID sequences that must start and end at the depot,
e.g. ``[1, 17, 4, 1]``. A route ``[depot, depot]`` is empty and is ignored
(not counted as a vehicle).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

from .parser import CVRPInstance

__all__ = ["Violation", "RouteCheck", "ValidationReport", "validate_solution"]


@dataclass(frozen=True)
class Violation:
    code: str                     # e.g. MISSING_CUSTOMER, DUPLICATE_VISIT, OVER_CAPACITY
    message: str
    route: Optional[int] = None   # 1-based route number, if route-specific


@dataclass(frozen=True)
class RouteCheck:
    route: int                    # 1-based
    customers: int
    load: int
    capacity: int
    distance: Optional[int]       # None if it contains unknown node IDs

    @property
    def utilization(self) -> float:
        return self.load / self.capacity


@dataclass
class ValidationReport:
    feasible: bool
    violations: List[Violation] = field(default_factory=list)
    recomputed_total: Optional[int] = None
    reported_total: Any = None
    vehicles_used: int = 0
    routes: List[RouteCheck] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "PASS" if self.feasible else "FAIL"

    def codes(self) -> set:
        return {v.code for v in self.violations}

    def summary(self) -> str:
        lines = [f"{self.status}: {len(self.violations)} violation(s); "
                 f"recomputed total = {self.recomputed_total}, reported total = {self.reported_total}, "
                 f"vehicles used = {self.vehicles_used}"]
        for v in self.violations:
            where = f" [route {v.route}]" if v.route is not None else ""
            lines.append(f"  - {v.code}{where}: {v.message}")
        return "\n".join(lines)


def _edge(a, b) -> int:
    return int(math.floor(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) + 0.5))


def _is_int(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    # accept numpy integers without importing numpy
    return type(x).__name__.startswith(("int", "uint")) and hasattr(x, "__index__")


def validate_solution(instance: CVRPInstance,
                      routes: Sequence[Sequence[Any]],
                      reported_total: Any,
                      max_vehicles: Optional[int] = None) -> ValidationReport:
    """Check a solution against ``instance``. ``max_vehicles`` (scenarios only) adds a
    fleet-size check; for the benchmark it is None (unlimited fleet)."""
    depot = instance.depot
    coords = instance.coords
    demands = instance.demands
    cap = instance.capacity
    customers = [i for i in instance.node_ids if i != depot]

    rep = ValidationReport(feasible=False, reported_total=reported_total)
    V = rep.violations
    visits: Counter = Counter()
    total: Optional[int] = 0

    if routes is None or isinstance(routes, (str, bytes)):
        V.append(Violation("BAD_FORMAT", "Routes must be a list of node-ID sequences."))
        return rep

    for r_no, route in enumerate(routes, start=1):
        try:
            seq = list(route)
        except TypeError:
            V.append(Violation("BAD_FORMAT", "Route is not a sequence.", r_no))
            total = None
            continue

        bad_type = [x for x in seq if not _is_int(x)]
        if bad_type:
            V.append(Violation("BAD_NODE_ID", f"Non-integer node ID(s): {bad_type[:5]}.", r_no))
            total = None
            continue
        seq = [int(x) for x in seq]

        # Interior = sequence without a leading/trailing depot. If an endpoint is wrong we
        # still inspect the interior, so every problem in the route is reported.
        inner = list(seq)
        starts_ok = bool(inner) and inner[0] == depot
        if starts_ok:
            inner = inner[1:]
        ends_ok = bool(inner) and inner[-1] == depot
        if ends_ok:
            inner = inner[:-1]
        if not (starts_ok and ends_ok):
            V.append(Violation("DEPOT_ENDPOINTS",
                               f"Route must start and end at depot {depot}; "
                               f"got start={seq[0] if seq else None}, end={seq[-1] if seq else None}.", r_no))

        unknown = [x for x in inner if x not in coords]
        if unknown:
            V.append(Violation("UNKNOWN_NODE_ID", f"Node ID(s) not in the instance: {unknown[:5]}.", r_no))
        if depot in inner:
            V.append(Violation("DEPOT_AS_CUSTOMER",
                               f"Depot {depot} appears inside the route {inner.count(depot)} time(s).", r_no))

        real = [x for x in inner if x in coords and x != depot]
        visits.update(real)
        load = sum(demands[x] for x in real)

        if unknown:
            dist = None
            total = None
        else:
            path = [depot, *inner, depot]
            dist = sum(_edge(coords[a], coords[b]) for a, b in zip(path, path[1:])) if inner else 0
            if total is not None:
                total += dist

        if load > cap:
            V.append(Violation("OVER_CAPACITY", f"Load {load} exceeds capacity {cap}.", r_no))

        if inner:
            rep.vehicles_used += 1
            rep.routes.append(RouteCheck(route=r_no, customers=len(real), load=load,
                                         capacity=cap, distance=dist))

    missing = [c for c in customers if visits[c] == 0]
    if missing:
        V.append(Violation("MISSING_CUSTOMER",
                           f"{len(missing)} customer(s) not visited, e.g. {missing[:10]}."))
    dups = sorted(c for c, k in visits.items() if k > 1)
    if dups:
        V.append(Violation("DUPLICATE_VISIT",
                           f"{len(dups)} customer(s) visited more than once, e.g. "
                           + ", ".join(f"{c} x{visits[c]}" for c in dups[:10]) + "."))

    if max_vehicles is not None and rep.vehicles_used > max_vehicles:
        V.append(Violation("FLEET_LIMIT",
                           f"{rep.vehicles_used} vehicles used; the fleet limit is {max_vehicles}."))

    rep.recomputed_total = total
    if total is None:
        V.append(Violation("TOTAL_NOT_COMPUTABLE",
                           "Total distance cannot be recomputed because of invalid routes."))
    elif not (_is_int(reported_total) or (isinstance(reported_total, float) and reported_total.is_integer())):
        V.append(Violation("TOTAL_MISMATCH",
                           f"Reported total {reported_total!r} is not an integer; recomputed {total}."))
    elif int(reported_total) != total:
        V.append(Violation("TOTAL_MISMATCH",
                           f"Reported total {reported_total} != recomputed total {total}."))

    rep.feasible = not V
    return rep
