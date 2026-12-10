"""Scenario analysis: modified operating conditions, kept separate from the benchmark.

Scenario types (group decision):
  * vehicle capacity change, in percent (up or down)
  * maximum fleet size
  * uniform demand change, in percent
  * a simple cost model (fixed cost per vehicle used + cost per distance unit);
    the cost values are user assumptions and only re-price a solution, they do
    not change how routes are optimised (the solver minimises distance).

Rounding rules (documented assumptions):
  * new capacity = floor(capacity * (1 + pct/100))
  * new demand   = floor(demand * (1 + pct/100) + 0.5) for positive demands, at least 1;
                   zero demands stay zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

import numpy as np

from .parser import CVRPInstance
from .solution import Solution
from .solver import DEFAULT_SETTINGS, solve
from .validator import ValidationReport, validate_solution

__all__ = ["ScenarioSpec", "CostModel", "apply_scenario", "precheck", "run_scenario", "ScenarioResult"]


@dataclass(frozen=True)
class ScenarioSpec:
    name: str = "Scenario"
    capacity_pct: float = 0.0           # e.g. -10 = 10 % smaller vehicles
    demand_pct: float = 0.0             # e.g. +5 = every customer orders 5 % more
    max_vehicles: Optional[int] = None  # None = unlimited fleet

    def describe(self) -> str:
        parts = []
        if self.capacity_pct:
            parts.append(f"capacity {self.capacity_pct:+g}%")
        if self.demand_pct:
            parts.append(f"demand {self.demand_pct:+g}%")
        if self.max_vehicles is not None:
            parts.append(f"fleet ≤ {self.max_vehicles}")
        return ", ".join(parts) or "no operating change"

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "capacity_pct": self.capacity_pct, "demand_pct": self.demand_pct,
                "max_vehicles": self.max_vehicles}


@dataclass(frozen=True)
class CostModel:
    """User assumptions. cost = fixed_per_vehicle * vehicles + per_distance * distance."""
    fixed_per_vehicle: float = 0.0
    per_distance: float = 1.0

    def cost(self, vehicles: int, distance: int) -> float:
        return self.fixed_per_vehicle * vehicles + self.per_distance * distance


def apply_scenario(instance: CVRPInstance, spec: ScenarioSpec) -> CVRPInstance:
    """Return a modified copy of the instance (the original is never changed)."""
    cap = math.floor(instance.capacity * (1.0 + spec.capacity_pct / 100.0))
    f = 1.0 + spec.demand_pct / 100.0
    demands = {}
    for i, dem in instance.demands.items():
        if i == instance.depot or dem == 0:
            demands[i] = 0
        else:
            demands[i] = max(1, int(math.floor(dem * f + 0.5)))
    arr = np.array([demands[i] for i in instance.node_ids], dtype=np.int64)
    arr.setflags(write=False)
    return replace(instance, capacity=cap, demands=demands, demand_array=arr,
                   name=f"{instance.name} [scenario: {spec.describe()}]")


def precheck(instance: CVRPInstance, spec: ScenarioSpec) -> Dict[str, Any]:
    """Quick checks before solving.

    status: "invalid" (inputs make no sense), "proven_infeasible" (no solution can exist),
    or "ok" (a solution may exist; the search can still fail to find one, which is NOT
    proof of infeasibility).
    """
    msgs: List[str] = []
    if spec.capacity_pct <= -100:
        return {"status": "invalid", "messages": ["Capacity change must be above −100% (capacity cannot be zero)."]}
    if spec.demand_pct <= -100:
        return {"status": "invalid", "messages": ["Demand change must be above −100%."]}
    if spec.max_vehicles is not None and int(spec.max_vehicles) < 1:
        return {"status": "invalid", "messages": ["The fleet must have at least one vehicle."]}
    mod = apply_scenario(instance, spec)
    if mod.capacity <= 0:
        return {"status": "invalid", "messages": [f"The changed capacity is {mod.capacity}; it must be positive."]}
    total = mod.total_demand
    lb = -(-total // mod.capacity)
    worst = max(mod.customers, key=lambda c: mod.demands[c])
    if mod.demands[worst] > mod.capacity:
        msgs.append(f"Customer {worst} needs {mod.demands[worst]} units but a vehicle carries only "
                    f"{mod.capacity}; deliveries cannot be split, so no plan can serve this customer.")
    if spec.max_vehicles is not None and total > spec.max_vehicles * mod.capacity:
        msgs.append(f"Total demand {total:,} exceeds the fleet's total capacity "
                    f"{spec.max_vehicles} × {mod.capacity:,} = {spec.max_vehicles * mod.capacity:,}; "
                    f"at least {lb} vehicles are needed.")
    status = "proven_infeasible" if msgs else "ok"
    return {"status": status, "messages": msgs, "capacity": mod.capacity, "total_demand": total,
            "vehicle_lower_bound": lb}


@dataclass
class ScenarioResult:
    spec: ScenarioSpec
    status: str                       # invalid | proven_infeasible | feasible | not_found
    messages: List[str] = field(default_factory=list)
    instance: Optional[CVRPInstance] = None
    solution: Optional[Solution] = None
    report: Optional[ValidationReport] = None


def run_scenario(instance: CVRPInstance, spec: ScenarioSpec,
                 time_limit: float = DEFAULT_SETTINGS["time_limit"],
                 seed: int = DEFAULT_SETTINGS["seed"]) -> ScenarioResult:
    pc = precheck(instance, spec)
    if pc["status"] != "ok":
        return ScenarioResult(spec, pc["status"], pc["messages"])
    mod = apply_scenario(instance, spec)
    sol = solve(mod, time_limit=time_limit, seed=seed, max_vehicles=spec.max_vehicles,
                scenario=spec.as_dict())
    rep = validate_solution(mod, sol.routes, sol.total_distance, max_vehicles=spec.max_vehicles)
    sol.feasible = rep.feasible
    if rep.feasible:
        return ScenarioResult(spec, "feasible", [], mod, sol, rep)
    msg = ("No feasible plan was found within the time limit. This is not proof that none exists; "
           "a longer run or different settings might find one.")
    return ScenarioResult(spec, "not_found", [msg], mod, sol, rep)
