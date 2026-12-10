"""CVRP data foundation: parsing, EUC_2D distances, independent validation, solution container."""
from .parser import CVRPInstance, VRPParseError, parse_vrp
from .distance import distance_matrix, euc2d, route_distance, total_distance
from .validator import ValidationReport, Violation, validate_solution
from .solution import Solution
from .solver import ALL_MOVES, DEFAULT_SETTINGS, solve
from .scenario import CostModel, ScenarioResult, ScenarioSpec, apply_scenario, precheck, run_scenario

__all__ = [
    "CVRPInstance", "VRPParseError", "parse_vrp",
    "distance_matrix", "euc2d", "route_distance", "total_distance",
    "ValidationReport", "Violation", "validate_solution",
    "Solution",
    "solve", "DEFAULT_SETTINGS", "ALL_MOVES",
    "ScenarioSpec", "CostModel", "ScenarioResult", "apply_scenario", "precheck", "run_scenario",
]
