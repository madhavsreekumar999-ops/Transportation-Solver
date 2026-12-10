"""CVRP data foundation: parsing, EUC_2D distances, independent validation, solution container."""
from .parser import CVRPInstance, VRPParseError, parse_vrp
from .distance import distance_matrix, euc2d, route_distance, total_distance
from .validator import ValidationReport, Violation, validate_solution
from .solution import Solution

__all__ = [
    "CVRPInstance", "VRPParseError", "parse_vrp",
    "distance_matrix", "euc2d", "route_distance", "total_distance",
    "ValidationReport", "Violation", "validate_solution",
    "Solution",
]
