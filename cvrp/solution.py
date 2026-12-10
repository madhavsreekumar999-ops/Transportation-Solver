"""Solution container shared by the solver, the app and the command line."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["Solution"]


@dataclass
class Solution:
    """A routing plan plus the evidence needed to report on it.

    ``routes`` are full node-ID sequences starting and ending at the depot,
    e.g. ``[[1, 5, 9, 1], [1, 3, 1]]`` (IDs exactly as in the input file).
    Times are seconds measured with a monotonic clock from the start of
    optimization (distance-matrix construction included).
    """
    instance_name: str
    routes: List[List[int]]
    total_distance: int
    elapsed_time: float                       # actual elapsed optimization time (s)
    time_to_best: Optional[float]             # when the best feasible solution was found (s)
    settings: Dict[str, Any] = field(default_factory=dict)  # seed, time limit, capacity, mode, ...
    history: List[Tuple[float, int]] = field(default_factory=list)  # (time s, objective) improvements
    feasible: Optional[bool] = None           # set from the independent validator, not by the solver
    stats: Dict[str, Any] = field(default_factory=dict)  # solver diagnostics (construction objective, move counts, ...)

    @property
    def vehicles_used(self) -> int:
        return sum(1 for r in self.routes if len(r) > 2)

    def customer_routes(self) -> List[List[int]]:
        """Routes without the depot endpoints."""
        return [list(r[1:-1]) for r in self.routes if len(r) > 2]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["vehicles_used"] = self.vehicles_used
        return d
