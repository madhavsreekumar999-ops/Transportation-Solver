"""TSPLIB CVRP parser.

Reads standard TSPLIB CVRP text supplied as ``str`` or ``bytes`` (file name is
irrelevant). Only the single-depot, ``EUC_2D`` case is supported; anything else
is rejected with a :class:`VRPParseError` carrying a clear message.

Node IDs are kept exactly as given in the file. Internally each node also gets a
0-based index (the order of NODE_COORD_SECTION) for array-based work.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Union

import numpy as np

__all__ = ["VRPParseError", "CVRPInstance", "parse_vrp"]


class VRPParseError(ValueError):
    """Raised when the input is not a supported, well-formed CVRP file."""


SUPPORTED_WEIGHT_TYPES = {"EUC_2D"}
_KNOWN_SECTIONS = {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}
# Sections that may appear in TSPLIB files but carry nothing we need.
_SKIPPED_SECTIONS = {"DISPLAY_DATA_SECTION"}
# Sections that imply a data model we do not support.
_UNSUPPORTED_SECTIONS = {
    "EDGE_WEIGHT_SECTION",
    "FIXED_EDGES_SECTION",
    "TOUR_SECTION",
    "TIME_WINDOW_SECTION",
    "SERVICE_TIME_SECTION",
}


@dataclass(frozen=True)
class CVRPInstance:
    name: str
    dimension: int
    capacity: int
    edge_weight_type: str
    depot: int                      # depot node ID as given in the file
    node_ids: Tuple[int, ...]       # all node IDs in file order (depot included)
    coords: Dict[int, Tuple[float, float]]
    demands: Dict[int, int]
    comment: str = ""
    # derived, array-based views (index = position in node_ids)
    id_to_index: Dict[int, int] = field(default_factory=dict, repr=False)
    xy: np.ndarray = field(default=None, repr=False)          # shape (n, 2) float64
    demand_array: np.ndarray = field(default=None, repr=False)  # shape (n,) int64

    @property
    def customers(self) -> Tuple[int, ...]:
        return tuple(i for i in self.node_ids if i != self.depot)

    @property
    def n_customers(self) -> int:
        return self.dimension - 1

    @property
    def total_demand(self) -> int:
        return int(sum(self.demands[c] for c in self.customers))

    @property
    def max_demand(self) -> int:
        return int(max((self.demands[c] for c in self.customers), default=0))

    @property
    def min_vehicles_lb(self) -> int:
        """Ceiling of total demand / capacity (a lower bound on vehicles)."""
        return -(-self.total_demand // self.capacity)


def _decode(data: Union[str, bytes, bytearray]) -> str:
    if isinstance(data, str):
        return data
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        for enc in ("utf-8-sig", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
    raise VRPParseError(f"Input must be str or bytes, got {type(data).__name__}.")


def _to_int(token: str, what: str, line_no: int) -> int:
    try:
        value = float(token)
    except ValueError:
        raise VRPParseError(f"Line {line_no}: {what} '{token}' is not a number.") from None
    if not value.is_integer():
        raise VRPParseError(f"Line {line_no}: {what} '{token}' must be an integer.")
    return int(value)


def _to_float(token: str, what: str, line_no: int) -> float:
    try:
        value = float(token)
    except ValueError:
        raise VRPParseError(f"Line {line_no}: {what} '{token}' is not a number.") from None
    if not np.isfinite(value):
        raise VRPParseError(f"Line {line_no}: {what} '{token}' is not finite.")
    return value


def parse_vrp(data: Union[str, bytes, bytearray]) -> CVRPInstance:
    """Parse TSPLIB CVRP text (``str`` or ``bytes``) into a :class:`CVRPInstance`."""
    text = _decode(data)
    if not text.strip():
        raise VRPParseError("The file is empty.")

    spec: Dict[str, str] = {}
    coord_lines: List[Tuple[int, List[str]]] = []
    demand_lines: List[Tuple[int, List[str]]] = []
    depot_tokens: List[Tuple[int, str]] = []
    depot_terminated = False
    seen_sections: set = set()
    section = None

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        head = line.upper().replace(":", " ").split()[0] if line.replace(":", "").strip() else ""

        if head == "EOF":
            break

        if head.endswith("_SECTION"):
            if head in _UNSUPPORTED_SECTIONS:
                raise VRPParseError(
                    f"Line {line_no}: {head} is not supported (only single-depot CVRP "
                    "with EUC_2D node coordinates is supported).")
            if head not in _KNOWN_SECTIONS and head not in _SKIPPED_SECTIONS:
                raise VRPParseError(f"Line {line_no}: unknown section '{head}'.")
            if head in seen_sections:
                raise VRPParseError(f"Line {line_no}: section {head} appears more than once.")
            seen_sections.add(head)
            section = head
            continue

        # A "KEY : value" specification line ends any open section.
        # Data lines are purely numeric and never contain ':'.
        if ":" in line and not _looks_numeric(line.split(":")[0]):
            key, _, value = line.partition(":")
            key = key.strip().upper()
            value = value.strip()
            if not key:
                raise VRPParseError(f"Line {line_no}: specification line has no key.")
            if key in spec:
                raise VRPParseError(f"Line {line_no}: key {key} appears more than once.")
            spec[key] = value
            section = None
            continue

        tokens = line.split()
        if section == "NODE_COORD_SECTION":
            coord_lines.append((line_no, tokens))
        elif section == "DEMAND_SECTION":
            demand_lines.append((line_no, tokens))
        elif section == "DEPOT_SECTION":
            if depot_terminated:
                raise VRPParseError(f"Line {line_no}: data after DEPOT_SECTION terminator -1.")
            for tok in tokens:
                if depot_terminated:
                    raise VRPParseError(f"Line {line_no}: data after DEPOT_SECTION terminator -1.")
                if tok.strip() == "-1":
                    depot_terminated = True
                else:
                    depot_tokens.append((line_no, tok))
        elif section in _SKIPPED_SECTIONS:
            continue
        else:
            raise VRPParseError(f"Line {line_no}: unexpected content '{line[:40]}'.")

    # ---- specification checks -------------------------------------------------
    problem_type = spec.get("TYPE", "CVRP").split()[0].upper() if spec.get("TYPE") else "CVRP"
    if problem_type != "CVRP":
        raise VRPParseError(f"TYPE is '{spec['TYPE']}'; only CVRP is supported.")

    for key in ("DIMENSION", "CAPACITY", "EDGE_WEIGHT_TYPE"):
        if key not in spec or not spec[key]:
            raise VRPParseError(f"Missing required key {key}.")

    ewt = spec["EDGE_WEIGHT_TYPE"].split()[0].upper()
    if ewt not in SUPPORTED_WEIGHT_TYPES:
        raise VRPParseError(
            f"EDGE_WEIGHT_TYPE '{ewt}' is not supported; only EUC_2D is supported.")

    dimension = _to_int(spec["DIMENSION"].split()[0], "DIMENSION", 0)
    capacity = _to_int(spec["CAPACITY"].split()[0], "CAPACITY", 0)
    if dimension < 2:
        raise VRPParseError(f"DIMENSION must be at least 2 (depot + 1 customer), got {dimension}.")
    if capacity <= 0:
        raise VRPParseError(f"CAPACITY must be positive, got {capacity}.")

    for sec in ("NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"):
        if sec not in seen_sections:
            raise VRPParseError(f"Missing {sec}.")
    if not depot_terminated:
        raise VRPParseError("DEPOT_SECTION is not terminated by -1.")

    # ---- coordinates -----------------------------------------------------------
    node_ids: List[int] = []
    coords: Dict[int, Tuple[float, float]] = {}
    for line_no, toks in coord_lines:
        if len(toks) != 3:
            raise VRPParseError(
                f"Line {line_no}: NODE_COORD_SECTION expects 'id x y', got {len(toks)} values.")
        nid = _to_int(toks[0], "node ID", line_no)
        if nid in coords:
            raise VRPParseError(f"Line {line_no}: duplicate node ID {nid} in NODE_COORD_SECTION.")
        coords[nid] = (_to_float(toks[1], "x coordinate", line_no),
                       _to_float(toks[2], "y coordinate", line_no))
        node_ids.append(nid)
    if len(node_ids) != dimension:
        raise VRPParseError(
            f"DIMENSION is {dimension} but NODE_COORD_SECTION has {len(node_ids)} nodes.")

    # ---- demands -----------------------------------------------------------------
    demands: Dict[int, int] = {}
    for line_no, toks in demand_lines:
        if len(toks) != 2:
            raise VRPParseError(
                f"Line {line_no}: DEMAND_SECTION expects 'id demand', got {len(toks)} values.")
        nid = _to_int(toks[0], "node ID", line_no)
        if nid not in coords:
            raise VRPParseError(f"Line {line_no}: demand given for unknown node ID {nid}.")
        if nid in demands:
            raise VRPParseError(f"Line {line_no}: duplicate node ID {nid} in DEMAND_SECTION.")
        dem = _to_int(toks[1], "demand", line_no)
        if dem < 0:
            raise VRPParseError(f"Line {line_no}: negative demand {dem} for node {nid}.")
        demands[nid] = dem
    missing = [i for i in node_ids if i not in demands]
    if missing:
        raise VRPParseError(
            f"DEMAND_SECTION has no demand for {len(missing)} node(s), e.g. {missing[:5]}.")

    # ---- depot -------------------------------------------------------------------
    depot_ids = [_to_int(tok, "depot ID", ln) for ln, tok in depot_tokens]
    if len(depot_ids) == 0:
        raise VRPParseError("DEPOT_SECTION lists no depot.")
    if len(depot_ids) > 1:
        raise VRPParseError(
            f"DEPOT_SECTION lists {len(depot_ids)} depots; only single-depot CVRP is supported.")
    depot = depot_ids[0]
    if depot not in coords:
        raise VRPParseError(f"Depot ID {depot} is not a node in NODE_COORD_SECTION.")
    if demands[depot] != 0:
        raise VRPParseError(f"Depot {depot} has non-zero demand {demands[depot]}.")

    over = [i for i in node_ids if i != depot and demands[i] > capacity]
    if over:
        raise VRPParseError(
            f"{len(over)} customer(s) have demand above CAPACITY {capacity} "
            f"(e.g. node {over[0]} demand {demands[over[0]]}); no feasible CVRP solution exists "
            "without split deliveries.")

    id_to_index = {nid: k for k, nid in enumerate(node_ids)}
    xy = np.array([coords[i] for i in node_ids], dtype=np.float64)
    demand_array = np.array([demands[i] for i in node_ids], dtype=np.int64)
    xy.setflags(write=False)
    demand_array.setflags(write=False)

    return CVRPInstance(
        name=spec.get("NAME", "").strip() or "unnamed",
        dimension=dimension,
        capacity=capacity,
        edge_weight_type=ewt,
        depot=depot,
        node_ids=tuple(node_ids),
        coords=coords,
        demands=demands,
        comment=spec.get("COMMENT", ""),
        id_to_index=id_to_index,
        xy=xy,
        demand_array=demand_array,
    )


def _looks_numeric(token: str) -> bool:
    try:
        float(token.strip().split()[0])
        return True
    except (ValueError, IndexError):
        return False
