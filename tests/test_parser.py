from pathlib import Path

import numpy as np
import pytest

from cvrp import VRPParseError, distance_matrix, euc2d, parse_vrp, route_distance

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = sorted(ROOT.glob("Instance_*.vrp"))

SMALL = """NAME : tiny
COMMENT : hand-made test
TYPE : CVRP
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 3 4
3 0 7
4 -6 0
DEMAND_SECTION
1 0
2 4
3 5
4 6
DEPOT_SECTION
1
-1
EOF
"""


def test_small_from_str_and_bytes():
    a = parse_vrp(SMALL)
    b = parse_vrp(SMALL.encode("utf-8"))
    assert a.dimension == b.dimension == 4
    assert a.capacity == 10 and a.depot == 1
    assert a.customers == (2, 3, 4)
    assert a.total_demand == 15 and a.max_demand == 6 and a.min_vehicles_lb == 2


def test_key_formats_and_whitespace():
    txt = SMALL.replace("DIMENSION : 4", "DIMENSION:4").replace("CAPACITY : 10", "  CAPACITY :\t 10  ")
    txt = txt.replace("2 3 4", "\t2\t  3 \t4  ")
    inst = parse_vrp(txt)
    assert inst.dimension == 4 and inst.capacity == 10 and inst.coords[2] == (3.0, 4.0)


def test_node_ids_kept_as_given_and_depot_not_first():
    txt = (SMALL.replace("\n1 0 0\n", "\n10 0 0\n").replace("\n1 0\n", "\n10 0\n")
           .replace("DEPOT_SECTION\n1\n", "DEPOT_SECTION\n10\n"))
    inst = parse_vrp(txt)
    assert inst.depot == 10 and inst.node_ids == (10, 2, 3, 4)
    assert inst.customers == (2, 3, 4)


def test_bom_bytes():
    assert parse_vrp(b"\xef\xbb\xbf" + SMALL.encode()).dimension == 4


def test_distance_rounding_rule():
    assert euc2d(0, 0, 3, 4) == 5
    assert euc2d(0, 0, 1, 1) == 1          # 1.414 -> 1
    assert euc2d(0, 0, 1, 2) == 2          # 2.236 -> 2
    assert euc2d(0, 0, 2, 2) == 3          # 2.828 -> 3
    assert euc2d(0, 0, 0.5, 0) == 1        # exactly .5 rounds up
    inst = parse_vrp(SMALL)
    d = distance_matrix(inst)
    assert d.dtype == np.int64 and (d == d.T).all() and (np.diag(d) == 0).all()
    # depot->2 (5) + 2->3 (sqrt 18 = 4.24 -> 4) + 3->depot (7) = 16, per-edge rounded, both depot legs
    assert route_distance(inst, [2, 3]) == 16 == route_distance(inst, [2, 3], d)
    assert route_distance(inst, []) == 0


@pytest.mark.parametrize("bad, fragment", [
    (SMALL.replace("EUC_2D", "GEO"), "only EUC_2D"),
    (SMALL.replace("EDGE_WEIGHT_TYPE : EUC_2D\n", ""), "Missing required key EDGE_WEIGHT_TYPE"),
    (SMALL.replace("CAPACITY : 10\n", ""), "Missing required key CAPACITY"),
    (SMALL.replace("DIMENSION : 4", "DIMENSION : 5"), "DIMENSION is 5"),
    (SMALL.replace("1\n-1\n", "1\n"), "not terminated by -1"),
    (SMALL.replace("DEPOT_SECTION\n1\n", "DEPOT_SECTION\n1\n2\n"), "single-depot"),
    (SMALL.replace("DEPOT_SECTION\n1\n", "DEPOT_SECTION\n9\n"), "not a node"),
    (SMALL.replace("\n4 6\n", "\n"), "no demand"),
    (SMALL.replace("\n4 6\n", "\n4 11\n"), "above CAPACITY"),
    (SMALL.replace("\n3 0 7\n", "\n3 0\n"), "expects 'id x y'"),
    (SMALL.replace("\n3 0 7\n", "\n3 zero 7\n"), "not a number"),
    (SMALL.replace("\n3 0 7\n", "\n2 0 7\n"), "duplicate node ID"),
    (SMALL.replace("TYPE : CVRP", "TYPE : TSP"), "only CVRP"),
    (SMALL.replace("NODE_COORD_SECTION", "EDGE_WEIGHT_SECTION"), "not supported"),
    ("", "empty"),
    ("hello world", "unexpected content"),
])
def test_malformed_rejected(bad, fragment):
    with pytest.raises(VRPParseError, match=fragment):
        parse_vrp(bad)


@pytest.mark.skipif(not INSTANCES, reason="instance files not present (they are not in Git)")
@pytest.mark.parametrize("path", INSTANCES, ids=lambda p: p.name)
def test_supplied_instances_parse(path):
    inst = parse_vrp(path.read_bytes())
    assert inst.edge_weight_type == "EUC_2D"
    assert len(inst.node_ids) == inst.dimension
    assert inst.demands[inst.depot] == 0
    assert inst.max_demand <= inst.capacity
    d = distance_matrix(inst)
    assert d.shape == (inst.dimension, inst.dimension)
