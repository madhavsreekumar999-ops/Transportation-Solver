from pathlib import Path

import pytest

from cvrp import Solution, parse_vrp, total_distance, validate_solution

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = sorted(ROOT.glob("Instance_*.vrp"))
pytestmark = pytest.mark.skipif(not INSTANCES, reason="instance files not present (they are not in Git)")


def trivial(inst):
    """One customer per route: always capacity-feasible (parser rejects demand > capacity)."""
    return [[inst.depot, c, inst.depot] for c in inst.customers]


@pytest.fixture(scope="module", params=INSTANCES, ids=lambda p: p.name)
def inst(request):
    return parse_vrp(request.param.read_bytes())


def test_trivial_solution_passes(inst):
    routes = trivial(inst)
    tot = total_distance(inst, [r[1:-1] for r in routes])
    rep = validate_solution(inst, routes, tot)
    assert rep.feasible, rep.summary()
    assert rep.recomputed_total == tot
    assert rep.vehicles_used == inst.n_customers
    sol = Solution(inst.name, routes, tot, elapsed_time=0.0, time_to_best=0.0,
                   settings={"mode": "trivial"}, feasible=rep.feasible)
    assert sol.vehicles_used == inst.n_customers


def _total(inst, routes):
    return validate_solution(inst, routes, 0).recomputed_total


def test_missing_customer(inst):
    routes = trivial(inst)[1:]
    rep = validate_solution(inst, routes, _total(inst, routes))
    assert not rep.feasible and rep.codes() == {"MISSING_CUSTOMER"}


def test_duplicate_visit(inst):
    routes = trivial(inst)
    routes.append(list(routes[0]))
    rep = validate_solution(inst, routes, _total(inst, routes))
    assert not rep.feasible and rep.codes() == {"DUPLICATE_VISIT"}


def test_overload(inst):
    # Put customers in one route until the load just exceeds capacity.
    custs, load, chosen = list(inst.customers), 0, []
    for c in custs:
        chosen.append(c)
        load += inst.demands[c]
        if load > inst.capacity:
            break
    rest = [[inst.depot, c, inst.depot] for c in custs if c not in set(chosen)]
    routes = [[inst.depot, *chosen, inst.depot], *rest]
    rep = validate_solution(inst, routes, _total(inst, routes))
    assert not rep.feasible and rep.codes() == {"OVER_CAPACITY"}
    assert rep.violations[0].route == 1


def test_wrong_total(inst):
    routes = trivial(inst)
    tot = _total(inst, routes)
    for wrong in (tot + 1, tot - 1, float(tot) + 0.5, None):
        rep = validate_solution(inst, routes, wrong)
        assert not rep.feasible and rep.codes() == {"TOTAL_MISMATCH"}


def test_unknown_id_depot_inside_and_bad_endpoints(inst):
    d = inst.depot
    routes = trivial(inst)
    bad_id = max(inst.node_ids) + 1000
    routes[0] = [d, routes[0][1], bad_id, d]           # unknown node ID
    routes[1] = [d, routes[1][1], d, routes[2][1], d]  # depot visited as a customer
    del routes[2]
    routes[3] = routes[3][1:]                         # does not start at depot
    rep = validate_solution(inst, routes, 0)
    assert not rep.feasible
    assert {"UNKNOWN_NODE_ID", "DEPOT_AS_CUSTOMER", "DEPOT_ENDPOINTS", "TOTAL_NOT_COMPUTABLE"} <= rep.codes()


def test_empty_route_ignored(inst):
    routes = trivial(inst) + [[inst.depot, inst.depot]]
    rep = validate_solution(inst, routes, _total(inst, routes))
    assert rep.feasible and rep.vehicles_used == inst.n_customers
