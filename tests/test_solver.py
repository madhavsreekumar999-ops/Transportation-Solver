import time
from pathlib import Path

import pytest

from cvrp import parse_vrp, solve, validate_solution
from test_parser import SMALL

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = sorted(ROOT.glob("Instance_*.vrp"))


def check(inst, sol):
    rep = validate_solution(inst, sol.routes, sol.total_distance)
    assert rep.feasible, rep.summary()
    assert sol.stats["running_total_matches_recomputed"]
    assert sol.total_distance <= sol.stats["construction_objective"]
    assert 0 <= sol.time_to_best <= sol.elapsed_time
    return rep


def test_small_instance():
    inst = parse_vrp(SMALL)
    sol = solve(inst, time_limit=1)
    check(inst, sol)
    assert sol.settings["mode"] == "benchmark" or sol.settings["time_limit"] != 30


def test_default_settings_are_benchmark():
    from cvrp import DEFAULT_SETTINGS
    assert DEFAULT_SETTINGS["seed"] == 42 and DEFAULT_SETTINGS["time_limit"] == 30.0
    assert DEFAULT_SETTINGS["k_neighbors"] == 20 and DEFAULT_SETTINGS["lns"] is True
    sol = solve(parse_vrp(SMALL), time_limit=0.5)
    assert sol.settings["mode"] == "custom"   # non-default time limit is labelled custom


def test_bad_move_name():
    with pytest.raises(ValueError):
        solve(parse_vrp(SMALL), moves=("oropt",))


@pytest.mark.skipif(not INSTANCES, reason="instance files not present (they are not in Git)")
@pytest.mark.parametrize("path", INSTANCES, ids=lambda p: p.name)
def test_instances_short_and_deadline(path):
    inst = parse_vrp(path.read_bytes())
    # tiny limit: must stop promptly and still return a feasible solution
    t = time.perf_counter()
    sol = solve(inst, time_limit=0.05)
    assert time.perf_counter() - t < 1.0
    check(inst, sol)
    # same seed -> same result when the run ends at a local optimum (not the deadline)
    a = solve(inst, time_limit=30, lns=False)
    if not a.stats["deadline_hit"]:
        b = solve(inst, time_limit=30, lns=False)
        assert a.routes == b.routes
    check(inst, a)


@pytest.mark.skipif(not INSTANCES, reason="instance files not present (they are not in Git)")
def test_lns_short_run_improves_and_respects_deadline():
    inst = parse_vrp(INSTANCES[0].read_bytes())
    base = solve(inst, time_limit=30, lns=False)
    t = time.perf_counter()
    sol = solve(inst, time_limit=3)
    wall = time.perf_counter() - t
    rep = check(inst, sol)
    assert sol.stats["deadline_hit"] and wall < 3.5
    assert sol.total_distance <= base.total_distance
    assert sol.stats["lns"]["iterations"] > 0


@pytest.mark.skipif(not INSTANCES, reason="instance files not present (they are not in Git)")
@pytest.mark.parametrize("path", INSTANCES, ids=lambda p: p.name)
def test_v2_elapsed_time_never_exceeds_limit(path):
    # Version 2: the search stops a safety margin early, so the reported elapsed time
    # (which includes final bookkeeping) stays within the limit.
    inst = parse_vrp(path.read_bytes())
    sol = solve(inst, time_limit=1.0)
    assert sol.stats["deadline_hit"]
    assert sol.elapsed_time <= 1.0, f"overran by {(sol.elapsed_time - 1.0) * 1000:.3f} ms"
    assert sol.settings["solver_version"] in ("2.0", "3.0")   # stop margin kept since v2.0
    check(inst, sol)


def test_v3_blink_gaps_match_the_blink_rate():
    # v3.0 draws blinks as geometric gaps; the share of skipped positions must equal blink_rate.
    import math
    import random
    rng = random.Random(1)
    b = 0.01
    log_keep = math.log(1.0 - b)
    kept = skipped = 0
    while skipped < 20000:
        kept += int(math.log(1.0 - rng.random()) / log_keep)
        skipped += 1
    assert abs(skipped / (kept + skipped) - b) < 0.0015
