"""Command-line entry point: ``python -m cvrp FILE [options]``.

Parses the file (not timed), runs ``solve`` with the default benchmark settings
unless overridden, validates the result independently (not timed) and prints a
report. ``--json PATH`` writes the complete solution (routes, timings, history).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .parser import VRPParseError, parse_vrp
from .solver import ALL_MOVES, DEFAULT_SETTINGS, solve
from .validator import validate_solution


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m cvrp", description="Solve a TSPLIB CVRP instance.")
    p.add_argument("file", help="TSPLIB .vrp file (any filename)")
    p.add_argument("--time-limit", type=float, default=DEFAULT_SETTINGS["time_limit"],
                   help="optimization wall-clock limit in seconds (default 30)")
    p.add_argument("--seed", type=int, default=DEFAULT_SETTINGS["seed"], help="random seed (default 42)")
    p.add_argument("--k", type=int, default=DEFAULT_SETTINGS["k_neighbors"],
                   help="nearest neighbours per customer for inter-route moves (default 20)")
    p.add_argument("--moves", default=",".join(ALL_MOVES),
                   help=f"comma-separated subset of {','.join(ALL_MOVES)} (default: all)")
    p.add_argument("--no-lns", action="store_true", help="disable the ruin-and-recreate LNS (local search only)")
    p.add_argument("--json", metavar="PATH", help="write the full solution as JSON")
    p.add_argument("--routes", action="store_true", help="print every route")
    a = p.parse_args(argv)

    try:
        inst = parse_vrp(Path(a.file).read_bytes())
    except (OSError, VRPParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    moves = tuple(m.strip() for m in a.moves.split(",") if m.strip())
    sol = solve(inst, time_limit=a.time_limit, seed=a.seed, k_neighbors=a.k, moves=moves, lns=not a.no_lns)
    rep = validate_solution(inst, sol.routes, sol.total_distance)
    sol.feasible = rep.feasible

    s = sol.stats
    print(f"instance         : {inst.name} ({inst.n_customers} customers, capacity {inst.capacity})")
    print(f"mode / settings  : {sol.settings['mode']} | time_limit={sol.settings['time_limit']}s "
          f"seed={sol.settings['seed']} k={sol.settings['k_neighbors']} moves={','.join(sol.settings['moves'])} "
          f"lns={'on' if sol.settings['metaheuristic'] else 'off'} solver=v{sol.settings['solver_version']}")
    print(f"construction     : {s['construction_objective']} (at {s['construction_time']:.3f}s)")
    print(f"total distance   : {sol.total_distance}")
    print(f"vehicles used    : {sol.vehicles_used} (lower bound {inst.min_vehicles_lb})")
    print(f"elapsed (optim.) : {sol.elapsed_time:.3f}s   best found at {sol.time_to_best:.3f}s   "
          f"stopped: {s['stopped_reason']}")
    print(f"after local srch : {s['local_search_objective']}  moves={s['moves_applied_initial_ls']}")
    if s["lns"]:
        print(f"LNS              : iterations={s['lns']['iterations']} accepted={s['lns']['accepted']} "
              f"new_best={s['lns']['new_best']}")
    print(f"validator        : {rep.status}  (recomputed total {rep.recomputed_total})")
    for v in rep.violations:
        print(f"  - {v.code}: {v.message}")
    if a.routes:
        for i, r in enumerate(sol.routes, 1):
            chk = rep.routes[i - 1] if i - 1 < len(rep.routes) else None
            extra = f" load={chk.load}/{inst.capacity} dist={chk.distance}" if chk else ""
            print(f"  route {i}:{extra} {' '.join(map(str, r))}")
    if a.json:
        out = sol.to_dict()
        out["validation"] = {"status": rep.status, "violations": [v.__dict__ for v in rep.violations],
                             "recomputed_total": rep.recomputed_total}
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0 if rep.feasible else 1


if __name__ == "__main__":
    raise SystemExit(main())
