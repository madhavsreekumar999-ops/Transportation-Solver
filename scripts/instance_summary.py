"""Print a summary table for .vrp files: python scripts/instance_summary.py FILE [FILE ...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cvrp import parse_vrp  # noqa: E402


def main(paths):
    print("| File | NAME | DIMENSION | Customers | CAPACITY | Total demand | Max demand | Vehicle LB |")
    print("|---|---|---|---|---|---|---|---|")
    for p in paths:
        inst = parse_vrp(Path(p).read_bytes())
        print(f"| {Path(p).name} | {inst.name} | {inst.dimension} | {inst.n_customers} | {inst.capacity} "
              f"| {inst.total_demand} | {inst.max_demand} | {inst.min_vehicles_lb} |")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(Path(__file__).resolve().parents[1].glob("Instance_*.vrp")))
