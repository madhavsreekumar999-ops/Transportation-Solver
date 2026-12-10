"""TSPLIB EUC_2D distances.

Each edge: d(i, j) = floor(sqrt((xi-xj)^2 + (yi-yj)^2) + 0.5), an integer.
Route length = sum of integer edge distances, including both depot legs.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .parser import CVRPInstance

__all__ = ["euc2d", "distance_matrix", "route_distance", "total_distance"]


def euc2d(x1: float, y1: float, x2: float, y2: float) -> int:
    return int(math.floor(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) + 0.5))


def distance_matrix(instance: CVRPInstance) -> np.ndarray:
    """Integer EUC_2D matrix indexed by 0-based node index (order of ``instance.node_ids``)."""
    xy = instance.xy
    diff = xy[:, None, :] - xy[None, :, :]
    d = np.floor(np.sqrt((diff ** 2).sum(axis=2)) + 0.5).astype(np.int64)
    return d


def route_distance(instance: CVRPInstance, customers: Sequence[int], dist: np.ndarray | None = None) -> int:
    """Length of depot -> customers... -> depot. ``customers`` are node IDs (depot excluded)."""
    if not customers:
        return 0
    seq = [instance.depot, *customers, instance.depot]
    if dist is not None:
        idx = [instance.id_to_index[i] for i in seq]
        return int(sum(int(dist[a, b]) for a, b in zip(idx, idx[1:])))
    c = instance.coords
    return sum(euc2d(*c[a], *c[b]) for a, b in zip(seq, seq[1:]))


def total_distance(instance: CVRPInstance, routes: Sequence[Sequence[int]], dist: np.ndarray | None = None) -> int:
    return sum(route_distance(instance, r, dist) for r in routes)
