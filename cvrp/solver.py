"""CVRP solver: Clarke-Wright savings construction + local search.

Local search (no metaheuristic):
  * intra-route 2-opt (full, per route)
  * inter-route relocate (customer u moved next to one of its k nearest neighbours v)
  * inter-route swap (u and one of its k nearest neighbours v exchange places)

All moves use incremental (delta) evaluation of distance and load, check capacity
before acceptance, and only strictly improving moves are applied, so the current
solution is always feasible and always the best found so far.

Timing: a monotonic clock (time.perf_counter) starts when ``solve`` is called and
covers distance-matrix construction, neighbour lists, construction and local
search. The deadline is checked inside every loop. Parsing is done before
``solve`` and validation after it. Since version 2.0 the search stops STOP_MARGIN
(10 ms) before the limit so the reported elapsed time stays within it.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .distance import distance_matrix
from .parser import CVRPInstance
from .solution import Solution

__all__ = ["solve", "DEFAULT_SETTINGS", "ALL_MOVES"]

ALL_MOVES = ("2opt", "relocate", "swap")

# Version 2.0 (after submission): the search stops a small safety margin before the time
# limit, so the reported elapsed time, which includes the final bookkeeping after the
# search, stays within the limit. Version 1 (frozen commit 9d82ee0) stopped exactly at the
# limit and its reported time overran by up to ~0.3 ms.
SOLVER_VERSION = "3.0"
STOP_MARGIN = 0.010  # seconds; capped at 5 % of the limit for very short runs

# Default benchmark mode: original capacity, unlimited homogeneous fleet,
# total integer EUC_2D distance, no extra constraints.
DEFAULT_SETTINGS = {
    "mode": "benchmark",
    "time_limit": 30.0,
    "seed": 42,
    "k_neighbors": 20,
    "moves": ALL_MOVES,
    "construction": "clarke_wright_savings",
    "lns": True,
}


class _Deadline:
    __slots__ = ("t0", "limit", "hit")

    def __init__(self, t0: float, limit: float):
        margin = min(STOP_MARGIN, 0.05 * limit)
        self.t0, self.limit, self.hit = t0, t0 + max(0.0, limit - margin), False

    def expired(self) -> bool:
        if not self.hit and time.perf_counter() >= self.limit:
            self.hit = True
        return self.hit

    def now(self) -> float:
        return time.perf_counter() - self.t0


# --------------------------------------------------------------------------- construction
def _clarke_wright(D: int, cust: np.ndarray, d: np.ndarray, q: Sequence[int], cap: int,
                   dl: _Deadline) -> List[List[int]]:
    """Parallel savings. Always feasible: starts from one route per customer."""
    route_of: Dict[int, int] = {}
    routes: Dict[int, List[int]] = {}
    load: Dict[int, int] = {}
    for c in cust.tolist():
        routes[c] = [c]
        route_of[c] = c
        load[c] = q[c]

    dD = d[D, cust]
    S = dD[:, None] + dD[None, :] - d[np.ix_(cust, cust)]
    iu, ju = np.triu_indices(len(cust), k=1)
    s = S[iu, ju]
    keep = s > 0
    iu, ju, s = iu[keep], ju[keep], s[keep]
    order = np.lexsort((ju, iu, -s))          # savings desc, ties by index (deterministic)
    I = cust[iu[order]].tolist()
    J = cust[ju[order]].tolist()

    for n, (i, j) in enumerate(zip(I, J)):
        if n % 2048 == 0 and dl.expired():
            break
        ri, rj = route_of[i], route_of[j]
        if ri == rj or load[ri] + load[rj] > cap:
            continue
        a, b = routes[ri], routes[rj]
        # i and j must both be route endpoints (adjacent to the depot)
        if a[-1] == i and b[0] == j:
            new = a + b
        elif a[0] == i and b[-1] == j:
            new = b + a
        elif a[-1] == i and b[-1] == j:
            new = a + b[::-1]
        elif a[0] == i and b[0] == j:
            new = a[::-1] + b
        else:
            continue
        routes[ri] = new
        load[ri] += load[rj]
        del routes[rj], load[rj]
        for c in b:
            route_of[c] = ri
    return list(routes.values())


# --------------------------------------------------------------------------- local search
class _LocalSearch:
    def __init__(self, routes: List[List[int]], D: int, d: List[List[int]], q: Sequence[int],
                 cap: int, knn: Dict[int, List[int]], dl: _Deadline, rng: random.Random,
                 moves: Sequence[str]):
        self.R = [list(r) for r in routes]
        self.D, self.d, self.q, self.cap, self.knn, self.dl, self.rng = D, d, q, cap, knn, dl, rng
        self.moves = set(moves)
        self.route_of: Dict[int, int] = {}
        self.pos: Dict[int, int] = {}
        self.load = [sum(q[c] for c in r) for r in self.R]
        for ri in range(len(self.R)):
            self._reindex(ri)
        self.total = sum(self._route_len(r) for r in self.R)
        self.history: List[Tuple[float, int]] = []
        self.t_best = dl.now()
        self.counts = {"2opt": 0, "relocate": 0, "swap": 0}

    # helpers
    def _route_len(self, r: List[int]) -> int:
        if not r:
            return 0
        d, D = self.d, self.D
        s = d[D][r[0]] + d[r[-1]][D]
        for a, b in zip(r, r[1:]):
            s += d[a][b]
        return s

    def _reindex(self, ri: int) -> None:
        for p, c in enumerate(self.R[ri]):
            self.route_of[c] = ri
            self.pos[c] = p

    def _prev(self, r: List[int], p: int) -> int:
        return r[p - 1] if p > 0 else self.D

    def _next(self, r: List[int], p: int) -> int:
        return r[p + 1] if p < len(r) - 1 else self.D

    def _improved(self, delta: int, kind: str) -> None:
        self.total += delta
        self.counts[kind] += 1
        self.t_best = self.dl.now()

    # 2-opt within one route (first improvement until no improving move)
    def _two_opt_route(self, ri: int) -> bool:
        r = self.R[ri]
        m = len(r)
        if m < 3:
            return False
        d, D = self.d, self.D
        s = [D] + r + [D]
        any_imp = False
        improved = True
        while improved:
            improved = False
            for i in range(0, m - 1):
                if self.dl.expired():
                    break
                a, b = s[i], s[i + 1]
                dab = d[a][b]
                for j in range(i + 2, m + 1):
                    c, e = s[j], s[j + 1]
                    delta = d[a][c] + d[b][e] - dab - d[c][e]
                    if delta < 0:
                        s[i + 1:j + 1] = s[i + 1:j + 1][::-1]
                        self._improved(delta, "2opt")
                        improved = any_imp = True
                        b = s[i + 1]
                        dab = d[a][b]
        if any_imp:
            self.R[ri] = s[1:-1]
            self._reindex(ri)
        return any_imp

    def two_opt_all(self) -> bool:
        imp = False
        for ri in range(len(self.R)):
            if self.dl.expired():
                break
            imp |= self._two_opt_route(ri)
        return imp

    # inter-route relocate
    def relocate_pass(self) -> bool:
        d, q, cap, D = self.d, self.q, self.cap, self.D
        imp = False
        order = list(self.route_of.keys())
        self.rng.shuffle(order)
        for u in order:
            if self.dl.expired():
                break
            ru = self.route_of[u]
            r1 = self.R[ru]
            pu = self.pos[u]
            a, b = self._prev(r1, pu), self._next(r1, pu)
            rem = d[a][b] - d[a][u] - d[u][b]
            qu = q[u]
            best = None
            for v in self.knn[u]:
                rv = self.route_of[v]
                if rv == ru or self.load[rv] + qu > cap:
                    continue
                r2 = self.R[rv]
                pv = self.pos[v]
                w = self._next(r2, pv)               # insert between v and w
                delta = rem + d[v][u] + d[u][w] - d[v][w]
                if delta < 0 and (best is None or delta < best[0]):
                    best = (delta, rv, pv + 1)
                z = self._prev(r2, pv)               # insert between z and v
                delta = rem + d[z][u] + d[u][v] - d[z][v]
                if delta < 0 and (best is None or delta < best[0]):
                    best = (delta, rv, pv)
            if best is not None:
                delta, rv, ins = best
                del r1[pu]
                self.R[rv].insert(ins, u)
                self.load[ru] -= qu
                self.load[rv] += qu
                self._reindex(ru)
                self._reindex(rv)
                self._improved(delta, "relocate")
                imp = True
        return imp

    # inter-route swap
    def swap_pass(self) -> bool:
        d, q, cap = self.d, self.q, self.cap
        imp = False
        order = list(self.route_of.keys())
        self.rng.shuffle(order)
        for u in order:
            if self.dl.expired():
                break
            ru = self.route_of[u]
            r1 = self.R[ru]
            pu = self.pos[u]
            a, b = self._prev(r1, pu), self._next(r1, pu)
            qu = q[u]
            base_u = d[a][u] + d[u][b]
            best = None
            for v in self.knn[u]:
                rv = self.route_of[v]
                if rv == ru:
                    continue
                qv = q[v]
                if self.load[ru] - qu + qv > cap or self.load[rv] - qv + qu > cap:
                    continue
                r2 = self.R[rv]
                pv = self.pos[v]
                c, e = self._prev(r2, pv), self._next(r2, pv)
                delta = (d[a][v] + d[v][b] - base_u) + (d[c][u] + d[u][e] - d[c][v] - d[v][e])
                if delta < 0 and (best is None or delta < best[0]):
                    best = (delta, v, rv, pv)
            if best is not None:
                delta, v, rv, pv = best
                self.R[ru][pu], self.R[rv][pv] = v, u
                self.route_of[u], self.route_of[v] = rv, ru
                self.pos[u], self.pos[v] = pv, pu
                self.load[ru] += q[v] - qu
                self.load[rv] += qu - q[v]
                self._improved(delta, "swap")
                imp = True
        return imp

    def run(self) -> None:
        rounds = 0
        while not self.dl.expired():
            imp = False
            if "2opt" in self.moves:
                imp |= self.two_opt_all()
            if "relocate" in self.moves:
                imp |= self.relocate_pass()
            if "swap" in self.moves:
                imp |= self.swap_pass()
            rounds += 1
            self.history.append((self.t_best, self.total))
            if not imp:
                break                           # local optimum for the enabled moves
        self.rounds = rounds


# --------------------------------------------------------------------------- ruin & recreate LNS
LNS_DEFAULTS = {
    "avg_removed": 10,        # average number of customers removed per ruin (c-bar)
    "max_string": 10,         # maximum string length (L_max)
    "blink_rate": 0.01,       # probability of skipping an insertion position
    "t_start": 100.0,         # simulated-annealing temperature at start of LNS
    "t_end": 1.0,             # ... and at the deadline (exponential, time-based cooling)
    "insert_neighbors": 40,   # routes considered for reinsertion: those holding one of c's nearest
    "split_rate": 0.5,        # probability of a split-string (instead of plain string) removal
    "split_depth": 0.01,      # stop probability when growing the kept block of a split string
}


class _LNS:
    """Ruin (adjacent string removal) and recreate (greedy insertion with blinks),
    simulated-annealing acceptance, local search applied to every new best."""

    def __init__(self, routes, total, D, d, q, cap, knn_ls, nbr, dl, rng, moves, params, t_best,
                 max_routes=None):
        self.D, self.d, self.q, self.cap, self.dl, self.rng = D, d, q, cap, dl, rng
        self.knn_ls, self.nbr, self.moves, self.p = knn_ls, nbr, moves, params
        self.max_routes = max_routes            # None = unlimited fleet (benchmark)
        self.n_nodes = len(d)
        self._set_current([list(r) for r in routes if r], total)
        self.best_R = [list(r) for r in self.R]
        self.best_total = total if self._fleet_ok(self.R) else math.inf
        self.t_best = t_best
        self.history: List[Tuple[float, int]] = []
        self.iterations = self.accepted = self.new_best = 0

    def _fleet_ok(self, R) -> bool:
        return self.max_routes is None or sum(1 for r in R if r) <= self.max_routes

    def _route_len(self, r):
        d, D = self.d, self.D
        if not r:
            return 0
        s = d[D][r[0]] + d[r[-1]][D]
        for a, b in zip(r, r[1:]):
            s += d[a][b]
        return s

    def _accept(self, R, load, ro, total):
        """Make (R, load, ro) the current solution. Loads and the route index are already up to
        date, so they are only rebuilt when a route was emptied (v3.0)."""
        for r in R:
            if not r:
                self._set_current(R, total)
                return
        self.R, self.load, self.route_of, self.total = R, load, ro, total

    def _set_current(self, R, total):
        self.R = [r for r in R if r]
        self.total = total
        self.load = [sum(self.q[c] for c in r) for r in self.R]
        ro = [-1] * self.n_nodes
        for i, r in enumerate(self.R):
            for c in r:
                ro[c] = i
        self.route_of = ro

    def _ruin(self, R, load, ro):
        p, rng = self.p, self.rng
        avg_card = max(1.0, sum(len(r) for r in R) / max(1, len(R)))
        ls_max = min(float(p["max_string"]), avg_card)
        ks_max = 4.0 * p["avg_removed"] / (1.0 + ls_max) - 1.0
        ks = int(rng.uniform(1.0, ks_max + 1.0))
        seed_c = rng.choice(self.customers)
        removed: List[int] = []
        ruined = set()
        for c in [seed_c] + self.nbr[seed_c]:
            if len(ruined) >= ks:
                break
            ri = ro[c]
            if ri < 0 or ri in ruined:
                continue
            r = R[ri]
            l_max = min(len(r), ls_max)
            l = int(rng.uniform(1.0, l_max + 1.0))
            pos_c = r.index(c)
            m = 0
            if l < len(r) and rng.random() < p["split_rate"]:
                # split string: a string of length l+m around c, of which m consecutive
                # customers are kept and the other l are removed
                m = 1
                while m < len(r) - l and rng.random() > p["split_depth"]:
                    m += 1
            L = l + m
            start = rng.randint(max(0, pos_c - L + 1), min(pos_c, len(r) - L))
            if m:
                keep_at = start + rng.randint(0, l)
                seg = r[start:keep_at] + r[keep_at + m:start + L]
                R[ri] = r[:start] + r[keep_at:keep_at + m] + r[start + L:]
            else:
                seg = r[start:start + l]
                R[ri] = r[:start] + r[start + l:]
            for x in seg:
                ro[x] = -1
                load[ri] -= self.q[x]
            removed.extend(seg)
            ruined.add(ri)
        return removed, ruined

    def _recreate(self, R, load, ro, removed, fresh, route_limit=None):
        """Greedy reinsertion with blinks. ``route_limit`` caps the number of non-empty routes
        (fleet-size scenarios only); returns None if a customer cannot be placed.

        Blinks (each insertion position is skipped with probability ``blink_rate``) are drawn as
        geometric gaps between skipped positions, which gives the same probabilities as one
        random draw per position with far fewer draws (v3.0)."""
        d, D, q, cap, rng = self.d, self.D, self.q, self.cap, self.rng
        rand = rng.random
        blink = self.p["blink_rate"]
        log_keep = math.log(1.0 - blink) if 0.0 < blink < 1.0 else None

        def gap():                                  # positions evaluated before the next blink
            if log_keep is None:
                return 1 << 30 if blink <= 0.0 else 0
            return int(math.log(1.0 - rand()) / log_keep)

        u = rand()
        if u < 4 / 11:
            rng.shuffle(removed)
        elif u < 8 / 11:
            removed.sort(key=lambda c: -q[c])
        elif u < 10 / 11:
            removed.sort(key=lambda c: -d[D][c])
        else:
            removed.sort(key=lambda c: d[D][c])
        cost = 0
        k_ins = self.p["insert_neighbors"]
        nbr = self.nbr
        n_used = sum(1 for r in R if r) if route_limit is not None else 0
        dD = d[D]
        nxt = gap()
        for c in removed:
            qc = q[c]
            dc = d[c]
            if route_limit is None or n_used < route_limit:
                best_cost = dD[c] + dc[D]           # open a new route
            else:
                best_cost = math.inf                # fleet limit reached: no new route
            best_r, best_pos = -1, 0
            cand = {ro[v] for v in nbr[c][:k_ins]}
            cand.discard(-1)
            room = cap - qc
            for ri in cand:
                if load[ri] > room:
                    continue
                r = R[ri]
                prev = D
                dprev = dD
                for pos, x in enumerate(r):
                    if nxt:
                        nxt -= 1
                        delta = dc[prev] + dc[x] - dprev[x]
                        if delta < best_cost:
                            best_cost, best_r, best_pos = delta, ri, pos
                    else:
                        nxt = gap()
                    prev = x
                    dprev = d[x]
                if nxt:
                    nxt -= 1
                    delta = dc[prev] + dc[D] - dprev[D]
                    if delta < best_cost:
                        best_cost, best_r, best_pos = delta, ri, len(r)
                else:
                    nxt = gap()
            if best_r < 0:
                if best_cost == math.inf:
                    return None                     # cannot place c within the fleet limit
                R.append([c])
                load.append(qc)
                best_r = len(R) - 1
                n_used += 1
            else:
                if best_r not in fresh:            # copy-on-write: never mutate the current solution's lists
                    R[best_r] = list(R[best_r])
                    fresh.add(best_r)
                R[best_r].insert(best_pos, c)
                load[best_r] += qc
            ro[c] = best_r
            cost += best_cost
        return cost

    def _polish(self, R):
        ls = _LocalSearch(R, self.D, self.d, self.q, self.cap, self.knn_ls, self.dl, self.rng, self.moves)
        ls.run()
        return [r for r in ls.R if r], ls.total

    def run(self):
        dl, rng, p = self.dl, self.rng, self.p
        self.customers = [c for r in self.R for c in r]
        t0_lns = dl.now()
        span = max(1e-9, (dl.limit - dl.t0) - t0_lns)
        T0, Tf = p["t_start"], p["t_end"]
        mr = self.max_routes
        while not dl.expired():
            self.iterations += 1
            frac = min(1.0, (dl.now() - t0_lns) / span)
            T = T0 * (Tf / T0) ** frac
            if mr is not None and len(self.R) > mr and rng.random() < 0.5:
                self._eliminate_route()           # fleet scenario: try to remove one route
                continue
            R = list(self.R)                      # shallow copy; touched routes are replaced
            load = list(self.load)
            ro = list(self.route_of)
            old_len = {}
            removed, ruined = self._ruin(R, load, ro)
            for ri in ruined:
                old_len[ri] = self._route_len(self.R[ri])
            delta = sum(self._route_len(R[ri]) - old_len[ri] for ri in ruined)
            limit = None if mr is None else max(mr, len(self.R))   # never add routes beyond the limit
            ins = self._recreate(R, load, ro, removed, set(ruined), limit)
            if ins is None:
                continue
            delta += ins
            new_total = self.total + delta
            if new_total < self.total - T * math.log(rng.random() or 1e-300):
                self.accepted += 1
                if new_total < self.best_total and self._fleet_ok(R):
                    polished, ptotal = self._polish(R)
                    self._set_current(polished, ptotal)
                    self.best_R = [list(r) for r in self.R]
                    self.best_total = ptotal
                    self.t_best = dl.now()
                    self.new_best += 1
                    self.history.append((self.t_best, ptotal))
                else:
                    self._accept(R, load, ro, new_total)

    def _eliminate_route(self):
        """Fleet scenarios only: empty one lightly loaded route and reinsert its customers
        into the remaining routes without opening new ones. Accepted whenever it succeeds."""
        rng = self.rng
        picks = [rng.randrange(len(self.R)) for _ in range(3)]
        ri = min(picks, key=lambda i: self.load[i])
        R = list(self.R)
        load = list(self.load)
        ro = list(self.route_of)
        removed = list(R[ri])
        old = self._route_len(R[ri])
        R[ri] = []
        load[ri] = 0
        for x in removed:
            ro[x] = -1
        ins = self._recreate(R, load, ro, removed, {ri}, route_limit=len(self.R) - 1)
        if ins is None:
            return
        new_total = self.total - old + ins
        if self._fleet_ok(R) and new_total < self.best_total:
            polished, ptotal = self._polish(R)
            self._set_current(polished, ptotal)
            self.best_R = [list(r) for r in self.R]
            self.best_total = ptotal
            self.t_best = self.dl.now()
            self.new_best += 1
            self.history.append((self.t_best, ptotal))
        else:
            self._set_current(R, new_total)


# --------------------------------------------------------------------------- public API
def solve(instance: CVRPInstance, time_limit: float = DEFAULT_SETTINGS["time_limit"],
          seed: int = DEFAULT_SETTINGS["seed"], k_neighbors: int = DEFAULT_SETTINGS["k_neighbors"],
          moves: Sequence[str] = DEFAULT_SETTINGS["moves"],
          lns: bool = DEFAULT_SETTINGS["lns"], max_vehicles: int | None = None,
          scenario: Dict | None = None) -> Solution:
    """Solve a CVRP instance from scratch. Returns a :class:`Solution` (node IDs as in the file).

    The returned solution is not marked feasible here; run the independent
    validator on it (the CLI does this).

    ``max_vehicles`` (fleet-size limit) and ``scenario`` (a description of a modified
    operating condition, used only for labelling) are for scenario analysis. With their
    defaults (None) the benchmark behaviour is unchanged.
    """
    t0 = time.perf_counter()
    dl = _Deadline(t0, float(time_limit))
    unknown = set(moves) - set(ALL_MOVES)
    if unknown:
        raise ValueError(f"Unknown move(s): {sorted(unknown)}; choose from {ALL_MOVES}.")
    rng = random.Random(seed)

    # preprocessing (inside the time budget)
    dmat = distance_matrix(instance)
    D = instance.id_to_index[instance.depot]
    n = instance.dimension
    cust = np.array([k for k in range(n) if k != D], dtype=np.int64)
    q = instance.demand_array.tolist()
    cap = instance.capacity
    k = max(1, min(int(k_neighbors), len(cust) - 1)) if len(cust) > 1 else 0
    knn: Dict[int, List[int]] = {}
    if k:
        sub = dmat[np.ix_(cust, cust)].astype(np.float64)
        np.fill_diagonal(sub, np.inf)
        nn = np.argpartition(sub, k - 1, axis=1)[:, :k]
        for row, c in enumerate(cust.tolist()):
            cand = nn[row]
            cand = cand[np.argsort(sub[row, cand], kind="stable")]
            knn[c] = cust[cand].tolist()
    else:
        knn = {int(c): [] for c in cust}
    # longer sorted neighbour lists for the LNS (ruin adjacency and reinsertion candidates)
    m = min(100, len(cust) - 1)
    nbr: Dict[int, List[int]] = {}
    if lns and m > 0:
        sub = dmat[np.ix_(cust, cust)].astype(np.float64)
        np.fill_diagonal(sub, np.inf)
        nn = np.argpartition(sub, m - 1, axis=1)[:, :m] if m < len(cust) - 1 else np.argsort(sub, axis=1)[:, :m]
        for row, c in enumerate(cust.tolist()):
            cand = nn[row]
            cand = cand[np.argsort(sub[row, cand], kind="stable")]
            nbr[c] = cust[cand].tolist()
    t_pre = dl.now()

    # construction
    routes = _clarke_wright(D, cust, dmat, q, cap, dl)
    t_cons = dl.now()
    d = dmat.tolist()

    ls = _LocalSearch(routes, D, d, q, cap, knn, dl, rng, moves)
    construction_obj = ls.total
    history = [(t_cons, construction_obj)]
    ls.t_best = t_cons
    ls.run()
    for h in ls.history:                      # one entry per improving round
        if h[1] < history[-1][1]:
            history.append(h)
    ls_obj = ls.total
    t_best = ls.t_best
    final = [r for r in ls.R if r]
    running = ls.total

    lns_stats = {}
    if lns and nbr and not dl.expired():
        engine = _LNS(final, ls.total, D, d, q, cap, knn, nbr, dl, rng, moves, LNS_DEFAULTS, t_best,
                      max_routes=max_vehicles)
        engine.run()
        history += engine.history
        if engine.best_total < math.inf:
            final = [r for r in engine.best_R if r]
            running = engine.best_total
            t_best = engine.t_best
        else:                                     # no fleet-feasible solution found
            final = [r for r in engine.R if r]
            running = engine.total
            t_best = None
        lns_stats = {"iterations": engine.iterations, "accepted": engine.accepted,
                     "new_best": engine.new_best}

    recomputed = sum(ls._route_len(r) for r in final)
    elapsed = dl.now()

    ids = instance.node_ids
    depot = instance.depot
    out_routes = [[depot, *[ids[c] for c in r], depot] for r in final]
    is_default = (float(time_limit) == DEFAULT_SETTINGS["time_limit"] and seed == 42 and int(k_neighbors) == 20
                  and tuple(moves) == ALL_MOVES and lns and max_vehicles is None)
    settings = {
        "mode": "scenario" if scenario is not None else ("benchmark" if is_default else "custom"),
        "solver_version": SOLVER_VERSION,
        "stop_margin_s": min(STOP_MARGIN, 0.05 * float(time_limit)),
        "scenario": scenario,
        "time_limit": float(time_limit), "seed": seed, "k_neighbors": int(k_neighbors),
        "moves": list(moves), "construction": "clarke_wright_savings",
        "metaheuristic": "ruin_recreate_lns_sa" if lns else None,
        "lns_params": dict(LNS_DEFAULTS) if lns else None,
        "capacity": cap,
        "fleet": "unlimited, homogeneous" if max_vehicles is None else f"at most {int(max_vehicles)} vehicles",
        "max_vehicles": max_vehicles, "objective": "total EUC_2D integer distance",
    }
    stats = {
        "preprocessing_time": round(t_pre, 4),
        "construction_time": round(t_cons, 4),
        "construction_objective": int(construction_obj),
        "local_search_objective": int(ls_obj),
        "moves_applied_initial_ls": dict(ls.counts),
        "lns": lns_stats,
        "local_search_rounds": getattr(ls, "rounds", 0),
        "deadline_hit": dl.hit,
        "stopped_reason": "time limit" if dl.hit else "local optimum",
        "running_total_matches_recomputed": recomputed == running,
        "fleet_limit_met": max_vehicles is None or len(final) <= max_vehicles,
    }
    return Solution(
        instance_name=instance.name,
        routes=out_routes,
        total_distance=int(recomputed),
        elapsed_time=elapsed,
        time_to_best=t_best,
        settings=settings,
        history=history,
        stats=stats,
    )
