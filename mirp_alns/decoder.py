"""Exact decoder: optimal quantities for fixed routes (Variation B master, routes fixed).

A route fixes the ship's path *and* the periods in which it operates (operate
vs pass arc at each stay). With every route fixed the monolith is a pure LP:
quantities, ship loads, inventories, production and sales. It is solved on the
GPU with cuOpt PDLP + crossover (vertex-exact); decode_many solves several
plans' LPs concurrently.
The returned profit is recomputed from the schedule with the same rules
verify.py applies (operating cost only for periods that move cargo), so it is the
number verify.py will report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mirp_alns.instance import Instance
from mirp_alns.lp import solve_lps
from mirp_alns.monolith import Monolith, build_monolith, extract_schedule
from mirp_alns.network import NetIndex, build_network, neighbours, route_from_calls

QTY_EPS = 1e-7


@dataclass
class Solution:
    routes: list[np.ndarray]
    profit: float
    schedule: dict


def schedule_profit(inst: Instance, sched: dict) -> float:
    """Profit by verify.py's rules (no feasibility checks)."""
    T = inst.horizon
    profit = 0.0
    ships = {s.name: s for s in inst.ships}
    for entry in sched["ships"]:
        calls = entry["calls"]
        if not calls:
            continue
        ship = ships[entry["ship"]]
        profit -= ship.charter_per_day * T
        for prev, call in zip(calls, calls[1:]):
            i, j = inst.port_index[prev["port"]], inst.port_index[call["port"]]
            profit -= inst.sail_cost(ship, i, j) + inst.ports[j].port_fee
        periods = {o["period"] for c in calls for o in c["operations"] if o["quantity"] > 1e-4}
        profit -= ship.operating_cost * len(periods)
    for port in inst.ports:
        for k, tank in port.tanks.items():
            total = sum(sched["port_rates"][port.name][k])
            profit += total * (tank.price if not port.is_producer else -tank.price)
    return profit


# The decoder LP runs on the GPU: PDLP, then crossover to an exact vertex solution. Plain PDLP
# (tolerance ~1e-4) gives plans the verifier rejects (handling limits exceeded by ~5e-4 kt); with
# crossover every plan verified and profit matched or beat CPU dual simplex.
LP_METHOD = 1  # cuOpt: 0 concurrent, 1 PDLP, 2 dual simplex (CPU), 3 barrier
LP_EXTRA = {"crossover": True}
LP_TIME_LIMIT = 120.0
LP_WORKERS = 8  # LPs solved at once by decode_many
EXACT_DECODE_BELOW = 1.0  # s: while the mean full-plan LP is this cheap, every ALNS repair is re-decoded
#                           by it; otherwise repairs are stitched from the sub-MIP's own quantities


class Decoder:
    def __init__(self, inst: Instance, k_neighbours: int | None = None):
        self.inst = inst
        self.allowed = neighbours(inst, k_neighbours)  # sailing destinations per port
        self.nets = [build_network(inst, s, self.allowed) for s in inst.ships]
        self.ix = [NetIndex(n, inst.horizon) for n in self.nets]
        self.calls = 0
        self.seconds = 0.0
        self._cache: dict[tuple, Solution] = {}

    def exact_is_cheap(self) -> bool:
        return self.seconds / max(1, self.calls) < EXACT_DECODE_BELOW

    def from_schedule(self, sched: dict, threads: int | None = None) -> Solution | None:
        """Re-decode the routes (with their operating periods) of a schedule, e.g. yesterday's plan.
        None if a route is not in the ship networks or the plan is infeasible."""
        calls = {e["ship"]: e["calls"] for e in sched["ships"]}
        try:
            routes = [route_from_calls(self.inst, self.ix[v], calls.get(s.name, []))
                      for v, s in enumerate(self.inst.ships)]
        except KeyError:
            return None
        return self.decode(routes, threads=threads)

    def model(self, routes: list[np.ndarray]) -> Monolith:
        masks = {}
        for v, route in enumerate(routes):
            masks[v] = np.zeros(self.nets[v].n_arcs, dtype=bool)
            masks[v][route] = True
        return build_monolith(self.inst, self.nets, arc_mask=masks, relax=True)

    def decode(self, routes: list[np.ndarray], threads: int | None = None) -> Solution | None:
        return self.decode_many([routes], threads=threads)[0]

    def decode_many(self, routes_list: list[list[np.ndarray]], threads: int | None = None) -> list[Solution | None]:
        """Decode several plans; their LPs are solved concurrently (lp.solve_lps)."""
        keys = [tuple(tuple(int(a) for a in r) for r in routes) for routes in routes_list]
        out: list[Solution | None] = [self._cache.get(k) for k in keys]
        todo = [i for i, hit in enumerate(out) if hit is None]
        if not todo:
            return out
        models = [self.model(routes_list[i]) for i in todo]
        results = solve_lps([m.b for m in models], time_limit=LP_TIME_LIMIT, method=LP_METHOD, extra=LP_EXTRA,
                            threads=threads, workers=LP_WORKERS)
        for i, m, res in zip(todo, models, results):
            self.calls += 1
            self.seconds += res.seconds / min(LP_WORKERS, len(models))  # share of the wall-clock time
            if res.x is None or "Optimal" not in res.status:
                continue  # infeasible routes
            if len(self._cache) > 5000:
                self._cache.clear()
            out[i] = self._cache[keys[i]] = self._solution(routes_list[i], m, res.x)
        return out

    def _solution(self, routes, m: Monolith, x: np.ndarray) -> Solution:
        sched = extract_schedule(m, x, tol=QTY_EPS)
        return Solution(list(routes), schedule_profit(self.inst, sched), sched)
