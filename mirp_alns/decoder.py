"""Exact decoder: with every route (path and operating periods) fixed, the model is an LP, solved on the
GPU by cuOpt PDLP + crossover, several plans at once. Profit is recomputed by verify.py's rules."""

from dataclasses import dataclass

import numpy as np

from mirp_alns.instance import Instance
from mirp_alns.lp import LP_WORKERS, solve_lps
from mirp_alns.monolith import build_monolith, extract_schedule
from mirp_alns.network import build_network, calls_of, neighbours, route_from_calls

K_NEIGHBOURS = 8  # sailing restricted to the 8 nearest ports + 2 nearest producers
EXACT_DECODE_BELOW = 1.0  # s: while the mean full-plan LP is this cheap, every ALNS repair is re-decoded
#                           by it; otherwise repairs are stitched from the sub-MIP's own quantities


@dataclass
class Solution:
    routes: list[np.ndarray]
    profit: float
    schedule: dict


def schedule_profit(inst: Instance, sched: dict) -> float:
    """Profit by verify.py's rules (no feasibility checks)."""
    profit = 0.0
    for entry in sched["ships"]:
        calls = entry["calls"]
        if not calls:
            continue
        ship = inst.ships[inst.ship_index[entry["ship"]]]
        profit -= ship.charter_per_day * inst.horizon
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


class Decoder:
    def __init__(self, inst: Instance):
        self.inst = inst
        self.allowed = neighbours(inst, K_NEIGHBOURS)  # sailing destinations per port
        self.nets = [build_network(inst, s, self.allowed) for s in inst.ships]
        self.calls = 0
        self.seconds = 0.0
        self._cache: dict[tuple, Solution] = {}

    def exact_is_cheap(self) -> bool:
        return self.seconds / max(1, self.calls) < EXACT_DECODE_BELOW

    def visits(self, routes) -> list[list[tuple[int, int, int]]]:
        """(port, arrival, departure) per call, per ship."""
        return [calls_of(n, r) for n, r in zip(self.nets, routes)]

    def from_schedule(self, sched: dict, threads: int | None = None) -> Solution | None:
        """Re-decode the routes (with their operating periods) of a schedule, e.g. yesterday's plan.
        None if a route is not in the ship networks or the plan is infeasible."""
        calls = {e["ship"]: e["calls"] for e in sched["ships"]}
        try:
            routes = [route_from_calls(self.inst, n, calls.get(s.name, [])) for n, s in zip(self.nets, self.inst.ships)]
        except KeyError:
            return None
        return self.decode(routes, threads=threads)

    def decode(self, routes: list[np.ndarray], threads: int | None = None) -> Solution | None:
        return self.decode_many([routes], threads=threads)[0]

    def decode_many(self, routes_list: list[list[np.ndarray]], threads: int | None = None) -> list[Solution | None]:
        """Decode several plans; their LPs are solved concurrently."""
        keys = [tuple(tuple(r.tolist()) for r in routes) for routes in routes_list]
        out: list[Solution | None] = [self._cache.get(k) for k in keys]
        todo = [i for i, hit in enumerate(out) if hit is None]
        if not todo:
            return out
        models = []
        for i in todo:
            masks = {}
            for v, route in enumerate(routes_list[i]):
                masks[v] = np.zeros(self.nets[v].n_arcs, dtype=bool)
                masks[v][route] = True
            models.append(build_monolith(self.inst, self.nets, arc_mask=masks, relax=True))
        for i, m, res in zip(todo, models, solve_lps([m.b for m in models], threads=threads)):
            self.calls += 1
            self.seconds += res.seconds / min(LP_WORKERS, len(models))  # share of the wall-clock time
            if res.x is None or "Optimal" not in res.status:
                continue  # infeasible routes
            if len(self._cache) > 5000:
                self._cache.clear()
            sched = extract_schedule(m, res.x)
            out[i] = self._cache[keys[i]] = Solution(list(routes_list[i]), schedule_profit(self.inst, sched), sched)
        return out
