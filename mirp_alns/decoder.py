"""Exact decoder: optimal quantities for fixed routes (Variation B master, routes fixed).

A route fixes the ship's path *and* the periods in which it operates (operate
vs pass arc at each stay). With every route fixed the monolith is a pure LP: quantities, ship loads, inventories, production and
sales. It is solved on the GPU with cuOpt PDLP + crossover (vertex-exact, exp 012); decode_many
solves several plans' LPs concurrently (exp 014).
The returned profit is recomputed from the cleaned schedule with the same rules
verify.py applies (operating cost only for periods that move cargo), so it is the
number verify.py will report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mirp_alns.instance import Instance
from mirp_alns.lp import solve_cuopt, solve_lp_blocks, solve_lps
from mirp_alns.monolith import Monolith, build_monolith, extract_schedule
from mirp_alns.network import build_network
from mirp_alns.routes import NetIndex, decoder_mask

QTY_EPS = 1e-7


@dataclass
class Solution:
    routes: list[np.ndarray]
    profit: float
    schedule: dict
    duals: dict | None = None  # (p, k, t) -> inventory balance dual (LP, minimisation sign)

    def key(self) -> tuple:
        return tuple(tuple(int(a) for a in r) for r in self.routes)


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


def clean_schedule(sched: dict) -> dict:
    for entry in sched["ships"]:
        for call in entry["calls"]:
            call["operations"] = [o for o in call["operations"] if o["quantity"] > QTY_EPS]
    return sched


# The decoder LP runs on the GPU: PDLP, then crossover to an exact vertex solution. Plain PDLP
# (tolerance ~1e-4) gives plans the verifier rejects (handling limits exceeded by ~5e-4 kt); with
# crossover every plan verified and profit matched or beat CPU dual simplex (exp 012).
LP_METHOD = 1  # cuOpt: 0 concurrent, 1 PDLP, 2 dual simplex (CPU), 3 barrier
LP_EXTRA = {"crossover": True}
LP_TIME_LIMIT = 120.0
LP_WORKERS = 8  # LPs solved at once by decode_many


class Decoder:
    def __init__(self, inst: Instance, nets=None, k_neighbours: int | None = None):
        self.inst = inst
        self.nets = nets or [build_network(inst, s, k_neighbours) for s in inst.ships]
        self.ix = [NetIndex(n, inst.horizon) for n in self.nets]
        self.calls = 0
        self.seconds = 0.0
        self._cache: dict[tuple, Solution] = {}
        self.block_calls = 0
        self.block_seconds = 0.0

    def model(self, routes: list[np.ndarray]) -> Monolith:
        masks = {v: decoder_mask(self.ix[v], r) for v, r in enumerate(routes)}
        return build_monolith(self.inst, self.nets, arc_mask=masks, relax=True)

    def decode(self, routes: list[np.ndarray], threads: int | None = None) -> Solution | None:
        return self.decode_many([routes], threads=threads)[0]

    def decode_many(self, routes_list: list[list[np.ndarray]], threads: int | None = None,
                    workers: int = LP_WORKERS) -> list[Solution | None]:
        """Decode several plans; their LPs are solved concurrently (small PDLP solves are latency
        bound, so 8 at once give ~2.5x the throughput of one at a time, exp 014)."""
        keys = [tuple(tuple(int(a) for a in r) for r in routes) for routes in routes_list]
        out: list[Solution | None] = [self._cache.get(k) for k in keys]
        todo = [i for i, hit in enumerate(out) if hit is None]
        if not todo:
            return out
        models = [self.model(routes_list[i]) for i in todo]
        if len(models) == 1:
            results = [solve_cuopt(models[0].b, time_limit=LP_TIME_LIMIT, method=LP_METHOD, extra=LP_EXTRA,
                                   want_duals=True, threads=threads)]
        else:
            results = solve_lps([m.b for m in models], time_limit=LP_TIME_LIMIT, method=LP_METHOD, extra=LP_EXTRA,
                                threads=threads, want_duals=True, workers=workers)
        for i, m, res in zip(todo, models, results):
            self.calls += 1
            self.seconds += res.seconds / max(1, min(workers, len(models)))  # wall-clock share
            out[i] = self._finish(routes_list[i], keys[i], m, res)
        return out

    def estimate_many(self, routes_list: list[list[np.ndarray]], threads: int | None = None) -> list[float | None] | None:
        """Approximate profits of several plans from ONE block-diagonal PDLP solve without crossover
        (about 1e-5 relative, exp 014): good for ranking, not for accepting (not vertex-exact).
        None if the stacked LP failed as a whole (e.g. one plan infeasible)."""
        models = [self.model(r) for r in routes_list]
        results = solve_lp_blocks([m.b for m in models], time_limit=LP_TIME_LIMIT, method=LP_METHOD, threads=threads)
        self.block_calls += 1
        self.block_seconds += results[0].seconds if results else 0.0
        if not results or results[0].x is None:
            return None
        return [schedule_profit(self.inst, clean_schedule(extract_schedule(m, r.x, tol=1e-4)))
                for m, r in zip(models, results)]

    def _finish(self, routes, key, m: Monolith, res) -> Solution | None:
        if res.x is None or "Optimal" not in res.status:
            return None
        sched = clean_schedule(extract_schedule(m, res.x, tol=QTY_EPS))
        duals = None
        if res.duals is not None and len(res.duals) == len(m.b.rlo):
            duals = {key_: float(res.duals[r]) for key_, r in m.inv_row.items()}
        sol = Solution([np.asarray(r) for r in routes], schedule_profit(self.inst, sched), sched, duals)
        if len(self._cache) > 5000:
            self._cache.clear()
        self._cache[key] = sol
        return sol
