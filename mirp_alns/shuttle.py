"""Full-horizon shuttle construction for long horizons.

A used ship pays charter for the whole horizon, so on long horizons a ship cannot be
activated by a sub-MIP that frees it over a short window: a 10-day route never pays for
180 days of charter. This builder gives idle ships whole-horizon routes instead:

  for each idle ship (largest first): repeatedly sail to a producer, load, sail to the
  consumer, discharge, choosing the (producer, consumer) trip with the best margin per day
  against the consumers' remaining horizon demand; keep the ship only if its trips'
  estimated margin covers its charter.

Quantities then come from the exact decoder LP over all ships; ships whose decoded
contribution is negative are made idle again. The ALNS improves the result.
"""

from __future__ import annotations

import math

import numpy as np

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.fastls import min_conflicts
from mirp_alns.network import neighbours
from mirp_alns.routes import IDLE_ROUTE, route_from_calls
from mirp_alns.screen import ship_contribution
from mirp_alns.warpsim import Screen


def _remaining_demand(inst, sol):
    """(consumer, product) -> demand over the horizon not covered by stock or current deliveries."""
    rem = {}
    for c, port in enumerate(inst.ports):
        if port.is_producer:
            continue
        for k, tank in port.tanks.items():
            rem[c, k] = max(0.0, tank.rate_max * inst.horizon - (tank.initial - tank.tank_min))
    for e in (sol.schedule["ships"] if sol is not None else []):
        for call in e["calls"]:
            c = inst.port_index[call["port"]]
            for o in call["operations"]:
                if (c, o["product"]) in rem:
                    rem[c, o["product"]] = max(0.0, rem[c, o["product"]] - o["quantity"])
    return rem


def _supply(inst):
    sup = {}
    for p, port in enumerate(inst.ports):
        if port.is_producer:
            for k, tank in port.tanks.items():
                sup[p, k] = tank.initial - tank.tank_min + tank.rate_max * inst.horizon
    return sup


def _plan_ship(inst, ship, allowed, rem, sup):
    """Greedy shuttle for one ship; returns (calls, estimated margin, deductions)."""
    T = inst.horizon
    ports = inst.ports
    pos, t = inst.port_index[ship.start_port], ship.start_period
    first = ports[pos]
    calls = [{"port": first.name, "arrival": t, "departure": min(T, t + first.min_stay - 1)}]
    t = calls[-1]["departure"]
    margin, taken = 0.0, []
    H = ship.handling_per_period
    while True:
        best = None
        for p in ([pos] if ports[pos].is_producer else []) + sorted(q for q in allowed[pos] if ports[q].is_producer):
            P = ports[p]
            for c in sorted(allowed[p]):
                C = ports[c]
                if C.is_producer or p not in allowed[c]:
                    continue
                prods = [k for k in C.tanks if k in P.tanks and rem.get((c, k), 0) > 1e-6 and sup.get((p, k), 0) > 1e-6]
                if not prods:
                    continue
                qty = min(ship.capacity, sum(min(rem[c, k], sup[p, k]) for k in prods))
                stay_p = min(P.max_stay, max(P.min_stay, math.ceil(qty / H - 1e-9)))
                stay_c = min(C.max_stay, max(C.min_stay, math.ceil(qty / H - 1e-9)))
                qty = min(qty, H * stay_p, H * stay_c)
                here = p == pos
                t_p = t if here else t + inst.travel_time(ship, pos, p)
                dep_p = max(t, calls[-1]["arrival"] + stay_p - 1) if here else t_p + stay_p - 1
                arr_c = dep_p + inst.travel_time(ship, p, c)
                if arr_c + stay_c - 1 > T:
                    continue
                cost = (0 if here else inst.sail_cost(ship, pos, p) + P.port_fee) + inst.sail_cost(ship, p, c) + C.port_fee
                cost += ship.operating_cost * (stay_p + stay_c)
                value = sum(qty * min(rem[c, k], sup[p, k]) / max(1e-9, sum(min(rem[c, kk], sup[p, kk]) for kk in prods))
                            * (C.tanks[k].price - P.tanks[k].price) for k in prods) - cost
                days = arr_c + stay_c - 1 - t
                if value > 0 and (best is None or value / days > best[0]):
                    best = (value / days, p, c, prods, qty, stay_p, stay_c, here, t_p, arr_c, value)
        if best is None:
            break
        _, p, c, prods, qty, stay_p, stay_c, here, t_p, arr_c, value = best
        if here:  # load at the port the ship is already at: lengthen that call
            calls[-1]["departure"] = arr_c - inst.travel_time(ship, p, c)
        else:
            calls.append({"port": ports[p].name, "arrival": t_p, "departure": t_p + stay_p - 1})
        calls.append({"port": ports[c].name, "arrival": arr_c, "departure": arr_c + stay_c - 1})
        total = sum(min(rem[c, k], sup[p, k]) for k in prods)
        for k in prods:
            d = qty * min(rem[c, k], sup[p, k]) / total
            rem[c, k] -= d
            sup[p, k] -= d
            taken.append((c, p, k, d))
        margin += value
        pos, t = c, arr_c + stay_c - 1
    return calls, margin - ship.charter_per_day * T, taken


def build(dec: Decoder, sol: Solution | None, *, k_neighbours: int | None, threads: int | None,
          repair_deadline: float, log=print) -> Solution | None:
    """Add shuttles to the idle ships of `sol`. `sol` may be None when no plan without shuttles is
    feasible (e.g. mandatory production that overflows unless ships lift it); the result is then the
    first feasible plan. An infeasible shuttle plan is then repaired (fastls.min_conflicts) until
    `repair_deadline`; None if that fails too."""
    inst = dec.inst
    allowed = neighbours(inst, k_neighbours)
    rem, sup = _remaining_demand(inst, sol), _supply(inst)
    base = sol.routes if sol is not None else [IDLE_ROUTE.copy() for _ in inst.ships]
    routes = [np.array(r, copy=True) for r in base]
    order = np.argsort([-s.capacity for s in inst.ships], kind="stable")
    used = 0
    for v in order:
        v = int(v)
        if len(routes[v]) > 1:
            continue
        calls, est, taken = _plan_ship(inst, inst.ships[v], allowed, rem, sup)
        if est <= 0 or len(calls) < 3:
            for c, p, k, d in taken:  # give the demand back
                rem[c, k] += d
                sup[p, k] += d
            continue
        try:
            routes[v] = route_from_calls(inst, dec.ix[v], calls, operate=True)
            used += 1
        except Exception as exc:  # a call sequence the sparse network does not contain
            log(f"shuttle: ship {inst.ships[v].name} skipped ({exc!r})")
            for c, p, k, d in taken:
                rem[c, k] += d
                sup[p, k] += d
    log(f"shuttle: {used} ships planned")
    best = sol
    for rnd in range(5):
        new = dec.decode(routes, threads=threads)
        if new is None:
            log("shuttle: decoder found the plan infeasible")
            if best is None:
                best = min_conflicts(dec, Screen(dec, k_neighbours), routes, deadline=repair_deadline,
                                     threads=threads, log=log)
            break
        contrib = ship_contribution(inst, new)
        losers = [v for v in range(len(routes)) if len(routes[v]) > 1 and contrib[v] < 0 and len(base[v]) <= 1]
        log(f"shuttle round {rnd}: profit {new.profit:.1f}, {len(losers)} loss-making ships")
        if best is None or new.profit > best.profit:
            best = new
        if not losers:
            break
        for v in losers:
            routes[v] = IDLE_ROUTE.copy()
    # operate only where the LP moved cargo: drops operating costs of empty periods
    if best is None:
        return None
    calls = {e["ship"]: e["calls"] for e in best.schedule["ships"]}
    lean = dec.decode([route_from_calls(inst, dec.ix[v], calls.get(s.name, []), operate=True)
                       for v, s in enumerate(inst.ships)], threads=threads)
    if lean is not None and lean.profit > best.profit:
        log(f"shuttle: operate-only-when-moving {best.profit:.1f} -> {lean.profit:.1f}")
        best = lean
    return best
