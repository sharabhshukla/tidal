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
from mirp_alns.network import IDLE_ROUTE, route_from_calls
from mirp_alns.warpsim import Screen


def _contribution(inst, sol) -> np.ndarray:
    """Per ship: cargo value moved (discharges at sale price - loads at purchase price) minus own costs.
    Idle ships score 0."""
    out = np.zeros(len(inst.ships))
    for entry in sol.schedule["ships"]:
        v = inst.ship_index[entry["ship"]]
        ship, calls = inst.ships[v], entry["calls"]
        if not calls:
            continue
        val = -inst.route_cost(ship, [inst.port_index[c["port"]] for c in calls])
        periods = set()
        for call in calls:
            port = inst.ports[inst.port_index[call["port"]]]
            for o in call["operations"]:
                price = port.tanks[o["product"]].price
                val += o["quantity"] * (price if not port.is_producer else -price)
                periods.add(o["period"])
        out[v] = val - ship.operating_cost * len(periods)
    return out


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
                avail = {k: min(rem[c, k], sup[p, k]) for k in prods}
                total = sum(avail.values())
                qty = min(ship.capacity, total)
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
                cargo = {k: qty * a / total for k, a in avail.items()}
                value = sum(q * (C.tanks[k].price - P.tanks[k].price) for k, q in cargo.items()) - cost
                days = arr_c + stay_c - 1 - t
                if value > 0 and (best is None or value / days > best[0]):
                    best = (value / days, p, c, cargo, stay_p, stay_c, here, t_p, arr_c, value)
        if best is None:
            break
        _, p, c, cargo, stay_p, stay_c, here, t_p, arr_c, value = best
        if here:  # load at the port the ship is already at: lengthen that call
            calls[-1]["departure"] = arr_c - inst.travel_time(ship, p, c)
        else:
            calls.append({"port": ports[p].name, "arrival": t_p, "departure": t_p + stay_p - 1})
        calls.append({"port": ports[c].name, "arrival": arr_c, "departure": arr_c + stay_c - 1})
        for k, q in cargo.items():
            rem[c, k] -= q
            sup[p, k] -= q
            taken.append((c, p, k, q))
        margin += value
        pos, t = c, arr_c + stay_c - 1
    return calls, margin - ship.charter_per_day * T, taken


def build(dec: Decoder, sol: Solution | None, *, threads: int | None, repair_deadline: float, log) -> Solution | None:
    """Add shuttles to the idle ships of `sol`. `sol` may be None when no plan without shuttles is
    feasible (e.g. mandatory production that overflows unless ships lift it); the result is then the
    first feasible plan. An infeasible shuttle plan is then repaired (fastls.min_conflicts) until
    `repair_deadline`; None if that fails too."""
    inst = dec.inst
    allowed = dec.allowed
    rem, sup = _remaining_demand(inst, sol), _supply(inst)
    base = sol.routes if sol is not None else [IDLE_ROUTE] * len(inst.ships)
    routes = list(base)
    used = 0
    for v in sorted(range(len(routes)), key=lambda v: -inst.ships[v].capacity):
        if len(routes[v]) > 1:
            continue
        calls, est, taken = _plan_ship(inst, inst.ships[v], allowed, rem, sup)
        if est > 0 and len(calls) >= 3:
            try:
                routes[v] = route_from_calls(inst, dec.ix[v], calls)
                used += 1
                continue
            except KeyError as exc:  # a call sequence the sparse network does not contain
                log(f"shuttle: ship {inst.ships[v].name} skipped ({exc!r})")
        for c, p, k, q in taken:  # the ship stays idle: give the demand back
            rem[c, k] += q
            sup[p, k] += q
    log(f"shuttle: {used} ships planned")
    best = sol
    for rnd in range(5):
        new = dec.decode(routes, threads=threads)
        if new is None:
            log("shuttle: decoder found the plan infeasible")
            if best is None:
                best = min_conflicts(dec, Screen(dec), routes, deadline=repair_deadline,
                                     threads=threads, log=log)
            break
        contrib = _contribution(inst, new)
        losers = [v for v in range(len(routes)) if len(routes[v]) > 1 and contrib[v] < 0 and len(base[v]) <= 1]
        log(f"shuttle round {rnd}: profit {new.profit:.1f}, {len(losers)} loss-making ships")
        if best is None or new.profit > best.profit:
            best = new
        if not losers:
            break
        for v in losers:
            routes[v] = IDLE_ROUTE
    if best is None:
        return None
    # operate only where the LP moved cargo: drops operating costs of empty periods
    lean = dec.from_schedule(best.schedule, threads)
    if lean is not None and lean.profit > best.profit:
        log(f"shuttle: operate-only-when-moving {best.profit:.1f} -> {lean.profit:.1f}")
        best = lean
    return best
