"""Time-restricted repair sub-MIP: model only periods [ta, tb] of the neighbourhood.

Everything before ta and after tb is the current solution, held fixed:
  * inventories and ship loads at ta-1 are constants (simulated from the schedule);
  * quantities and production/sales outside [ta, tb] are constants; feasibility of the
    fixed future is kept by exact interval constraints on inventories and loads at tb:
        I_tb in [tank_min - min_t F(t), tank_max - max_t F(t)]   (F = fixed future net flow)
        l_k,tb >= max_t(-C_k(t)),  sum_k l_k,tb <= cap - max_t sum_k C_k(t)
  * ship arcs outside [ta, tb] are the current route; free ships may re-route inside their
    window and reconnect to their route at a vertex inside [ta, tb]; a free ship may end its
    route inside the window only if its current route already ends there.
Fixed ships keep their path but may switch operating periods inside [ta, tb]. The result's
routes are re-decoded over the whole horizon by the exact LP, which can only improve on them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mirp_alns.decoder import QTY_EPS, Decoder, Solution, clean_schedule, schedule_profit
from mirp_alns.lp import Builder, solve_cuopt
from mirp_alns.network import IDLE, OPERATE, TERMINATE
from mirp_alns.routes import calls_of, window_mask

INF = float("inf")


@dataclass
class Neighbourhood:
    """Ships to free and the time window [t1, t2] to re-plan them in."""
    ships: tuple[int, ...]
    t1: int
    t2: int
    tag: str = ""
LOOKBACK = 3  # periods before the earliest window start that are modelled
LOOKAHEAD = 5  # periods after the latest window end that are modelled
EXACT_DECODE_BELOW = 1.0  # s: re-decode every repair with the full-plan LP while it is this cheap;
#                           otherwise the plan is stitched from the sub-MIP's own quantities
SLACK = 1e-6  # widening of the end-of-window intervals: they can be tight to ~1e-7 (LP rounding)


def _route_end(dec: Decoder, v: int, route) -> int:
    net = dec.nets[v]
    if len(route) <= 1:
        return net.ship.start_period
    return int(dec.ix[v].vertex_time[net.tail[route[-1]]])


def _schedule_flows(inst, sched):
    """ship delta[v][(k, t)] (+load/-discharge), port flow[(p, k, t)] (+into tank), ops[v][(p, k, t)]."""
    delta = [dict() for _ in inst.ships]
    flow, ops = {}, [dict() for _ in inst.ships]
    for e in sched["ships"]:
        v = inst.ship_index[e["ship"]]
        for c in e["calls"]:
            p = inst.port_index[c["port"]]
            prod = inst.ports[p].is_producer
            for o in c["operations"]:
                k, t, qty = o["product"], o["period"], o["quantity"]
                delta[v][k, t] = delta[v].get((k, t), 0.0) + (qty if prod else -qty)
                flow[p, k, t] = flow.get((p, k, t), 0.0) + (-qty if prod else qty)
                ops[v][p, k, t] = qty
    return delta, flow, ops


def _times(dec: Decoder, v: int):
    cache = dec.__dict__.setdefault("_tw_times", {})
    if v not in cache:
        net, vt = dec.nets[v], dec.ix[v].vertex_time
        cache[v] = (vt[net.tail], vt[net.head])
    return cache[v]


def _stays_in(dec: Decoder, v: int, route, ta: int, tb: int) -> bool:
    net = dec.nets[v]
    s = net.state_of_arc[route]
    s = s[s >= 0]
    return bool(s.size) and any(ta <= net.states[int(i)][1] <= tb for i in s)


def build(dec: Decoder, sol: Solution, free: dict[int, tuple[int, int]]):
    inst = dec.inst
    T = inst.horizon
    ta = max(1, min(t1 for t1, _ in free.values()) - LOOKBACK)
    tb = min(T, max(t2 for _, t2 in free.values()) + LOOKAHEAD)
    delta, flow, ops_now = _schedule_flows(inst, sol.schedule)
    b = Builder()
    xs, q, port_q, rate = [], {}, {}, {}
    x0 = []  # (var, value)

    def var(lb, ub, obj=0.0, integer=False, start=0.0):
        j = b.var(lb, ub, obj, integer)
        x0.append((j, start))
        return j

    for v, (ship, net) in enumerate(zip(inst.ships, dec.nets)):
        ix = dec.ix[v]
        route = sol.routes[v]
        if v not in free and not _stays_in(dec, v, route, ta, tb):
            xs.append(None)  # no port stay in [ta, tb]: the ship is a constant of this sub-MIP
            continue
        tt, ht = _times(dec, v)
        on_route = np.zeros(net.n_arcs, dtype=bool)
        on_route[route] = True
        if v in free:
            t1, t2 = free[v]
            mask = window_mask(ix, route, t1, t2, T)
            extra = mask & ~on_route
            ends_inside = _route_end(dec, v, route) <= t2
            at_source = net.tail == net.source
            ok = ((tt >= ta) | (at_source & (ta <= ship.start_period))) & (ht <= tb)
            ok |= (net.head == net.sink) & ends_inside & (tt >= ta)
            if not ends_inside:  # the fixed route continues after the window: no early end
                ok &= (net.kind != IDLE) & (net.kind != TERMINATE)
            mask = on_route | (extra & ok)
        else:
            mask = on_route.copy()
            for a in route:
                s = int(net.state_of_arc[a])
                if s >= 0 and ta <= net.states[s][1] <= tb:
                    mask[ix.stay_arcs[s]] = True
        keep = np.flatnonzero(mask)
        xi = np.full(net.n_arcs, -1)
        outside = (ht < ta) | (tt > tb)
        for a in keep:
            fixed = 1.0 if on_route[a] and outside[a] else 0.0  # route arcs outside the window are constants
            xi[a] = var(fixed, 1.0, float(net.cost[a]), True, 1.0 if on_route[a] else 0.0)
        xs.append(xi)
        coef = {}
        for a in keep:
            coef.setdefault(int(net.tail[a]), []).append((int(xi[a]), 1.0))
            coef.setdefault(int(net.head[a]), []).append((int(xi[a]), -1.0))
        for vertex, items in coef.items():
            rhs = 1.0 if vertex == net.source else -1.0 if vertex == net.sink else 0.0
            b.row(items, rhs, rhs)
        # quantities only for operate arcs inside [ta, tb]
        opsg = {}
        for a in keep:
            if net.kind[a] == OPERATE:
                p, t, _ = net.states[net.state_of_arc[a]]
                if ta <= t <= tb:
                    opsg.setdefault((p, t), []).append(int(xi[a]))
        terms = {}
        for (p, t), arcs in opsg.items():
            port = inst.ports[p]
            items = [(a, -ship.handling_per_period) for a in arcs]
            for k in port.tanks:
                j = var(0.0, ship.handling_per_period, start=ops_now[v].get((p, k, t), 0.0))
                q[v, p, k, t] = j
                items.append((j, 1.0))
                port_q.setdefault((p, k, t), []).append(j)
                terms.setdefault((k, t), []).append((j, 1.0 if port.is_producer else -1.0))
            b.row(items, -INF, 0.0)
        # loads on [ta, tb] with fixed start and an exact interval at tb for the fixed future
        start_t = max(ta, ship.start_period)
        level = {k: ship.initial_load.get(k, 0.0) + sum(delta[v].get((k, t), 0.0) for t in range(ship.start_period, start_t))
                 for k in inst.products}
        loadv = {}
        for k in inst.products:
            run = level[k]
            for t in range(start_t, tb + 1):
                run += delta[v].get((k, t), 0.0)
                loadv[k, t] = var(0.0, ship.capacity, start=max(0.0, run))
            for t in range(start_t, tb + 1):
                items = [(loadv[k, t], 1.0)] + [(j, -c) for j, c in terms.get((k, t), [])]
                rhs = level[k] if t == start_t else 0.0
                if t > start_t:
                    items.append((loadv[k, t - 1], -1.0))
                b.row(items, rhs, rhs)
        for t in range(start_t, tb + 1):
            b.row([(loadv[k, t], 1.0) for k in inst.products], -INF, ship.capacity)
        if tb < T and start_t <= tb:
            cum = {k: 0.0 for k in inst.products}
            need = {k: 0.0 for k in inst.products}
            peak = 0.0
            for t in range(tb + 1, T + 1):
                for k in inst.products:
                    cum[k] += delta[v].get((k, t), 0.0)
                    need[k] = max(need[k], -cum[k])
                peak = max(peak, sum(cum.values()))
            for k in inst.products:
                if need[k] > 0:
                    b.row([(loadv[k, tb], 1.0)], need[k] - SLACK, INF)
            b.row([(loadv[k, tb], 1.0) for k in inst.products], -INF, ship.capacity - peak + SLACK)

    for p, port in enumerate(inst.ports):
        sign = 1.0 if port.is_producer else -1.0
        for k, tank in port.tanks.items():
            rates = sol.schedule["port_rates"][port.name][k]
            level = tank.initial + sum(sign * rates[t - 1] + flow.get((p, k, t), 0.0) for t in range(1, ta))
            lo, hi = tank.tank_min, tank.tank_max
            if tb < T:
                F, fmin, fmax = 0.0, 0.0, 0.0
                for t in range(tb + 1, T + 1):
                    F += sign * rates[t - 1] + flow.get((p, k, t), 0.0)
                    fmin, fmax = min(fmin, F), max(fmax, F)
                lo, hi = max(lo, tank.tank_min - fmin) - SLACK, min(hi, tank.tank_max - fmax) + SLACK
            prev, run = None, level
            for t in range(ta, tb + 1):
                run += sign * rates[t - 1] + flow.get((p, k, t), 0.0)
                last = t == tb
                inv = var(lo if last else tank.tank_min, hi if last else tank.tank_max,
                          start=min(max(run, lo if last else tank.tank_min), hi if last else tank.tank_max))
                r = var(tank.rate_min, tank.rate_max, tank.price if port.is_producer else -tank.price,
                        start=rates[t - 1])
                rate[p, k, t] = r
                # producer: I_t = I_t-1 + g - loads ; consumer: I_t = I_t-1 - s + discharges
                items = [(inv, 1.0), (r, -sign)] + [(j, sign) for j in port_q.get((p, k, t), [])]
                if prev is not None:
                    items.append((prev, -1.0))
                b.row(items, level if prev is None else 0.0, level if prev is None else 0.0)
                prev = inv
    x = np.zeros(b.n_vars)
    for j, val in x0:
        x[j] = val
    x = np.clip(x, b.lb, b.ub)
    return b, xs, x, (ta, tb), q, rate


def routes_from_x(dec: Decoder, xs, x, old) -> list[np.ndarray]:
    routes = []
    for v, net in enumerate(dec.nets):
        if xs[v] is None:
            routes.append(old[v])
            continue
        on = xs[v] >= 0
        val = np.zeros(net.n_arcs)
        val[on] = x[xs[v][on]]
        nxt = {}
        for a in np.flatnonzero(val > 0.5):
            nxt.setdefault(int(net.tail[a]), int(a))
        path, vertex = [], net.source
        while vertex != net.sink:
            a = nxt[vertex]
            path.append(a)
            vertex = int(net.head[a])
        routes.append(np.array(path))
    return routes


def repair(dec: Decoder, sol: Solution, nb, *, seed: int, threads: int | None, time_limit: float,
           presolve: int = 0):
    free = {}
    for v in nb.ships:
        t1 = min(nb.t1, _route_end(dec, v, sol.routes[v]))
        free[v] = (t1, min(nb.t2, t1 + (nb.t2 - nb.t1)))
    b, xs, x0, (ta, tb), q, rate = build(dec, sol, free)
    res = solve_cuopt(b, time_limit=time_limit, seed=seed, threads=threads, deterministic=False, x0=x0,
                      callback=False, extra={"presolve": presolve})
    info = dict(status=res.status, seconds=res.seconds, n_bin=b.vtype.count("I"), range=(ta, tb))
    if res.x is None:
        return None, info
    routes = routes_from_x(dec, xs, res.x, sol.routes)
    if dec.calls == 0 or dec.seconds / dec.calls < EXACT_DECODE_BELOW:
        return dec.decode(routes, threads=threads), info
    return stitch(dec, sol, routes, res.x, xs, q, rate, ta, tb), info


def stitch(dec: Decoder, sol: Solution, routes, x, xs, q, rate, ta: int, tb: int) -> Solution:
    """The new plan without the full-plan LP: the current plan outside [ta, tb] (and for ships not in
    the sub-MIP), the sub-MIP's quantities and rates inside it. Feasible by the sub-MIP's constraints."""
    inst = dec.inst
    old = {e["ship"]: e for e in sol.schedule["ships"]}
    ships = []
    for v, ship in enumerate(inst.ships):
        if xs[v] is None:
            ships.append(old.get(ship.name, {"ship": ship.name, "calls": []}))
            continue
        keep = {}
        for c in old.get(ship.name, {"calls": []})["calls"]:
            p = inst.port_index[c["port"]]
            for o in c["operations"]:
                if not ta <= o["period"] <= tb:
                    keep[p, o["product"], o["period"]] = o["quantity"]
        calls = []
        for p, t1, t2 in calls_of(inst, dec.nets[v], routes[v]):
            ops = []
            for t in range(t1, t2 + 1):
                for k in inst.ports[p].tanks:
                    j = q.get((v, p, k, t))
                    val = float(x[j]) if j is not None and ta <= t <= tb else keep.get((p, k, t), 0.0)
                    if val > QTY_EPS:
                        ops.append({"period": t, "product": k, "quantity": val})
            calls.append({"port": inst.ports[p].name, "arrival": t1, "departure": t2, "operations": ops})
        ships.append({"ship": ship.name, "calls": calls})
    port_rates = {}
    for p, port in enumerate(inst.ports):
        port_rates[port.name] = {}
        for k, vals in sol.schedule["port_rates"][port.name].items():
            vals = list(vals)
            for t in range(ta, tb + 1):
                vals[t - 1] = float(x[rate[p, k, t]])
            port_rates[port.name][k] = vals
    sched = clean_schedule({"instance": sol.schedule.get("instance"), "ships": ships, "port_rates": port_rates})
    return Solution([np.asarray(r) for r in routes], schedule_profit(inst, sched), sched, None)


__all__ = ["Neighbourhood", "build", "repair", "stitch"]
