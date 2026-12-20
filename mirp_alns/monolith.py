"""Compact arc-flow MILP (the "monolith") for the multi-product MIRP.

Over the instance's product set:

  min  sum_v sum_a c_a x_a + sum_{p prod, k, t} price g_pkt - sum_{p cons, k, t} price s_pkt
  s.t. x^v is a unit source-sink flow in G_v                         (flow)
       sum_k q_vpkt <= H_v * sum_{operate arcs at (p,t)} x_a          (handling)
       l_vkt = l_vk,t-1 + sum_{p prod} q_vpkt - sum_{p cons} q_vpkt   (ship load)
       sum_k l_vkt <= Q_v                                             (shared capacity)
       I_pkt = I_pk,t-1 + g_pkt - sum_v q_vpkt     (producer)        (inventory)
       I_pkt = I_pk,t-1 - s_pkt + sum_v q_vpkt     (consumer)
       I in [tank_min, tank_max], g in [0, rate_max], s in [rate_min, rate_max]
       x binary, q, l >= 0

`arc_mask[v]` keeps only those arcs of ship v (the decoder fixes routes this way).
"""

from dataclasses import dataclass

import numpy as np

from mirp_alns.instance import Instance
from mirp_alns.lp import Builder
from mirp_alns.network import OPERATE, ShipNetwork

INF = float("inf")
QTY_EPS = 1e-7  # smaller quantities are left out of schedules


@dataclass
class Monolith:
    inst: Instance
    nets: list[ShipNetwork]
    b: Builder
    x: list[np.ndarray]  # per ship: variable index of each arc (-1 if masked out)
    q: dict  # (v, p, k, t) -> var
    g: dict  # (p, k, t) -> var (production or sales)


def add_flow_rows(b: Builder, net: ShipNetwork, keep: np.ndarray, xi: np.ndarray) -> None:
    """Unit source-sink flow over the arcs `keep` (variables xi): one row per vertex they touch."""
    coef: dict[int, list] = {}
    for a in keep:
        coef.setdefault(int(net.tail[a]), []).append((int(xi[a]), 1.0))
        coef.setdefault(int(net.head[a]), []).append((int(xi[a]), -1.0))
    for vertex, items in coef.items():
        rhs = 1.0 if vertex == net.source else -1.0 if vertex == net.sink else 0.0
        b.row(items, rhs, rhs)


def add_ship_rows(b: Builder, var, inst: Instance, v: int, net: ShipNetwork, keep: np.ndarray, xi: np.ndarray,
                  q: dict, port_q: dict, ta: int, tb: int, level: dict, delta: dict, ops: dict) -> dict:
    """Handling rows of ship v's operate arcs in [ta, tb], its load trajectory from max(ta, start) to tb
    starting at `level`, and its capacity rows. `var(lb, ub, start=)` creates a variable; start values
    come from the current plan's ship deltas and operations (empty for the full model). Returns the
    load variables."""
    ship = net.ship
    groups: dict[tuple[int, int], list[int]] = {}  # operate arcs by (port, period)
    for a in keep[net.kind[keep] == OPERATE]:
        p, t, _ = net.states[net.state_of_arc[a]]
        if ta <= t <= tb:
            groups.setdefault((p, t), []).append(int(xi[a]))
    terms: dict[tuple[str, int], list] = {}
    for (p, t), arcs in groups.items():
        port = inst.ports[p]
        items = [(a, -ship.handling_per_period) for a in arcs]
        for k in port.tanks:
            j = var(0.0, ship.handling_per_period, start=ops.get((p, k, t), 0.0))
            q[v, p, k, t] = j
            items.append((j, 1.0))
            port_q.setdefault((p, k, t), []).append(j)
            terms.setdefault((k, t), []).append((j, 1.0 if port.is_producer else -1.0))
        b.row(items, -INF, 0.0)
    t0 = max(ta, ship.start_period)
    load = {}
    for k in inst.products:
        run = level[k]
        for t in range(t0, tb + 1):
            run += delta.get((k, t), 0.0)
            load[k, t] = var(0.0, ship.capacity, start=max(0.0, run))
            items = [(load[k, t], 1.0)] + [(j, -c) for j, c in terms.get((k, t), [])]
            if t > t0:
                items.append((load[k, t - 1], -1.0))
            rhs = level[k] if t == t0 else 0.0
            b.row(items, rhs, rhs)
    for t in range(t0, tb + 1):
        b.row([(load[k, t], 1.0) for k in inst.products], -INF, ship.capacity)
    return load


def build_monolith(inst: Instance, nets: list[ShipNetwork],
                   arc_mask: dict[int, np.ndarray] | None = None, relax: bool = False) -> Monolith:
    arc_mask = arc_mask or {}
    T = inst.horizon
    b = Builder()
    xs, q, rate = [], {}, {}
    port_q: dict[tuple[int, str, int], list[int]] = {}

    def var(lb, ub, start):
        return b.var(lb, ub)

    for v, (ship, net) in enumerate(zip(inst.ships, nets)):
        mask = arc_mask.get(v, np.ones(net.n_arcs, dtype=bool))
        xi = np.full(net.n_arcs, -1)
        keep = np.flatnonzero(mask)
        xi[keep] = b.vars(len(keep), 0.0, 1.0, net.cost[keep], integer=not relax)
        xs.append(xi)
        add_flow_rows(b, net, keep, xi)
        add_ship_rows(b, var, inst, v, net, keep, xi, q, port_q, 1, T,
                      {k: ship.initial_load.get(k, 0.0) for k in inst.products}, {}, {})

    for p, port in enumerate(inst.ports):
        sign = 1.0 if port.is_producer else -1.0  # +g at producers, -s at consumers
        for k, tank in port.tanks.items():
            prev = None
            for t in range(1, T + 1):
                inv = b.var(tank.tank_min, tank.tank_max)
                r = b.var(tank.rate_min, tank.rate_max, tank.price if port.is_producer else -tank.price)
                rate[p, k, t] = r
                items = [(inv, 1.0), (r, -sign)] + [(j, sign) for j in port_q.get((p, k, t), [])]
                if prev is not None:
                    items.append((prev, -1.0))
                rhs = tank.initial if t == 1 else 0.0
                b.row(items, rhs, rhs)
                prev = inv
    return Monolith(inst, nets, b, xs, q, rate)


def path_of(net: ShipNetwork, xi: np.ndarray, x: np.ndarray) -> list[int]:
    """The source-sink arc path selected by solution x (variables xi per arc, -1 = not in the model)."""
    val = np.zeros(net.n_arcs)
    on = xi >= 0
    val[on] = x[xi[on]]
    nxt = {}  # vertex -> its used arc (the first one, if several)
    for a in np.flatnonzero(val > 0.5):
        nxt.setdefault(int(net.tail[a]), int(a))
    path, vertex = [], net.source
    while vertex != net.sink:
        path.append(nxt[vertex])
        vertex = int(net.head[path[-1]])
    return path


def extract_schedule(m: Monolith, x: np.ndarray) -> dict:
    """Turn a MILP solution vector into the schedule.json format checked by verify.py."""
    inst = m.inst
    ships = []
    for v, (ship, net) in enumerate(zip(inst.ships, m.nets)):
        calls = []
        for a in path_of(net, m.x[v], x):
            s = int(net.state_of_arc[a])
            if s >= 0:
                p, t, k = net.states[s]
                if k == 1:
                    calls.append(dict(port=inst.ports[p].name, arrival=t, departure=t, operations=[]))
                calls[-1]["departure"] = t
                if net.kind[a] == OPERATE:
                    for prod in inst.ports[p].tanks:
                        qty = float(x[m.q[v, p, prod, t]])
                        if qty > QTY_EPS:
                            calls[-1]["operations"].append(dict(period=t, product=prod, quantity=qty))
        ships.append(dict(ship=ship.name, calls=calls))
    ports = {}
    for p, port in enumerate(inst.ports):
        ports[port.name] = {k: [float(x[m.g[p, k, t]]) for t in range(1, inst.horizon + 1)] for k in port.tanks}
    return dict(instance=inst.name, ships=ships, port_rates=ports)
