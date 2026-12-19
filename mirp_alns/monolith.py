"""Compact arc-flow MILP (the "monolith") for the multi-product MIRP.

This is the compact formulation of Corollary 1 in mirp_cg_variations_v4.pdf
(Variation B with every ship's route variables written directly in the
master), extended from one product to the instance's product set:

  min  sum_v sum_a c_a x_a + sum_{p prod, k, t} price g_pkt - sum_{p cons, k, t} price s_pkt
  s.t. x^v is a unit source-sink flow in G_v                         (flow)
       sum_k q_vpkt <= H_v * sum_{operate arcs at (p,t)} x_a          (handling, B3)
       l_vkt = l_vk,t-1 + sum_{p prod} q_vpkt - sum_{p cons} q_vpkt   (ship load, B4)
       sum_k l_vkt <= Q_v                                             (shared capacity)
       I_pkt = I_pk,t-1 + g_pkt - sum_v q_vpkt     (producer)        (inventory, B1)
       I_pkt = I_pk,t-1 - s_pkt + sum_v q_vpkt     (consumer)
       I in [tank_min, tank_max], g in [0, rate_max], s in [rate_min, rate_max]
       x binary, q, l >= 0

The same builder serves as the ALNS repair sub-MIP: `arc_mask[v]` removes arcs
of ship v (e.g. everything off a fixed route outside the destroyed window).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mirp_alns.instance import Instance
from mirp_alns.lp import Builder, Result, solve_cuopt
from mirp_alns.network import OPERATE, TRAVEL, WAIT, ShipNetwork, build_network

INF = float("inf")


@dataclass
class Monolith:
    inst: Instance
    nets: list[ShipNetwork]
    b: Builder
    x: list[np.ndarray]  # per ship: variable index of each arc (-1 if masked out)
    q: dict  # (v, p, k, t) -> var
    g: dict  # (p, k, t) -> var (production or sales)
    load: dict  # (v, k, t) -> var
    inv: dict  # (p, k, t) -> var
    inv_row: dict  # (p, k, t) -> inventory balance row


def build_monolith(inst: Instance, nets: list[ShipNetwork] | None = None,
                   arc_mask: dict[int, np.ndarray] | None = None, relax: bool = False) -> Monolith:
    nets = nets or [build_network(inst, s) for s in inst.ships]
    arc_mask = arc_mask or {}
    T = inst.horizon
    b = Builder()
    xs, q, rate, loads, invs, inv_rows = [], {}, {}, {}, {}, {}
    port_q: dict[tuple[int, str, int], list[int]] = {}

    for v, (ship, net) in enumerate(zip(inst.ships, nets)):
        mask = arc_mask.get(v, np.ones(net.n_arcs, dtype=bool))
        xi = np.full(net.n_arcs, -1)
        keep = np.flatnonzero(mask)
        xi[keep] = b.vars(len(keep), 0.0, 1.0, net.cost[keep], integer=not relax)
        xs.append(xi)
        # flow conservation, one row per vertex touched by a kept arc
        coef: dict[int, list] = {}
        for a in keep:
            coef.setdefault(int(net.tail[a]), []).append((int(xi[a]), 1.0))
            coef.setdefault(int(net.head[a]), []).append((int(xi[a]), -1.0))
        for vertex, items in coef.items():
            rhs = 1.0 if vertex == net.source else -1.0 if vertex == net.sink else 0.0
            b.row(items, rhs, rhs)
        # operate arcs grouped by (port, period)
        ops: dict[tuple[int, int], list[int]] = {}
        for a in keep:
            if net.kind[a] == OPERATE:
                p, t, _ = net.states[net.state_of_arc[a]]
                ops.setdefault((p, t), []).append(int(xi[a]))
        load_terms: dict[tuple[str, int], list] = {}
        for (p, t), arcs in ops.items():
            port = inst.ports[p]
            items = [(a, -ship.handling_per_period) for a in arcs]
            for k in port.tanks:
                j = b.var(0.0, ship.handling_per_period)
                q[v, p, k, t] = j
                items.append((j, 1.0))
                port_q.setdefault((p, k, t), []).append(j)
                load_terms.setdefault((k, t), []).append((j, 1.0 if port.is_producer else -1.0))
            b.row(items, -INF, 0.0)
        # ship load trajectory and shared capacity
        load = {}
        for k in inst.products:
            for t in range(ship.start_period, T + 1):
                load[k, t] = loads[v, k, t] = b.var(0.0, ship.capacity)
            for t in range(ship.start_period, T + 1):
                items = [(load[k, t], 1.0)] + [(j, -c) for j, c in load_terms.get((k, t), [])]
                rhs = ship.initial_load.get(k, 0.0) if t == ship.start_period else 0.0
                if t > ship.start_period:
                    items.append((load[k, t - 1], -1.0))
                b.row(items, rhs, rhs)
        for t in range(ship.start_period, T + 1):
            b.row([(load[k, t], 1.0) for k in inst.products], -INF, ship.capacity)

    for p, port in enumerate(inst.ports):
        sign = 1.0 if port.is_producer else -1.0  # +g at producers, -s at consumers
        for k, tank in port.tanks.items():
            prev = None
            for t in range(1, T + 1):
                inv = b.var(tank.tank_min, tank.tank_max)
                r = b.var(tank.rate_min, tank.rate_max, tank.price if port.is_producer else -tank.price)
                rate[p, k, t] = r
                invs[p, k, t] = inv
                items = [(inv, 1.0), (r, -sign)] + [(j, sign) for j in port_q.get((p, k, t), [])]
                if prev is not None:
                    items.append((prev, -1.0))
                rhs = tank.initial if t == 1 else 0.0
                inv_rows[p, k, t] = b.row(items, rhs, rhs)
                prev = inv
    return Monolith(inst, nets, b, xs, q, rate, loads, invs, inv_rows)


def extract_schedule(m: Monolith, x: np.ndarray, tol: float = 1e-7) -> dict:
    """Turn a MILP solution vector into the schedule.json format checked by verify.py."""
    inst = m.inst
    ships = []
    for v, (ship, net) in enumerate(zip(inst.ships, m.nets)):
        val = np.zeros(net.n_arcs)
        on = m.x[v] >= 0
        val[on] = x[m.x[v][on]]
        out = {}
        for a in np.flatnonzero(val > 0.5):
            out.setdefault(int(net.tail[a]), []).append(int(a))
        calls, vertex = [], net.source
        while vertex != net.sink:
            a = out[vertex][0]
            s = int(net.state_of_arc[a])
            if s >= 0:
                p, t, k = net.states[s]
                if k == 1:
                    calls.append(dict(port=inst.ports[p].name, arrival=t, departure=t, operations=[]))
                calls[-1]["departure"] = t
                if net.kind[a] == OPERATE:
                    for prod in inst.ports[p].tanks:
                        qty = float(x[m.q[v, p, prod, t]])
                        if qty > tol:
                            calls[-1]["operations"].append(dict(period=t, product=prod, quantity=qty))
            vertex = int(net.head[a])
        ships.append(dict(ship=ship.name, calls=calls))
    ports = {}
    for p, port in enumerate(inst.ports):
        ports[port.name] = {k: [float(x[m.g[p, k, t]]) for t in range(1, inst.horizon + 1)] for k in port.tanks}
    return dict(instance=inst.name, ships=ships, port_rates=ports)


def solve_monolith(inst: Instance, *, time_limit: float, seed: int = 0, threads: int | None = None,
                   log: bool = False, **kw) -> tuple[Result, dict | None, Monolith]:
    m = build_monolith(inst)
    res = solve_cuopt(m.b, time_limit=time_limit, seed=seed, threads=threads, log=log, **kw)
    sched = extract_schedule(m, res.x) if res.x is not None else None
    return res, sched, m


__all__ = ["Monolith", "build_monolith", "extract_schedule", "solve_monolith", "TRAVEL", "WAIT"]
