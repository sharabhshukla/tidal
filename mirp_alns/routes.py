"""Route = source-sink arc path in a ship's network. Conversions and masks.

A *route* is an int array of arc indices from source to sink. Quantities are
never part of a route: the decoder decides them.
"""

from __future__ import annotations

import numpy as np

from mirp_alns.instance import Instance
from mirp_alns.network import IDLE, OPERATE, PASS, START, TERMINATE, TRAVEL, WAIT, ShipNetwork

IDLE_ROUTE = np.array([0])


class NetIndex:
    """Lookups on one ship network, built once per ship."""

    def __init__(self, net: ShipNetwork, horizon: int):
        self.net = net
        n = net.n_vertices
        vt = np.empty(n)
        vt[net.source] = net.ship.start_period - 1
        vt[net.sink] = horizon + 1
        for s, (_, t, _) in enumerate(net.states):
            vt[2 + 2 * s] = vt[3 + 2 * s] = t
        self.vertex_time = vt
        self.out: list[list[int]] = [[] for _ in range(n)]
        for a in range(net.n_arcs):
            self.out[int(net.tail[a])].append(a)
        self.state_id = {st: s for s, st in enumerate(net.states)}
        # pass/operate siblings of every stay
        self.stay_arcs: dict[int, list[int]] = {}
        for a in np.flatnonzero((net.kind == PASS) | (net.kind == OPERATE)):
            self.stay_arcs.setdefault(int(net.state_of_arc[a]), []).append(int(a))

    def find(self, tail: int, head: int, kind: int) -> int:
        for a in self.out[tail]:
            if self.net.head[a] == head and self.net.kind[a] == kind:
                return a
        raise KeyError((tail, head, kind))


def route_from_calls(inst: Instance, ix: NetIndex, calls: list[dict], operate: bool = True) -> np.ndarray:
    """Build the arc path of a call list [{port, arrival, departure, ...}]."""
    net = ix.net
    if not calls:
        return IDLE_ROUTE.copy()
    path = []
    prev_exit = None
    for c, call in enumerate(calls):
        p = inst.port_index[call["port"]]
        for t in range(call["arrival"], call["departure"] + 1):
            s = ix.state_id[(p, t, t - call["arrival"] + 1)]
            ent, ext = net.entry(s), net.exit(s)
            if prev_exit is None:
                path.append(ix.find(net.source, ent, START))
            else:
                path.append(ix.find(prev_exit, ent, WAIT if t > call["arrival"] else TRAVEL))
            ops = {o["period"] for o in call.get("operations", [])} if "operations" in call else None
            want = OPERATE if (operate if ops is None else t in ops) and inst.ports[p].tanks else PASS
            path.append(ix.find(ent, ext, want))
            prev_exit = ext
    path.append(ix.find(prev_exit, net.sink, TERMINATE))
    return np.array(path)


def calls_of(inst: Instance, net: ShipNetwork, route: np.ndarray) -> list[tuple[int, int, int]]:
    """(port index, arrival, departure) per visit."""
    calls = []
    for a in route:
        s = net.state_of_arc[a]
        if s < 0:
            continue
        p, t, k = net.states[s]
        if k == 1:
            calls.append([p, t, t])
        calls[-1][2] = t
    return [tuple(c) for c in calls]




def decoder_mask(ix: NetIndex, route: np.ndarray) -> np.ndarray:
    """Exactly the route's arcs: its operate/pass choice at every stay is kept."""
    mask = np.zeros(ix.net.n_arcs, dtype=bool)
    mask[route] = True
    return mask




def window_mask(ix: NetIndex, route: np.ndarray, t1: int, t2: int, horizon: int) -> np.ndarray:
    """Free the route inside periods [t1, t2]: keep the route outside the window, any arc
    whose both ends lie in the window, and arcs linking a route vertex to the window."""
    net = ix.net
    vt = ix.vertex_time
    tt, ht = vt[net.tail], vt[net.head]
    on_route_v = np.zeros(net.n_vertices, dtype=bool)
    on_route_v[net.tail[route]] = True
    on_route_v[net.head[route]] = True
    inside_t = (tt >= t1) & (tt <= t2)
    inside_h = (ht >= t1) & (ht <= t2)
    mask = inside_t & inside_h
    mask |= on_route_v[net.tail] & inside_h & (tt < t1)
    mask |= inside_t & on_route_v[net.head] & (ht > t2)
    mask |= inside_t & (net.head == net.sink)  # the route may end inside the window
    if t1 <= net.ship.start_period:  # window covers the start: idle and start arcs are free
        mask |= net.tail == net.source
    mask[route] = True
    return mask


__all__ = ["NetIndex", "IDLE_ROUTE", "route_from_calls", "calls_of", "decoder_mask", "window_mask",
           "IDLE", "START", "TERMINATE"]
