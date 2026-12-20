"""Route = source-sink arc path in a ship's network. Conversions and masks.

A *route* is an int array of arc indices from source to sink. Quantities are
never part of a route: the decoder decides them.
"""

from __future__ import annotations

import numpy as np

from mirp_alns.instance import Instance
from mirp_alns.network import OPERATE, PASS, START, TERMINATE, TRAVEL, WAIT, ShipNetwork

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
            vt[net.entry(s)] = vt[net.exit(s)] = t
        self.tail_time, self.head_time = vt[net.tail], vt[net.head]  # per arc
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


def route_from_calls(inst: Instance, ix: NetIndex, calls: list[dict]) -> np.ndarray:
    """Build the arc path of a call list [{port, arrival, departure, ...}]. The ship operates in the periods
    of the call's operations, or in every period if the call has no "operations" key."""
    net = ix.net
    if not calls:
        return IDLE_ROUTE.copy()
    path = []
    prev_exit = None
    for call in calls:
        p = inst.port_index[call["port"]]
        ops = {o["period"] for o in call["operations"]} if "operations" in call else None
        for t in range(call["arrival"], call["departure"] + 1):
            s = ix.state_id[(p, t, t - call["arrival"] + 1)]
            ent, ext = net.entry(s), net.exit(s)
            if prev_exit is None:
                path.append(ix.find(net.source, ent, START))
            else:
                path.append(ix.find(prev_exit, ent, WAIT if t > call["arrival"] else TRAVEL))
            want = OPERATE if (ops is None or t in ops) and inst.ports[p].tanks else PASS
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



def window_mask(ix: NetIndex, route: np.ndarray, t1: int, t2: int) -> np.ndarray:
    """Free the route inside periods [t1, t2]: keep the route outside the window, any arc
    whose both ends lie in the window, and arcs linking a route vertex to the window."""
    net = ix.net
    tt, ht = ix.tail_time, ix.head_time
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
