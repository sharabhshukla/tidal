"""Per-ship acyclic time-space network with stay nodes (p, t, k).

A stay node is "ship at port p
in period t, k-th period of the current visit". Every stay is split into an
entry and an exit vertex joined by a *pass* arc and (if the port has tanks) an
*operate* arc. Turnaround limits live in the network, so any source-sink path
is a valid route:

  idle      source -> sink                          cost 0 (ship not chartered)
  start     source -> entry(start_port, t0, 1)      cost charter_per_day * horizon
  pass/op   entry(p,t,k) -> exit(p,t,k)             cost 0 / operating_cost
  wait      exit(p,t,k) -> entry(p,t+1,k+1)         k < max_stay
  travel    exit(p,t,k) -> entry(q,t+tt,1)          k >= min_stay, cost sail + fee(q)
  terminate exit(p,t,k) -> sink                     k >= min_stay or t == horizon

Only states reachable from the start node are built.

A *route* is an int array of arc indices from source to sink. Quantities are never part of a route:
the decoder decides them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mirp_alns.instance import Instance, Ship

IDLE, START, PASS, OPERATE, WAIT, TRAVEL, TERMINATE = range(7)


@dataclass
class ShipNetwork:
    ship: Ship
    states: list[tuple[int, int, int]]  # (port index, period, k)
    tail: np.ndarray
    head: np.ndarray
    kind: np.ndarray
    cost: np.ndarray
    state_of_arc: np.ndarray  # stay index for pass/operate arcs, else -1
    n_vertices: int

    source = 0
    sink = 1

    @property
    def n_arcs(self) -> int:
        return len(self.tail)

    def entry(self, s: int) -> int:
        return 2 + 2 * s

    def exit(self, s: int) -> int:
        return 3 + 2 * s


def neighbours(inst: Instance, k: int | None) -> list[set[int]]:
    """Allowed sailing destinations per port: the k nearest ports plus the 2 nearest producers
    (None = every port). A heuristic restriction used by the ALNS, not by the baseline."""
    n = len(inst.ports)
    if k is None or k >= n - 1:
        return [set(range(n)) - {p} for p in range(n)]
    prods = [q for q, port in enumerate(inst.ports) if port.is_producer]
    out = []
    for p in range(n):
        order = sorted((q for q in range(n) if q != p), key=lambda q: (inst.distance[p][q], q))
        near_prod = sorted((q for q in prods if q != p), key=lambda q: (inst.distance[p][q], q))[:2]
        out.append(set(order[:k]) | set(near_prod))
    return out


def build_network(inst: Instance, ship: Ship, allowed: list[set[int]]) -> ShipNetwork:
    """`allowed`: sailing destinations per port (see neighbours)."""
    T = inst.horizon
    ports = inst.ports
    start = inst.port_index[ship.start_port]
    t0 = ship.start_period
    tt = [[inst.travel_time(ship, i, j) if i != j else 0 for j in range(len(ports))] for i in range(len(ports))]

    index: dict[tuple[int, int, int], int] = {}
    states: list[tuple[int, int, int]] = []
    tails, heads, kinds, costs, sarc = [], [], [], [], []

    def state(key):
        s = index.get(key)
        if s is None:
            s = index[key] = len(states)
            states.append(key)
        return s

    def arc(t, h, k, c, s=-1):
        tails.append(t), heads.append(h), kinds.append(k), costs.append(c), sarc.append(s)

    arc(0, 1, IDLE, 0.0)
    s0 = state((start, t0, 1))
    arc(0, 2 + 2 * s0, START, ship.charter_per_day * T)
    # FIFO sweep: each state is expanded exactly once (arcs always move forward in time)
    i = 0
    while i < len(states):
        p, t, k = states[i]
        port = ports[p]
        ent, ext = 2 + 2 * i, 3 + 2 * i
        arc(ent, ext, PASS, 0.0, i)
        if port.tanks:
            arc(ent, ext, OPERATE, ship.operating_cost, i)
        if k < port.max_stay and t < T:
            arc(ext, 2 + 2 * state((p, t + 1, k + 1)), WAIT, 0.0)
        if k >= port.min_stay or t == T:
            arc(ext, 1, TERMINATE, 0.0)
        if k >= port.min_stay:
            for q in sorted(allowed[p]):
                if t + tt[p][q] <= T:
                    arc(ext, 2 + 2 * state((q, t + tt[p][q], 1)), TRAVEL,
                        inst.sail_cost(ship, p, q) + ports[q].port_fee)
        i += 1
    return ShipNetwork(ship, states, np.array(tails), np.array(heads), np.array(kinds, dtype=np.int8),
                       np.array(costs, dtype=float), np.array(sarc), 2 + 2 * len(states))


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
