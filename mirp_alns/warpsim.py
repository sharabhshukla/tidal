"""GPU screen for ALNS route moves: greedy inventory simulation of thousands of candidates (NVIDIA Warp).

A candidate is the current plan with one ship's route changed (moves below). For every candidate one
GPU thread simulates all days, ships and port tanks with a greedy quantity rule:

  producer stay   lift what would otherwise overflow this day, then load each product in proportion
                  to the free tank room at the ship's next (up to 3) consumer calls, limited by
                  capacity, handling rate and what the port can supply (stock + max production)
  consumer stay   discharge every carried product the port takes, up to tank room (selling at max)
  ports           producers produce as much as fits (stock available to ships); consumers sell
                  up to rate_max above tank_min. A sale below rate_min (stockout) or a forced
                  production above tank_max is a violation (kt), reported, not fatal.

Estimated profit = sales revenue - purchases - operating cost - route costs. Purchases are counted as
what must be produced: max(rate_min * T, loaded - (initial - tank_min)) per producer tank, not the
"produce as much as fits" stock. Route costs (charter, sailing, port fees) are exact per route and
added on the CPU. The estimate is a screen, not a plan: the best candidates are decoded exactly by
the LP (decoder.py) before one is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.network import neighbours
from mirp_alns.routes import calls_of, route_from_calls

wp.config.quiet = True
LOOKAHEAD = 3  # next consumer calls whose tank room drives what a ship loads


# --------------------------------------------------------------------------------------------- kernel

@wp.kernel
def _simulate(T: int, V: int, P: int, K: int,
              has: wp.array2d(dtype=wp.int32), is_prod: wp.array(dtype=wp.int32),
              tmin: wp.array2d(dtype=wp.float64), tmax: wp.array2d(dtype=wp.float64),
              init: wp.array2d(dtype=wp.float64), rmin: wp.array2d(dtype=wp.float64),
              rmax: wp.array2d(dtype=wp.float64), price: wp.array2d(dtype=wp.float64),
              cap: wp.array(dtype=wp.float64), hand: wp.array(dtype=wp.float64),
              opc: wp.array(dtype=wp.float64), load0: wp.array2d(dtype=wp.float64),
              base_op: wp.array2d(dtype=wp.int32), base_nd: wp.array3d(dtype=wp.int32),
              cand_ship: wp.array2d(dtype=wp.int32), cand_op: wp.array3d(dtype=wp.int32),
              cand_nd: wp.array4d(dtype=wp.int32),
              inv: wp.array3d(dtype=wp.float64), load: wp.array3d(dtype=wp.float64),
              flow: wp.array3d(dtype=wp.float64), lifted: wp.array3d(dtype=wp.float64),
              out_profit: wp.array(dtype=wp.float64), out_viol: wp.array(dtype=wp.float64)):
    c = wp.tid()
    zero = wp.float64(0.0)
    eps = wp.float64(1.0e-4)
    for p in range(P):
        for k in range(K):
            inv[c, p, k] = init[p, k]
            lifted[c, p, k] = zero
    for v in range(V):
        for k in range(K):
            load[c, v, k] = load0[v, k]
    revenue = zero
    opcost = zero
    viol = zero
    cs0 = cand_ship[c, 0]
    cs1 = cand_ship[c, 1]
    for t in range(T):
        for p in range(P):
            for k in range(K):
                flow[c, p, k] = zero
        for v in range(V):
            p = base_op[t, v]
            if v == cs0:
                p = cand_op[c, 0, t]
            elif v == cs1:
                p = cand_op[c, 1, t]
            if p < 0:
                continue
            handled = zero
            if is_prod[p] == 1:
                onboard = zero
                for k in range(K):
                    onboard += load[c, v, k]
                budget = wp.min(cap[v] - onboard, hand[v])
                # 1) lift what would overflow even at minimum production
                for k in range(K):
                    if has[p, k] == 1 and budget > zero:
                        need = inv[c, p, k] + flow[c, p, k] + rmin[p, k] - tmax[p, k]
                        if need > zero:
                            q = wp.min(need, budget)
                            load[c, v, k] += q
                            flow[c, p, k] -= q
                            lifted[c, p, k] += q
                            budget -= q
                            handled += q
                # 2) load for the next consumer calls, in proportion to their free tank room
                wsum = zero
                for k in range(K):
                    if has[p, k] == 1:
                        w = zero
                        for j in range(3):
                            d = base_nd[t, v, j]
                            if v == cs0:
                                d = cand_nd[c, 0, t, j]
                            elif v == cs1:
                                d = cand_nd[c, 1, t, j]
                            if d >= 0:
                                if has[d, k] == 1:
                                    w += wp.max(zero, tmax[d, k] - inv[c, d, k])
                        wsum += wp.max(zero, w - load[c, v, k])
                if wsum > eps and budget > eps:
                    scale = wp.min(wp.float64(1.0), budget / wsum)
                    for k in range(K):
                        if has[p, k] == 1:
                            w = zero
                            for j in range(3):
                                d = base_nd[t, v, j]
                                if v == cs0:
                                    d = cand_nd[c, 0, t, j]
                                elif v == cs1:
                                    d = cand_nd[c, 1, t, j]
                                if d >= 0:
                                    if has[d, k] == 1:
                                        w += wp.max(zero, tmax[d, k] - inv[c, d, k])
                            w = wp.max(zero, w - load[c, v, k])
                            avail = inv[c, p, k] + flow[c, p, k] + rmax[p, k] - tmin[p, k]
                            q = wp.max(zero, wp.min(w * scale, avail))
                            load[c, v, k] += q
                            flow[c, p, k] -= q
                            lifted[c, p, k] += q
                            handled += q
            else:
                budget = hand[v]
                for k in range(K):
                    if has[p, k] == 1 and load[c, v, k] > zero and budget > zero:
                        room = tmax[p, k] - (inv[c, p, k] + flow[c, p, k]) + rmax[p, k]
                        q = wp.max(zero, wp.min(wp.min(load[c, v, k], room), budget))
                        load[c, v, k] -= q
                        flow[c, p, k] += q
                        budget -= q
                        handled += q
            if handled > eps:
                opcost += opc[v]
        for p in range(P):
            for k in range(K):
                if has[p, k] == 1:
                    x = inv[c, p, k] + flow[c, p, k]
                    if is_prod[p] == 1:
                        prod = wp.min(rmax[p, k], tmax[p, k] - x)
                        if prod < rmin[p, k]:
                            viol += rmin[p, k] - prod
                            prod = rmin[p, k]
                        inv[c, p, k] = x + prod
                    else:
                        sale = wp.max(zero, wp.min(rmax[p, k], x - tmin[p, k]))
                        if sale < rmin[p, k]:
                            viol += rmin[p, k] - sale
                        revenue += sale * price[p, k]
                        inv[c, p, k] = x - sale
                        if inv[c, p, k] > tmax[p, k]:
                            viol += inv[c, p, k] - tmax[p, k]
    purchases = zero
    for p in range(P):
        if is_prod[p] == 1:
            for k in range(K):
                if has[p, k] == 1:
                    must = wp.max(rmin[p, k] * wp.float64(T), lifted[c, p, k] - (init[p, k] - tmin[p, k]))
                    purchases += must * price[p, k]
    out_profit[c] = revenue - purchases - opcost
    out_viol[c] = viol


# ------------------------------------------------------------------------------------------ host side

@dataclass(frozen=True)
class Move:
    kind: str
    changes: tuple  # ((ship, new calls ((port, arrival, departure), ...)), ...): one or two ships

    @staticmethod
    def one(ship: int, kind: str, calls) -> "Move":
        return Move(kind, ((ship, tuple(calls)),))

    @property
    def ships(self) -> tuple:
        return tuple(v for v, _ in self.changes)


MAX_CHANGED = 2  # ships changed by one candidate (kernel layout)


class Screen:
    """Instance data on the device; evaluates batches of one-ship route changes of a base plan."""

    def __init__(self, dec: Decoder, k_neighbours: int | None, device: str = "cuda:0"):
        self.dec = dec
        inst = self.inst = dec.inst
        self.device = device
        self.T, self.V, self.P, self.K = inst.horizon, len(inst.ships), len(inst.ports), len(inst.products)
        kix = {k: i for i, k in enumerate(inst.products)}
        shape = (self.P, self.K)
        has, tmin, tmax, init, rmin, rmax, price = (np.zeros(shape) for _ in range(7))
        for p, port in enumerate(inst.ports):
            for k, tk in port.tanks.items():
                i = kix[k]
                has[p, i] = 1
                tmin[p, i], tmax[p, i], init[p, i] = tk.tank_min, tk.tank_max, tk.initial
                rmin[p, i], rmax[p, i], price[p, i] = tk.rate_min, tk.rate_max, tk.price
        load0 = np.zeros((self.V, self.K))
        for v, s in enumerate(inst.ships):
            for k, q in s.initial_load.items():
                load0[v, kix[k]] = q
        f = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64), dtype=wp.float64, device=device)
        i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32), dtype=wp.int32, device=device)
        self.consts = dict(
            has=i32(has), is_prod=i32([1 if p.is_producer else 0 for p in inst.ports]),
            tmin=f(tmin), tmax=f(tmax), init=f(init), rmin=f(rmin), rmax=f(rmax), price=f(price),
            cap=f([s.capacity for s in inst.ships]), hand=f([s.handling_per_period for s in inst.ships]),
            opc=f([s.operating_cost for s in inst.ships]), load0=f(load0))
        self.nb = neighbours(inst, k_neighbours)
        self._buf_n = 0

    # ---- plan encoding
    def calls(self, sol: Solution) -> list[list[tuple[int, int, int]]]:
        return [list(calls_of(self.inst, self.dec.nets[v], r)) for v, r in enumerate(sol.routes)]

    def ship_rows(self, calls) -> tuple[np.ndarray, np.ndarray]:
        """Per day: the port the ship operates at (-1 at sea/idle) and its next consumer calls."""
        op = np.full(self.T, -1, dtype=np.int32)
        nd = np.full((self.T, LOOKAHEAD), -1, dtype=np.int32)
        ports = self.inst.ports
        for i, (p, a, d) in enumerate(calls):
            if not ports[p].tanks:
                continue
            op[a - 1:d] = p
            if ports[p].is_producer:
                nxt = []
                for q, _, _ in calls[i + 1:]:
                    if ports[q].is_producer:
                        break
                    nxt.append(q)
                    if len(nxt) == LOOKAHEAD:
                        break
                nd[a - 1:d, :len(nxt)] = nxt
        return op, nd

    def route_cost(self, v: int, calls) -> float:
        if not calls:
            return 0.0
        inst, ship = self.inst, self.inst.ships[v]
        c = ship.charter_per_day * inst.horizon
        for (i, _, _), (j, _, _) in zip(calls, calls[1:]):
            c += inst.sail_cost(ship, i, j) + inst.ports[j].port_fee
        return c

    # ---- evaluation
    def _buffers(self, n: int) -> None:
        if n <= self._buf_n:
            return
        z = lambda *s: wp.zeros(s, dtype=wp.float64, device=self.device)
        self.inv, self.flow, self.lifted = z(n, self.P, self.K), z(n, self.P, self.K), z(n, self.P, self.K)
        self.load = z(n, self.V, self.K)
        self.out_profit, self.out_viol = z(n), z(n)
        self._buf_n = n

    def evaluate(self, base_calls, moves: list[Move]) -> tuple[np.ndarray, np.ndarray]:
        """Estimated profit and violation (kt) of every move; base plan first if moves is empty."""
        T, V = self.T, self.V
        n = max(1, len(moves))
        rows = [self.ship_rows(c) for c in base_calls]
        base_op = np.stack([r[0] for r in rows], axis=1)  # (T, V)
        base_nd = np.stack([r[1] for r in rows], axis=1)  # (T, V, L)
        cand_ship = np.full((n, MAX_CHANGED), -1, dtype=np.int32)
        cand_op = np.full((n, MAX_CHANGED, T), -1, dtype=np.int32)
        cand_nd = np.full((n, MAX_CHANGED, T, LOOKAHEAD), -1, dtype=np.int32)
        base_cost = [self.route_cost(v, c) for v, c in enumerate(base_calls)]
        total_cost = sum(base_cost)
        cost = np.full(n, total_cost)
        rows_cache: dict = {}
        for i, m in enumerate(moves):
            for j, (v, calls) in enumerate(m.changes):
                hit = rows_cache.get(calls)
                if hit is None:
                    hit = rows_cache[calls] = (*self.ship_rows(list(calls)), self.route_cost(v, list(calls)))
                cand_ship[i, j] = v
                cand_op[i, j], cand_nd[i, j] = hit[0], hit[1]
                cost[i] += hit[2] - base_cost[v]
        self._buffers(n)
        d = self.device
        i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32), dtype=wp.int32, device=d)
        wp.launch(_simulate, dim=n, device=d, inputs=[
            T, V, self.P, self.K, *self.consts.values(),
            i32(base_op), i32(base_nd), i32(cand_ship), i32(cand_op), i32(cand_nd),
            self.inv, self.load, self.flow, self.lifted, self.out_profit, self.out_viol])
        profit = self.out_profit.numpy()[:n] - cost
        return profit, self.out_viol.numpy()[:n].copy()

    # ---- moves
    def _tt(self, v, i, j):
        return self.inst.travel_time(self.inst.ships[v], i, j)

    def _ok(self, v, calls) -> bool:
        inst, T = self.inst, self.T
        for c, (p, a, d) in enumerate(calls):
            port = inst.ports[p]
            if not (1 <= a <= d <= T):
                return False
            n = d - a + 1
            if n > port.max_stay or (n < port.min_stay and d != T):
                return False
            if c:
                q, _, d0 = calls[c - 1]
                if q == p or p not in self.nb[q] or a < d0 + self._tt(v, q, p):
                    return False
        return True

    def _shift(self, rest, delta):
        out = []
        for p, a, d in rest:
            a, d = a + delta, d + delta
            if a > self.T:
                break
            out.append((p, a, min(d, self.T)))
        return out

    def _place(self, v, head, p, a, length, rest):
        """head + visit (p from a, given length) + rest, rest delayed only as much as needed."""
        d = min(a + length - 1, self.T)
        if a > self.T:
            return None
        head = list(head)
        if rest:
            delta = max(0, d + self._tt(v, p, rest[0][0]) - rest[0][1])
            rest = self._shift(rest, delta)
        return head + [(p, a, d)] + rest

    def moves(self, calls, rng: np.random.Generator, limit: int | None = None, rich: bool = True) -> list[Move]:
        """Every one-ship move of the plan (or a random sample of `limit`). Basic moves: remove a
        call, truncate the route, insert a visit (minimum stay), change a call's port, stay +-1.
        rich adds: insert a visit with 1-2 periods more than the minimum stay, insert a round trip
        (a visit, then one of the other kind), delay a call by 1-2 periods, and put an idle ship to
        work with a round trip from its start."""
        inst, out = self.inst, []
        P = inst.ports

        def add(v, kind, m):
            if m:
                out.append((v, kind, m))

        for v, C in enumerate(calls):
            if not C:
                if rich:
                    ship = inst.ships[v]
                    p0 = inst.port_index[ship.start_port]
                    a0 = ship.start_period
                    start = [(p0, a0, min(a0 + P[p0].min_stay - 1, self.T))]
                    for m in self._round_trips(v, start, 0):
                        add(v, "activate", m)
                continue
            n = len(C)
            for i in range(1, n):
                add(v, "remove", C[:i] + C[i + 1:])
            for i in range(n - 1):
                add(v, "truncate", C[:i + 1])
            for i in range(n):
                pi, _, di = C[i]
                for p in self.nb[pi]:
                    if not P[p].tanks or (i + 1 < n and p == C[i + 1][0]):
                        continue
                    extra = range(0, 3) if rich else range(0, 1)
                    for e in extra:
                        length = P[p].min_stay + e
                        if length > P[p].max_stay:
                            break
                        add(v, "insert", self._place(v, C[:i + 1], p, di + self._tt(v, pi, p), length, C[i + 1:]))
                if rich:
                    for m in self._round_trips(v, C, i):
                        add(v, "round_trip", m)
            for i in range(1, n):
                pp, _, dp = C[i - 1]
                kind = P[C[i][0]].kind
                for p in self.nb[pp]:
                    if p == C[i][0] or P[p].kind != kind or (i + 1 < n and p == C[i + 1][0]):
                        continue
                    length = min(max(C[i][2] - C[i][1] + 1, P[p].min_stay), P[p].max_stay)
                    add(v, "swap_port", self._place(v, C[:i], p, max(C[i][1], dp + self._tt(v, pp, p)), length, C[i + 1:]))
            for i in range(n):
                p, a, d = C[i]
                for delta in (1, -1):
                    if delta < 0 and d - a + 1 <= 1:
                        continue
                    add(v, "stay+" if delta > 0 else "stay-", self._place(v, C[:i], p, a, d - a + 1 + delta, C[i + 1:]))
                if rich and i > 0:
                    for delay in (1, 2):
                        add(v, "delay", self._place(v, C[:i], p, a + delay, d - a + 1, C[i + 1:]))
        moves = [Move.one(v, k, m) for v, k, m in out if self._ok(v, m)]
        moves = list(dict.fromkeys(moves))  # the same new route from different moves: once
        if limit is not None and len(moves) > limit:
            moves = [moves[i] for i in rng.choice(len(moves), limit, replace=False)]
        return moves

    def _round_trips(self, v, C, i):
        """C with a visit to p1 and then to p2 of the other kind inserted after call i."""
        P = self.inst.ports
        pi, _, di = C[i]
        n = len(C)
        for p1 in self.nb[pi]:
            if not P[p1].tanks or p1 == pi:
                continue
            a1 = di + self._tt(v, pi, p1)
            d1 = a1 + P[p1].min_stay - 1
            if d1 >= self.T:
                continue
            for p2 in self.nb[p1]:
                if p2 == p1 or not P[p2].tanks or P[p2].kind == P[p1].kind or (i + 1 < n and p2 == C[i + 1][0]):
                    continue
                m = self._place(v, C[:i + 1] + [(p1, a1, d1)], p2, d1 + self._tt(v, p1, p2), P[p2].min_stay, C[i + 1:])
                if m:
                    yield m

    @staticmethod
    def pairs(moves: list[Move], score: np.ndarray, top: int, limit: int) -> list[Move]:
        """Two-ship candidates: the best-scored one-ship moves of `top` combined two at a time across
        different ships (at most `limit`, best score sums first)."""
        order = [int(i) for i in np.argsort(-score) if len(moves[int(i)].changes) == 1][:top]
        cand = []
        for x in range(len(order)):
            for y in range(x + 1, len(order)):
                a, b = moves[order[x]], moves[order[y]]
                if a.ships[0] != b.ships[0]:
                    cand.append((score[order[x]] + score[order[y]], a, b))
        cand.sort(key=lambda c: -c[0])
        return [Move(f"{a.kind}+{b.kind}", a.changes + b.changes) for _, a, b in cand[:limit]]

    def routes_of(self, sol: Solution, move: Move):
        """Network routes of a move (None if a ship network does not contain it)."""
        routes = list(sol.routes)
        for v, calls in move.changes:
            names = [dict(port=self.inst.ports[p].name, arrival=a, departure=d) for p, a, d in calls]
            try:
                routes[v] = route_from_calls(self.inst, self.dec.ix[v], names)
            except KeyError:
                return None
        return routes
