"""Extra operators for the GPU-screened local search (exp 015).

All return warpsim.Move candidates for Screen.evaluate; timing rules are those of Screen._place
(later calls delayed only as much as needed) and every result passes Screen._ok.

  relocate        (2 ships) call i of ship v moves to ship w, inserted after a call of w that
                  departs near the call's original arrival (|difference| <= WINDOW periods)
  exchange        (2 ships) calls of the same kind (producer / consumer) at similar times
                  (|arrival difference| <= WINDOW) swap their ports
  two_opt         (1 ship)  two consecutive calls change order
  reshuttle       (1 ship)  after call i, the rest of the route becomes round trips between a
                  producer and a consumer, repeated until the horizon
"""

from __future__ import annotations

import numpy as np

from mirp_alns.warpsim import Move, Screen

WINDOW = 4  # periods: how close in time calls must be to relocate / exchange them
RESHUTTLE_MAX = 4000  # sampled reshuttle candidates per plan


def _visit_length(scr: Screen, p: int, a: int, d: int) -> int:
    port = scr.inst.ports[p]
    return min(max(d - a + 1, port.min_stay), port.max_stay)


def relocate(scr: Screen, calls) -> list[Move]:
    out = []
    active = [v for v, C in enumerate(calls) if C]
    for v in active:
        Cv = calls[v]
        for i in range(1, len(Cv)):
            p, a, d = Cv[i]
            new_v = Cv[:i] + Cv[i + 1:]
            if not scr._ok(v, new_v):
                continue
            for w in active:
                if w == v:
                    continue
                Cw = calls[w]
                for j in range(len(Cw)):
                    pj, _, dj = Cw[j]
                    if abs(dj - a) > WINDOW or p == pj or p not in scr.nb[pj] or (j + 1 < len(Cw) and Cw[j + 1][0] == p):
                        continue
                    new_w = scr._place(w, Cw[:j + 1], p, dj + scr._tt(w, pj, p), _visit_length(scr, p, a, d), Cw[j + 1:])
                    if new_w and scr._ok(w, new_w):
                        out.append(Move("relocate", ((v, tuple(new_v)), (w, tuple(new_w)))))
    return out


def exchange(scr: Screen, calls) -> list[Move]:
    out = []
    P = scr.inst.ports
    active = [v for v, C in enumerate(calls) if C]
    for x, v in enumerate(active):
        Cv = calls[v]
        for w in active[x + 1:]:
            Cw = calls[w]
            for i in range(1, len(Cv)):
                pv, av, dv = Cv[i]
                for j in range(1, len(Cw)):
                    pw, aw, dw = Cw[j]
                    if pv == pw or P[pv].kind != P[pw].kind or abs(av - aw) > WINDOW:
                        continue
                    qv, _, dqv = Cv[i - 1]
                    qw, _, dqw = Cw[j - 1]
                    new_v = scr._place(v, Cv[:i], pw, max(av, dqv + scr._tt(v, qv, pw)), _visit_length(scr, pw, av, dv),
                                       Cv[i + 1:])
                    new_w = scr._place(w, Cw[:j], pv, max(aw, dqw + scr._tt(w, qw, pv)), _visit_length(scr, pv, aw, dw),
                                       Cw[j + 1:])
                    if new_v and new_w and scr._ok(v, new_v) and scr._ok(w, new_w):
                        out.append(Move("exchange", ((v, tuple(new_v)), (w, tuple(new_w)))))
    return out


def two_opt(scr: Screen, calls) -> list[Move]:
    out = []
    for v, C in enumerate(calls):
        for i in range(1, len(C) - 1):
            (p1, a1, d1), (p2, a2, d2) = C[i], C[i + 1]
            q, _, dq = C[i - 1]
            if p2 == q:
                continue
            m = scr._place(v, C[:i], p2, dq + scr._tt(v, q, p2), d2 - a2 + 1, [])
            if not m:
                continue
            _, _, dm = m[-1]
            m = scr._place(v, m, p1, dm + scr._tt(v, p2, p1), d1 - a1 + 1, C[i + 2:])
            if m and scr._ok(v, m):
                out.append(Move.one(v, "two_opt", m))
    return out


def reshuttle(scr: Screen, calls, rng: np.random.Generator) -> list[Move]:
    out = []
    P, T = scr.inst.ports, scr.T
    for v, C in enumerate(calls):
        if not C:
            continue
        for i in range(len(C)):
            pi, _, di = C[i]
            for p1 in scr.nb[pi]:
                if p1 == pi or not P[p1].tanks:
                    continue
                for p2 in scr.nb[p1]:
                    if p2 == p1 or not P[p2].tanks or P[p2].kind == P[p1].kind or p1 not in scr.nb[p2]:
                        continue
                    route, last, dl = list(C[:i + 1]), pi, di
                    nxt = (p1, p2)
                    k = 0
                    while True:
                        p = nxt[k % 2]
                        a = dl + scr._tt(v, last, p)
                        if a > T:
                            break
                        d = min(a + P[p].min_stay - 1, T)
                        route.append((p, a, d))
                        last, dl, k = p, d, k + 1
                    if len(route) > i + 1 and scr._ok(v, route):
                        out.append(Move.one(v, "reshuttle", route))
    if len(out) > RESHUTTLE_MAX:
        out = [out[j] for j in rng.choice(len(out), RESHUTTLE_MAX, replace=False)]
    return out


def extra_moves(scr: Screen, calls, rng: np.random.Generator) -> list[Move]:
    return relocate(scr, calls) + exchange(scr, calls) + two_opt(scr, calls) + reshuttle(scr, calls, rng)
