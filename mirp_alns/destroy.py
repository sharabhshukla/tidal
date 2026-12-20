"""Destroy operators. Each returns a Neighbourhood (free ships, time window).

All randomness comes from the numpy Generator passed in (deterministic).
`size` is the target number of free route binaries; operators pick the number
of ships and the window length to stay near it.
"""

from __future__ import annotations

import numpy as np

from mirp_alns.network import calls_of
from mirp_alns.submip import Neighbourhood

MIN_WINDOW = 10  # periods; shorter windows cannot fit a load-sail-discharge cycle


class Ctx:
    """Per-instance data the operators need (built once)."""

    def __init__(self, dec):
        self.inst = dec.inst
        self.nets = dec.nets
        # free binaries per ship per period (average over the network)
        self.arcs_per_period = np.array([n.n_arcs / dec.inst.horizon for n in dec.nets])


def _visits(ctx: Ctx, sol) -> list[list[tuple[int, int, int]]]:
    """(port index, arrival, departure) per ship."""
    return [calls_of(ctx.inst, ctx.nets[v], r) for v, r in enumerate(sol.routes)]


def lost_sales(inst, sol) -> dict[tuple[int, str], np.ndarray]:
    """Per consumer tank: rate_max - sales, per period (unmet demand)."""
    out = {}
    for p, port in enumerate(inst.ports):
        if port.is_producer:
            continue
        for k, tank in port.tanks.items():
            sales = np.asarray(sol.schedule["port_rates"][port.name][k])
            out[p, k] = np.maximum(tank.rate_max - sales, 0.0)
    return out


def _window(ctx: Ctx, rng, ships, size: float, centre: int | None = None) -> tuple[int, int]:
    T = ctx.inst.horizon
    per = float(sum(ctx.arcs_per_period[v] for v in ships))
    L = int(np.clip(size / max(per, 1.0), min(MIN_WINDOW, T), T))
    if centre is None:
        t1 = int(rng.integers(1, T - L + 2))
    else:
        t1 = int(np.clip(centre - L // 2, 1, T - L + 1))
    return t1, t1 + L - 1


def _n_ships(ctx: Ctx, size: float, full_horizon: bool) -> int:
    T = ctx.inst.horizon
    per = float(np.mean(ctx.arcs_per_period)) * (T if full_horizon else max(6, T // 3))
    return int(np.clip(round(size / per), 1, len(ctx.inst.ships)))


def random_ships(ctx: Ctx, sol, rng, size: float, full_horizon: bool = True) -> Neighbourhood:
    """Few random ships, over the whole horizon when it fits the size target."""
    k = _n_ships(ctx, size, full_horizon)
    ships = tuple(sorted(rng.choice(len(ctx.inst.ships), size=k, replace=False).tolist()))
    return Neighbourhood(ships, *_window(ctx, rng, ships, size))


def time_window(ctx: Ctx, sol, rng, size: float) -> Neighbourhood:
    """More random ships, over a shorter window."""
    return random_ships(ctx, sol, rng, size, full_horizon=False)


def related_ships(ctx: Ctx, sol, rng, size: float) -> Neighbourhood:
    """A seed ship and the ships whose visits are closest to it in port and time."""
    inst = ctx.inst
    visits = _visits(ctx, sol)
    seed = int(rng.integers(len(inst.ships)))
    t1, t2 = _window(ctx, rng, [seed], size / 2)
    mine = [(p, a) for p, a, d in visits[seed] if t1 <= a <= t2] or [(inst.port_index[inst.ships[seed].start_port], t1)]

    def score(v):
        if v == seed:
            return -1.0
        best = 1e9
        for p, a, _ in visits[v] or [(inst.port_index[inst.ships[v].start_port], 1, 1)]:
            for q, b in mine:
                best = min(best, inst.distance[p][q] / 300.0 + abs(a - b))
        return best
    k = _n_ships(ctx, size, False) + 1
    ranked = sorted(range(len(inst.ships)), key=lambda v: (score(v), v))[:k]
    t1, t2 = _window(ctx, rng, ranked, size, centre=(t1 + t2) // 2)
    return Neighbourhood(tuple(sorted(ranked)), t1, t2)


def critical_port(ctx: Ctx, sol, rng, size: float) -> Neighbourhood:
    """Consumer tank with most lost sales: free ships near it around the shortfall."""
    inst = ctx.inst
    lost = lost_sales(inst, sol)
    keys = sorted(lost, key=lambda k: (-float(lost[k].sum()), k))
    top = keys[: max(1, len(keys) // 5)]
    p, k = top[int(rng.integers(len(top)))]
    arr = lost[p, k]
    centre = int(np.argmax(arr)) + 1 if arr.sum() > 0 else int(rng.integers(1, inst.horizon + 1))
    visits = _visits(ctx, sol)

    def dist(v):
        locs = [q for q, a, d in visits[v] if abs(a - centre) <= 5] or [inst.port_index[inst.ships[v].start_port]]
        return min(inst.distance[q][p] for q in locs)
    n = _n_ships(ctx, size, False)
    ships = sorted(range(len(inst.ships)), key=lambda v: (dist(v), v))[:n]
    t1, t2 = _window(ctx, rng, ships, size, centre=centre)
    return Neighbourhood(tuple(sorted(ships)), t1, t2)


def product_shortfall_op(ctx: Ctx, sol, rng, size: float) -> Neighbourhood:
    """Product with the largest unmet demand: free the ships that carry it least, plus idle ships."""
    inst = ctx.inst
    short = {k: 0.0 for k in inst.products}
    for (_, k), arr in lost_sales(inst, sol).items():
        short[k] += float(arr.sum())
    prod = max(sorted(short), key=lambda k: short[k])
    carried = np.zeros(len(inst.ships))
    for e in sol.schedule["ships"]:
        v = inst.ship_index[e["ship"]]
        carried[v] = sum(o["quantity"] for c in e["calls"] for o in c["operations"] if o["product"] == prod)
    n = _n_ships(ctx, size, False)
    ships = sorted(range(len(inst.ships)), key=lambda v: (carried[v], v))[:n]
    t1, t2 = _window(ctx, rng, ships, size)
    return Neighbourhood(tuple(sorted(ships)), t1, t2)


OPERATORS = {
    "random_ships": random_ships,
    "time_window": time_window,
    "related_ships": related_ships,
    "critical_port": critical_port,
    "product_shortfall": product_shortfall_op,
}
