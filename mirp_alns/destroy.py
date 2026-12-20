"""Destroy operators: each picks the ships to free and a time window, (ships, t1, t2).

All randomness comes from the numpy Generator passed in. `size` is the target number of free route
binaries; operators pick the number of ships and the window length to stay near it.
"""

from functools import partial

import numpy as np

MIN_WINDOW = 10  # periods; shorter windows cannot fit a load-sail-discharge cycle


def _window(dec, rng, ships, size: float, centre: int | None = None) -> tuple[int, int]:
    T = dec.inst.horizon
    per = float(sum(dec.nets[v].n_arcs / T for v in ships))  # free binaries per period
    L = int(np.clip(size / max(per, 1.0), min(MIN_WINDOW, T), T))
    if centre is None:
        t1 = int(rng.integers(1, T - L + 2))
    else:
        t1 = int(np.clip(centre - L // 2, 1, T - L + 1))
    return t1, t1 + L - 1


def _n_ships(dec, size: float, full_horizon: bool) -> int:
    T = dec.inst.horizon
    per = float(np.mean([n.n_arcs / T for n in dec.nets])) * (T if full_horizon else max(6, T // 3))
    return int(np.clip(round(size / per), 1, len(dec.inst.ships)))


def _pick(dec, rng, size: float, key, n: int, centre: int | None = None):
    """The n ships with the lowest key, and a window for them."""
    ships = sorted(range(len(dec.inst.ships)), key=lambda v: (key(v), v))[:n]
    return tuple(sorted(ships)), *_window(dec, rng, ships, size, centre)


def random_ships(dec, sol, rng, size: float, full_horizon: bool = True):
    """Few random ships, over the whole horizon when it fits the size target."""
    k = _n_ships(dec, size, full_horizon)
    ships = tuple(sorted(rng.choice(len(dec.inst.ships), size=k, replace=False).tolist()))
    return ships, *_window(dec, rng, ships, size)


def related_ships(dec, sol, rng, size: float):
    """A seed ship and the ships whose visits are closest to it in port and time."""
    inst = dec.inst
    visits = dec.visits(sol.routes)
    seed = int(rng.integers(len(inst.ships)))
    t1, t2 = _window(dec, rng, [seed], size / 2)
    mine = [(p, a) for p, a, d in visits[seed] if t1 <= a <= t2] or [(inst.port_index[inst.ships[seed].start_port], t1)]

    def score(v):
        if v == seed:
            return -1.0
        best = 1e9
        for p, a, _ in visits[v] or [(inst.port_index[inst.ships[v].start_port], 1, 1)]:
            for q, b in mine:
                best = min(best, inst.distance[p][q] / 300.0 + abs(a - b))
        return best
    return _pick(dec, rng, size, score, _n_ships(dec, size, False) + 1, centre=(t1 + t2) // 2)


def _lost_sales(inst, sol) -> dict[tuple[int, str], np.ndarray]:
    """Per consumer tank: rate_max - sales, per period (unmet demand)."""
    return {(p, k): np.maximum(tank.rate_max - np.asarray(sol.schedule["port_rates"][port.name][k]), 0.0)
            for p, port in enumerate(inst.ports) if not port.is_producer for k, tank in port.tanks.items()}


def critical_port(dec, sol, rng, size: float):
    """Consumer tank with most lost sales: free ships near it around the shortfall."""
    inst = dec.inst
    lost = _lost_sales(inst, sol)
    keys = sorted(lost, key=lambda k: (-float(lost[k].sum()), k))
    top = keys[: max(1, len(keys) // 5)]
    p, k = top[int(rng.integers(len(top)))]
    arr = lost[p, k]
    centre = int(np.argmax(arr)) + 1 if arr.sum() > 0 else int(rng.integers(1, inst.horizon + 1))
    visits = dec.visits(sol.routes)

    def dist(v):
        locs = [q for q, a, d in visits[v] if abs(a - centre) <= 5] or [inst.port_index[inst.ships[v].start_port]]
        return min(inst.distance[q][p] for q in locs)
    return _pick(dec, rng, size, dist, _n_ships(dec, size, False), centre=centre)


def product_shortfall(dec, sol, rng, size: float):
    """Product with the largest unmet demand: free the ships that carry it least, plus idle ships."""
    inst = dec.inst
    short = {k: 0.0 for k in inst.products}
    for (_, k), arr in _lost_sales(inst, sol).items():
        short[k] += float(arr.sum())
    prod = max(sorted(short), key=lambda k: short[k])
    carried = np.zeros(len(inst.ships))
    for e in sol.schedule["ships"]:
        v = inst.ship_index[e["ship"]]
        carried[v] = sum(o["quantity"] for c in e["calls"] for o in c["operations"] if o["product"] == prod)
    return _pick(dec, rng, size, lambda v: carried[v], _n_ships(dec, size, False))


OPERATORS = {
    "random_ships": random_ships,
    "time_window": partial(random_ships, full_horizon=False),  # more random ships, over a shorter window
    "related_ships": related_ships,
    "critical_port": critical_port,
    "product_shortfall": product_shortfall,
}
