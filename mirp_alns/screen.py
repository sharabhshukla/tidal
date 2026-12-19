"""Cheap NumPy screens over a decoded solution (no solver calls).

They rank where to destroy: which ships earn least, which port tanks lose the
most sales or sit at a limit, which products are short. Exact values always
come from the decoder.
"""

from __future__ import annotations

import numpy as np

from mirp_alns.decoder import Solution
from mirp_alns.instance import Instance


def ship_contribution(inst: Instance, sol: Solution) -> np.ndarray:
    """Per ship: cargo value moved (discharges at sale price - loads at purchase price) minus own costs.
    Idle ships score 0."""
    T = inst.horizon
    out = np.zeros(len(inst.ships))
    for entry in sol.schedule["ships"]:
        v = inst.ship_index[entry["ship"]]
        ship = inst.ships[v]
        calls = entry["calls"]
        if not calls:
            continue
        val = -ship.charter_per_day * T
        periods = set()
        for prev, call in zip(calls, calls[1:]):
            i, j = inst.port_index[prev["port"]], inst.port_index[call["port"]]
            val -= inst.sail_cost(ship, i, j) + inst.ports[j].port_fee
        for call in calls:
            port = inst.port(call["port"])
            for o in call["operations"]:
                price = port.tanks[o["product"]].price
                val += o["quantity"] * (price if not port.is_producer else -price)
                periods.add(o["period"])
        out[v] = val - ship.operating_cost * len(periods)
    return out


def lost_sales(inst: Instance, sol: Solution) -> dict[tuple[int, str], np.ndarray]:
    """Per consumer tank: rate_max - sales, per period (unmet demand)."""
    out = {}
    for p, port in enumerate(inst.ports):
        if port.is_producer:
            continue
        for k, tank in port.tanks.items():
            sales = np.asarray(sol.schedule["port_rates"][port.name][k])
            out[p, k] = np.maximum(tank.rate_max - sales, 0.0)
    return out


def product_shortfall(inst: Instance, sol: Solution) -> dict[str, float]:
    short = {k: 0.0 for k in inst.products}
    for (_, k), arr in lost_sales(inst, sol).items():
        short[k] += float(arr.sum())
    return short


def ship_visits(inst: Instance, sol: Solution) -> list[list[tuple[int, int, int]]]:
    """(port index, arrival, departure) per ship."""
    out = [[] for _ in inst.ships]
    for entry in sol.schedule["ships"]:
        v = inst.ship_index[entry["ship"]]
        out[v] = [(inst.port_index[c["port"]], c["arrival"], c["departure"]) for c in entry["calls"]]
    return out
