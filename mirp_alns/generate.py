"""Deterministic generator for the dev / heldout / stress instance sets.

Economics follow the research prompt: producers sell at $50/kt with flexible
production 0..(10-20) kt/day per product; consumers buy at $100/kt and consume
0.3-1.0 kt/day per product (sales are a decision in [0, rate_max]; unmet
demand is lost revenue, never a violation). Geography is regional (hundreds of
nm between ports) so that a $50/kt margin can pay for sailing; ship classes,
fees and charter rates are scaled to that margin.

    python -m mirp_alns.generate            # (re)writes mirp_alns/data/{dev,heldout,stress}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PRODUCTS = ["product_a", "product_f", "product_b", "product_c", "product_e", "product_d"]

# class name, capacity kt, speed kn, $/nm, charter $/day, handling kt/period
SHIP_CLASSES = [
    ("small", 15.0, 12.0, 0.25, 30.0, 10.0),
    ("medium", 25.0, 13.0, 0.35, 50.0, 15.0),
    ("large", 40.0, 14.0, 0.50, 70.0, 20.0),
]


@dataclass(frozen=True)
class Spec:
    name: str
    producers: int
    consumers: int
    ships: int
    products: int
    horizon: int
    seed: int
    width: float = 600.0  # nm
    height: float = 400.0
    coverage: float = 0.8  # P(consumer handles a product)
    producer_split: bool = False  # producers make only a subset of products
    skew: bool = False  # one product carries most demand
    fleet_mix: tuple[float, float, float] = (0.3, 0.4, 0.3)


DEV = [
    Spec("dev01_p2c6_s4_k3", 2, 6, 4, 3, 30, 101),
    Spec("dev02_p3c8_s6_k5", 3, 8, 6, 5, 30, 102),
    Spec("dev03_p2c10_s6_k4_skew", 2, 10, 6, 4, 30, 103, skew=True),
    Spec("dev04_p4c8_s8_k6_split", 4, 8, 8, 6, 30, 104, producer_split=True),
    Spec("dev05_p3c9_s5_k5_smallfleet", 3, 9, 5, 5, 30, 105, fleet_mix=(0.8, 0.2, 0.0)),
    Spec("dev06_p2c8_s10_k5_bigfleet", 2, 8, 10, 5, 30, 106),
    Spec("dev07_p3c12_s8_k5_sparse", 3, 12, 8, 5, 30, 107, coverage=0.45, width=800, height=500),
]
HELDOUT = [
    Spec("ho01_p3c10_s8_k5_60d", 3, 10, 8, 5, 60, 201),
    Spec("ho02_p4c12_s10_k6_60d_split", 4, 12, 10, 6, 60, 202, producer_split=True),
    Spec("ho03_p3c10_s8_k5_90d", 3, 10, 8, 5, 90, 203),
    Spec("ho04_p4c14_s12_k5_90d_skew", 4, 14, 12, 5, 90, 204, skew=True, width=800, height=500),
]
STRESS = [
    Spec("stress01_p20c80_s100_k5_180d", 20, 80, 100, 5, 180, 301, width=2000, height=1400),
]


def build(spec: Spec) -> dict:
    rng = np.random.default_rng(spec.seed)
    products = PRODUCTS[: spec.products]
    ports = []

    def coord(scale: float) -> float:
        return round(float(rng.uniform(0, scale)), 1)

    produced = []
    for i in range(spec.producers):
        if spec.producer_split and spec.producers > 1:
            k = max(1, int(np.ceil(len(products) / 2)))
            subset = sorted(rng.choice(len(products), size=k, replace=False).tolist())
        else:
            subset = list(range(len(products)))
        produced.append(subset)
    covered = set().union(*map(set, produced))
    for j, _ in enumerate(products):  # every product has at least one producer
        if j not in covered:
            produced[j % spec.producers].append(j)
    for i, subset in enumerate(produced):
        tanks = []
        for j in sorted(subset):
            cap = round(float(rng.uniform(80, 120)), 1)
            tanks.append(dict(product=products[j], tank_min=0.0, tank_max=cap, initial=round(0.4 * cap, 1),
                              rate_min=0.0, rate_max=round(float(rng.uniform(10, 20)), 2), price=50.0))
        ports.append(dict(name=f"P{i + 1:02d}", kind="producer", x=coord(spec.width), y=coord(spec.height),
                          tanks=tanks, port_fee=50.0, min_stay=1, max_stay=3))

    weights = np.ones(len(products))
    if spec.skew:
        weights = np.full(len(products), 0.45)
        weights[0] = 1.0
    for i in range(spec.consumers):
        handled = [j for j in range(len(products)) if rng.random() < spec.coverage]
        if not handled:
            handled = [int(rng.integers(len(products)))]
        tanks = []
        for j in handled:
            # skewed instances: the heavy product draws 0.3-1.0, the others 0.3-0.45
            demand = float(rng.uniform(0.3, 0.3 + 0.7 * weights[j] if weights[j] < 1 else 1.0))
            demand = min(demand, 0.45) if weights[j] < 1 else demand
            cap = round(demand * float(rng.uniform(12, 25)), 1)
            tanks.append(dict(product=products[j], tank_min=round(0.05 * cap, 2), tank_max=cap,
                              initial=round(float(rng.uniform(0.2, 0.6)) * cap, 1),
                              rate_min=0.0, rate_max=round(demand, 3), price=100.0))
        ports.append(dict(name=f"C{i + 1:02d}", kind="consumer", x=coord(spec.width), y=coord(spec.height),
                          tanks=tanks, port_fee=50.0, min_stay=1, max_stay=3))

    ships = []
    classes = rng.choice(len(SHIP_CLASSES), size=spec.ships, p=np.array(spec.fleet_mix) / sum(spec.fleet_mix))
    for s, c in enumerate(sorted(classes.tolist())):
        cls, cap, speed, cpm, charter, handling = SHIP_CLASSES[c]
        ships.append(dict(name=f"V{s + 1:02d}_{cls}", capacity=cap, speed_kn=speed, cost_per_nm=cpm,
                          charter_per_day=charter, handling_per_period=handling, operating_cost=50.0,
                          start_port=f"P{int(rng.integers(spec.producers)) + 1:02d}", start_period=1,
                          initial_load={}))
    return dict(name=spec.name, horizon=spec.horizon, products=products, ports=ports, ships=ships,
                generator=dict(seed=spec.seed, spec=spec.__dict__ | {"fleet_mix": list(spec.fleet_mix)}))


def main() -> None:
    root = Path(__file__).resolve().parent / "data"
    for folder, specs in (("dev", DEV), ("heldout", HELDOUT), ("stress", STRESS)):
        out = root / folder
        out.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            (out / f"{spec.name}.json").write_text(json.dumps(build(spec), indent=1) + "\n")
            print(f"wrote {out / spec.name}.json")


if __name__ == "__main__":
    main()
