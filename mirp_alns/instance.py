"""Multi-product MIRP instance: JSON schema, loader and derived travel data.

Quantities are kt, money is $, one period is one day. Ports are producers or
consumers; each has a tank per product it handles. Ships share one capacity
across all products and may load/discharge several products per period.

Economics (profit = revenue - purchases - sailing - port - operating - charter):
  * producers sell product to us at `price` $/kt; production g in [0, rate_max]
  * consumers buy at `price` $/kt; sales s in [rate_min, rate_max] per period
  * sailing cost = distance_nm * ship.cost_per_nm; port fee per arrival
  * operating cost per period in which a ship loads/discharges
  * charter cost = charter_per_day * horizon for every ship that leaves idle

Travel time = max(1, ceil(distance / (speed * 24))) periods. The distance is the Euclidean
distance between port coordinates (nm), rounded to 0.1 nm, unless the instance gives an explicit
`distance_nm` matrix ({from port: {to port: nm}}, e.g. sea-route distances from searoute).
verify.py re-derives Euclidean distances from the raw JSON; for instances with `distance_nm`
use verify_sea.py, which runs the same checks with the given matrix.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Tank:
    product: str
    tank_min: float
    tank_max: float
    initial: float
    rate_min: float
    rate_max: float
    price: float


@dataclass(frozen=True)
class Port:
    name: str
    kind: str  # "producer" | "consumer"
    x: float
    y: float
    tanks: dict[str, Tank]
    port_fee: float
    min_stay: int
    max_stay: int

    @property
    def is_producer(self) -> bool:
        return self.kind == "producer"


@dataclass(frozen=True)
class Ship:
    name: str
    capacity: float
    speed_kn: float
    cost_per_nm: float
    charter_per_day: float
    handling_per_period: float
    operating_cost: float
    start_port: str
    start_period: int
    initial_load: dict[str, float]


@dataclass
class Instance:
    name: str
    horizon: int
    products: list[str]
    ports: list[Port]
    ships: list[Ship]
    raw: dict = field(repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.port_index = {p.name: i for i, p in enumerate(self.ports)}
        self.ship_index = {s.name: i for i, s in enumerate(self.ships)}
        n = len(self.ports)
        self.distance = [[0.0] * n for _ in range(n)]
        given = self.raw.get("distance_nm")
        for i, a in enumerate(self.ports):
            for j, b in enumerate(self.ports):
                if i != j:
                    self.distance[i][j] = (float(given[a.name][b.name]) if given
                                           else round(math.hypot(a.x - b.x, a.y - b.y), 1))

    def travel_time(self, ship: Ship, i: int, j: int) -> int:
        return max(1, math.ceil(self.distance[i][j] / (ship.speed_kn * 24.0) - 1e-9))

    def sail_cost(self, ship: Ship, i: int, j: int) -> float:
        return self.distance[i][j] * ship.cost_per_nm

    def route_cost(self, ship: Ship, ports: list[int]) -> float:
        """Charter for the whole horizon plus sailing and the port fee of every leg; 0 for an idle ship."""
        if not ports:
            return 0.0
        c = ship.charter_per_day * self.horizon
        for i, j in zip(ports, ports[1:]):
            c += self.sail_cost(ship, i, j) + self.ports[j].port_fee
        return c


def instance_from_dict(d: dict) -> Instance:
    ports = [
        Port(
            name=p["name"], kind=p["kind"], x=float(p["x"]), y=float(p["y"]),
            tanks={t["product"]: Tank(**t) for t in p["tanks"]},
            port_fee=float(p["port_fee"]), min_stay=int(p["min_stay"]), max_stay=int(p["max_stay"]),
        )
        for p in d["ports"]
    ]
    ships = [Ship(**{**s, "initial_load": dict(s.get("initial_load", {}))}) for s in d["ships"]]
    return Instance(d["name"], int(d["horizon"]), list(d["products"]), ports, ships, raw=d)


def load_instance(path: str | Path) -> Instance:
    return instance_from_dict(json.loads(Path(path).read_text()))
