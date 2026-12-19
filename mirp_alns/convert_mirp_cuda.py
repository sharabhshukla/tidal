"""Convert a mirp-cuda benchmark instance (examples/benchmark_*_days.py) to this solver's JSON format.

    python -m mirp_alns.convert_mirp_cuda --days 30 --repo ~/PycharmProjects/mirp-cuda --out x.json

The instance is built by mirp-cuda's own `build_instance()`. Sea distances come from mirp-cuda's
own `sea_distance_nm()` (searoute marine network, nautical miles), written as `distance_nm`.
Mapping (one period = one day):
  tank bounds  = capacity * [min_capacity, max_capacity]; soft limits are dropped (mirp-cuda's
                 final MILP also runs without them)
  rates        = production/consumption min_rate..max_rate (already kt per period)
  price        = unit_cost at producers, unit_revenue at consumers
  stays        = [ceil(min_turnaround / period_hours), floor(max_turnaround / period_hours)]
  cost_per_nm  = average_fuel_per_nm * fuel_cost_per_unit;  charter = 0
  handling     = operating_limits.max_quantity;  operating_cost = operating_limits.operating_cost
  start_port   = the port at the vessel's initial position
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path


def _value(x):
    return getattr(x, "value", x)


def convert(repo: Path, days: int) -> dict:
    sys.path.insert(0, str(repo))  # mirp-cuda's `src` package
    spec = importlib.util.spec_from_file_location("bench", repo / "examples" / f"benchmark_{days}_days.py")
    if spec is None or not (repo / "examples" / f"benchmark_{days}_days.py").exists():
        spec = importlib.util.spec_from_file_location("bench", repo / "examples" / "benchmark_30_days.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    from src.utils.sea_routes import sea_distance_nm

    data = bench.build_instance(days)
    ph = float(data.period_hours)
    limits = {(lim.vessel, lim.node): lim for lim in data.operating_limits}
    holding = {n.name: getattr(n, "inventory_holding_cost", 0.0) for n in data.nodes}
    if any(holding.values()):
        raise SystemExit(f"inventory holding costs are not modelled here: {holding}")

    ports = []
    for node in data.nodes:
        producer = _value(node.node_type).lower().startswith("prod")
        policies = node.production_rate if producer else node.consumption_rate
        tanks = []
        for product, tank in node.tanks.items():
            pol = policies.get(product)
            tanks.append(dict(
                product=_value(product),
                tank_min=tank.capacity * tank.min_capacity, tank_max=tank.capacity * tank.max_capacity,
                initial=tank.initial_inventory,
                rate_min=pol.min_rate if pol else 0.0, rate_max=pol.max_rate if pol else 0.0,
                price=(pol.unit_cost if producer else pol.unit_revenue) if pol else 0.0))
        ports.append(dict(
            name=node.name, kind="producer" if producer else "consumer",
            x=node.location.lon, y=node.location.lat, tanks=tanks, port_fee=node.port_call_fee,
            min_stay=max(1, math.ceil(node.min_turnaround_time / ph - 1e-9)),
            max_stay=max(1, math.floor(node.max_turnaround_time / ph + 1e-9))))

    at = {(n.location.lat, n.location.lon): n.name for n in data.nodes}
    ships = []
    for v in data.fleet.vessels:
        lim = {limits[v.name, n.name].max_quantity for n in data.nodes}
        opc = {limits[v.name, n.name].operating_cost for n in data.nodes}
        if len(lim) != 1 or len(opc) != 1:
            raise SystemExit(f"{v.name}: port-specific handling limits are not modelled here")
        ships.append(dict(
            name=v.name, capacity=v.capacity, speed_kn=v.average_speed,
            cost_per_nm=v.average_fuel_per_nm * data.fuel_cost_per_unit, charter_per_day=0.0,
            handling_per_period=lim.pop(), operating_cost=opc.pop(),
            start_port=at[(v.initial_position.lat, v.initial_position.lon)],
            start_period=int(getattr(v, "initial_period", 1) or 1),
            initial_load={_value(k): q for k, q in (v.initial_load or {}).items()}))

    dist = {a.name: {b.name: (0.0 if a.name == b.name else round(sea_distance_nm(a.location, b.location), 1))
                     for b in data.nodes} for a in data.nodes}
    return dict(name=data.name, horizon=int(data.horizon), products=[_value(p) for p in data.products],
                ports=ports, ships=ships, distance_nm=dist,
                generator=dict(source="mirp-cuda examples/benchmark_%d_days.py" % days, distances="searoute"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--repo", type=Path, default=Path.home() / "PycharmProjects" / "mirp-cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    inst = convert(args.repo.expanduser(), args.days)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(inst, indent=1))
    print(f"{inst['name']}: {len(inst['ships'])} ships, {len(inst['ports'])} ports, "
          f"{len(inst['products'])} products, {inst['horizon']} days -> {args.out}")


if __name__ == "__main__":
    main()
