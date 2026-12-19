#!/usr/bin/env python3
"""FROZEN independent verifier for MIRP schedules.

    python verify.py <instance.json> <schedule.json> [--json]

Imports nothing from the solver code. It re-derives distances, travel times
and costs from the raw instance JSON, simulates every ship load and every port
tank, and recomputes profit itself; any objective reported by a solver is
ignored. There are no slacks or penalties: any violation => infeasible.

Schedule format
---------------
{
  "instance": "<name>",
  "ships": [ {"ship": "<name>",
              "calls": [ {"port": "<name>", "arrival": t, "departure": t2,
                          "operations": [ {"period": t, "product": "<k>", "quantity": q}, ... ]}, ... ]}, ... ],
  "port_rates": { "<port>": { "<product>": [r_1, ..., r_T] } }   # production (producer) / sales (consumer)
}
A ship with an empty call list is idle (not chartered). Quantities are loads at
producers and discharges at consumers. Inventory is checked at the end of every
period: I_t = I_{t-1} + production + discharges - sales - loads.

Rules checked
-------------
* every ship of the instance appears exactly once; ports/products exist
* first call at the ship's start port with arrival == start_period
* calls chronological, consecutive ports differ, arrival_next >= departure + travel_time
* visit length (departure - arrival + 1) in [min_stay, max_stay]; a visit that
  ends in the last period may be shorter than min_stay
* operations inside their call's periods, at a port tank of that product,
  quantity >= 0, at most one entry per (call, period, product)
* per period handled total <= ship.handling_per_period
* ship load per product >= 0 and total <= capacity in every period
* port rates within [rate_min, rate_max], inventories within [tank_min, tank_max]

Profit = sales revenue - purchases - sailing - port fees (every arrival after the
first call) - operating cost (periods with any positive quantity) - charter
(charter_per_day * horizon for every ship with at least one call).
"""

from __future__ import annotations

import argparse
import json
import math
import sys

TOL = 1e-4  # kt; absolute numeric tolerance for every quantity check


def _travel(inst: dict) -> tuple[dict, dict]:
    ports = {p["name"]: p for p in inst["ports"]}
    dist = {}
    for a in ports.values():
        for b in ports.values():
            if a["name"] != b["name"]:
                dist[a["name"], b["name"]] = round(math.hypot(a["x"] - b["x"], a["y"] - b["y"]), 1)
    return ports, dist


def verify(inst: dict, sched: dict) -> dict:
    errors: list[str] = []
    T = int(inst["horizon"])
    ports, dist = _travel(inst)
    ships = {s["name"]: s for s in inst["ships"]}
    tanks = {(p["name"], t["product"]): t for p in inst["ports"] for t in p["tanks"]}
    # net flow into each tank from ships, per period
    ship_flow = {key: [0.0] * (T + 1) for key in tanks}
    cost = dict(sailing=0.0, port_fees=0.0, operating=0.0, charter=0.0, purchases=0.0)
    revenue = 0.0
    used_ships = 0

    if sched.get("instance") != inst["name"]:
        errors.append(f"schedule is for instance {sched.get('instance')!r}, not {inst['name']!r}")
    names = [s.get("ship") for s in sched.get("ships", [])]
    if sorted(names) != sorted(ships):
        errors.append("schedule must list every ship exactly once")

    for entry in sched.get("ships", []):
        name = entry.get("ship")
        ship = ships.get(name)
        if ship is None:
            continue
        calls = entry.get("calls", [])
        if not calls:
            continue
        used_ships += 1
        cost["charter"] += ship["charter_per_day"] * T
        delta = {k: [0.0] * (T + 2) for k in inst["products"]}  # load change per product per period
        handled = {}
        for c, call in enumerate(calls):
            where = f"{name} call {c}"
            port = ports.get(call.get("port"))
            if port is None:
                errors.append(f"{where}: unknown port {call.get('port')!r}")
                continue
            a, d = int(call["arrival"]), int(call["departure"])
            if not (1 <= a <= d <= T):
                errors.append(f"{where}: periods {a}..{d} outside 1..{T}")
                continue
            length = d - a + 1
            if length > port["max_stay"] or (length < port["min_stay"] and d != T):
                errors.append(f"{where}: stay of {length} periods violates [{port['min_stay']}, {port['max_stay']}]")
            if c == 0:
                if port["name"] != ship["start_port"] or a != int(ship["start_period"]):
                    errors.append(f"{where}: must start at {ship['start_port']} in period {ship['start_period']}")
            else:
                prev = calls[c - 1]
                if prev["port"] == port["name"]:
                    errors.append(f"{where}: consecutive calls at the same port")
                elif (prev["port"], port["name"]) in dist:
                    dd = dist[prev["port"], port["name"]]
                    tt = max(1, math.ceil(dd / (ship["speed_kn"] * 24.0) - 1e-9))
                    if a < int(prev["departure"]) + tt:
                        errors.append(f"{where}: arrives {a}, earliest {int(prev['departure']) + tt}")
                    cost["sailing"] += dd * ship["cost_per_nm"]
                    cost["port_fees"] += port["port_fee"]
            seen = set()
            for op in call.get("operations", []):
                t, k, qty = int(op["period"]), op["product"], float(op["quantity"])
                if not (a <= t <= d):
                    errors.append(f"{where}: operation in period {t} outside visit {a}..{d}")
                    continue
                if (port["name"], k) not in tanks:
                    errors.append(f"{where}: port {port['name']} has no {k} tank")
                    continue
                if (t, k) in seen:
                    errors.append(f"{where}: duplicate operation ({t}, {k})")
                seen.add((t, k))
                if qty < -TOL or not math.isfinite(qty):
                    errors.append(f"{where}: invalid quantity {qty}")
                    continue
                qty = max(qty, 0.0)
                handled[t] = handled.get(t, 0.0) + qty
                if port["kind"] == "producer":
                    delta[k][t] += qty
                    ship_flow[port["name"], k][t] -= qty
                else:
                    delta[k][t] -= qty
                    ship_flow[port["name"], k][t] += qty
        for t, total in handled.items():
            if total > ship["handling_per_period"] + TOL:
                errors.append(f"{name}: handles {total:.4f} > {ship['handling_per_period']} in period {t}")
            if total > TOL:
                cost["operating"] += ship["operating_cost"]
        load = {k: float(ship.get("initial_load", {}).get(k, 0.0)) for k in inst["products"]}
        for t in range(1, T + 1):
            for k in load:
                load[k] += delta[k][t]
                if load[k] < -TOL:
                    errors.append(f"{name}: negative {k} load {load[k]:.4f} in period {t}")
            if sum(load.values()) > ship["capacity"] + TOL:
                errors.append(f"{name}: load {sum(load.values()):.4f} > capacity {ship['capacity']} in period {t}")

    rates = sched.get("port_rates", {})
    for (pname, k), tank in tanks.items():
        series = rates.get(pname, {}).get(k)
        if series is None or len(series) != T:
            errors.append(f"{pname}/{k}: port_rates must give {T} values")
            continue
        producer = ports[pname]["kind"] == "producer"
        inv = float(tank["initial"])
        for t in range(1, T + 1):
            r = float(series[t - 1])
            if not (tank["rate_min"] - TOL <= r <= tank["rate_max"] + TOL):
                errors.append(f"{pname}/{k}: rate {r:.4f} outside [{tank['rate_min']}, {tank['rate_max']}] in period {t}")
            inv += (r if producer else -r) + ship_flow[pname, k][t]
            if producer:
                cost["purchases"] += r * tank["price"]
            else:
                revenue += r * tank["price"]
            if inv < tank["tank_min"] - TOL or inv > tank["tank_max"] + TOL:
                errors.append(f"{pname}/{k}: inventory {inv:.4f} outside [{tank['tank_min']}, {tank['tank_max']}] "
                              f"in period {t}")

    profit = revenue - sum(cost.values())
    return dict(feasible=not errors, profit=profit if not errors else None, profit_unchecked=profit,
                revenue=revenue, costs=cost, ships_used=used_ships, n_errors=len(errors), errors=errors[:50])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("instance")
    ap.add_argument("schedule")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args()
    with open(args.instance) as f:
        inst = json.load(f)
    with open(args.schedule) as f:
        sched = json.load(f)
    rep = verify(inst, sched)
    if args.json:
        print(json.dumps(rep, indent=1))
    else:
        print(("FEASIBLE" if rep["feasible"] else "INFEASIBLE") + f"  profit={rep['profit_unchecked']:.2f}"
              f"  ships_used={rep['ships_used']}  errors={rep['n_errors']}")
        for e in rep["errors"][:20]:
            print("  -", e)
    sys.exit(0 if rep["feasible"] else 1)


if __name__ == "__main__":
    main()
