"""Tamper tests for verify.py: a feasible schedule must pass, every mutation must fail.

    python -m mirp_alns.tests.test_verify <instance.json> <feasible schedule.json>
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify import verify  # noqa: E402


def busiest(sched):
    return max(sched["ships"], key=lambda s: sum(len(c["operations"]) for c in s["calls"]))


def mutations(inst, sched):
    ship = busiest(sched)
    calls = ship["calls"]
    spec = {s["name"]: s for s in inst["ships"]}[ship["ship"]]
    ops = [(c, o) for c in calls for o in c["operations"]]

    def m(fn):
        s = copy.deepcopy(sched)
        fn(s, busiest(s))
        return s

    yield "missing ship", m(lambda s, sh: s["ships"].remove(sh))
    yield "wrong start port", m(lambda s, sh: sh["calls"][0].update(port=[p["name"] for p in inst["ports"]
                                                                          if p["name"] != spec["start_port"]][0]))
    if len(calls) > 1:
        yield "sails too fast", m(lambda s, sh: sh["calls"][1].update(
            arrival=sh["calls"][0]["departure"], departure=max(sh["calls"][0]["departure"], sh["calls"][1]["departure"])))
        yield "same port twice", m(lambda s, sh: sh["calls"][1].update(port=sh["calls"][0]["port"]))
    yield "stay too long", m(lambda s, sh: sh["calls"][0].update(departure=sh["calls"][0]["arrival"] + 3))
    if ops:
        yield "over handling", m(lambda s, sh: [c for c in sh["calls"] if c["operations"]][0]["operations"][0]
                                 .update(quantity=spec["handling_per_period"] + 1))
        yield "op outside visit", m(lambda s, sh: [c for c in sh["calls"] if c["operations"]][0]["operations"][0]
                                    .update(period=[c for c in sh["calls"] if c["operations"]][0]["departure"] + 1))
        yield "negative qty", m(lambda s, sh: [c for c in sh["calls"] if c["operations"]][0]["operations"][0]
                                .update(quantity=-1.0))
        yield "discharge more than aboard", m(lambda s, sh: [
            o.update(quantity=o["quantity"] + 5.0)
            for c in sh["calls"] if inst_kind(inst, c["port"]) == "consumer" for o in c["operations"][:1]])
        yield "unknown tank", m(lambda s, sh: [c for c in sh["calls"] if c["operations"]][0]["operations"][0]
                                .update(product="no_such_product"))
    p0 = next(iter(sched["port_rates"]))
    k0 = next(iter(sched["port_rates"][p0]))
    yield "rate above max", m(lambda s, sh: s["port_rates"][p0][k0].__setitem__(0, 1e3))
    yield "rate list short", m(lambda s, sh: s["port_rates"][p0][k0].pop())
    cons = [p for p in inst["ports"] if p["kind"] == "consumer"][0]
    kc = cons["tanks"][0]["product"]
    yield "consumer tank drained", m(lambda s, sh: s["port_rates"][cons["name"]].__setitem__(
        kc, [cons["tanks"][0]["rate_max"]] * inst["horizon"]) if cons["tanks"][0]["initial"] <
        cons["tanks"][0]["rate_max"] * inst["horizon"] else s["port_rates"][cons["name"]][kc].__setitem__(0, -1.0))
    yield "wrong instance name", m(lambda s, sh: s.update(instance="other"))


def inst_kind(inst, name):
    return {p["name"]: p["kind"] for p in inst["ports"]}[name]


def main(inst_path: str, sched_path: str) -> None:
    inst = json.loads(Path(inst_path).read_text())
    sched = json.loads(Path(sched_path).read_text())
    base = verify(inst, sched)
    assert base["feasible"], base["errors"]
    print(f"original: FEASIBLE profit={base['profit']:.2f}")
    failed = 0
    for name, bad in mutations(inst, sched):
        rep = verify(inst, bad)
        ok = not rep["feasible"]
        failed += not ok
        print(f"  {'caught' if ok else 'MISSED'}  {name:28s} {rep['errors'][0] if rep['errors'] else ''}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
