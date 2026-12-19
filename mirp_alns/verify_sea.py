"""verify.py for instances with an explicit distance matrix (`distance_nm`, e.g. sea routes).

verify.py is frozen and derives Euclidean distances from port coordinates. This wrapper runs the
same checks with the instance's own matrix by replacing only that distance lookup; every other
rule is verify.py's. Instances without `distance_nm` are verified exactly as by verify.py.

    python -m mirp_alns.verify_sea <instance.json> <schedule.json>
"""

from __future__ import annotations

import json
import sys

from mirp_alns import verify as _v

_euclidean = _v._travel


def _travel(inst: dict):
    given = inst.get("distance_nm")
    if not given:
        return _euclidean(inst)
    ports = {p["name"]: p for p in inst["ports"]}
    dist = {(a, b): float(given[a][b]) for a in ports for b in ports if a != b}
    return ports, dist


def verify(inst: dict, sched: dict) -> dict:
    _v._travel = _travel
    try:
        return _v.verify(inst, sched)
    finally:
        _v._travel = _euclidean


if __name__ == "__main__":
    rep = verify(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
    print(("FEASIBLE" if rep["feasible"] else "INFEASIBLE") + f"  profit={rep['profit_unchecked']:.2f}"
          f"  ships_used={rep['ships_used']}  errors={rep['n_errors']}")
    for e in rep["errors"][:20]:
        print("  ", e)
    sys.exit(0 if rep["feasible"] else 1)
