"""verify.py for instances with an explicit distance matrix (`distance_nm`, e.g. sea routes).

verify.py derives Euclidean distances from port coordinates. This wrapper runs the
same checks with the instance's own matrix by replacing only that distance lookup; every other
rule is verify.py's. Instances without `distance_nm` are verified exactly as by verify.py, so this is
the checker the API uses.

    python -m mirp_alns.verify_sea <instance.json> <schedule.json> [--json]
"""

from __future__ import annotations

import types

from mirp_alns import verify as _v

_euclidean = _v._travel


def _travel(inst: dict):
    given = inst.get("distance_nm")
    if not given:
        return _euclidean(inst)
    ports = {p["name"]: p for p in inst["ports"]}
    dist = {(a, b): float(given[a][b]) for a in ports for b in ports if a != b}
    return ports, dist


# verify.py's verify() with its own globals, in which _travel is the function above: no shared state
# is changed, so concurrent calls (the API verifies in worker threads) are safe.
verify = types.FunctionType(_v.verify.__code__, {**vars(_v), "_travel": _travel}, "verify")


if __name__ == "__main__":
    _v._travel = _travel  # verify.py's own CLI (same output, plus --json) with the matrix-aware lookup
    _v.main()
