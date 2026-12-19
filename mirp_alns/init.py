"""Warm start: the routes of an existing schedule (e.g. yesterday's plan), re-decoded by the exact LP."""

from __future__ import annotations

import json

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.routes import route_from_calls


def from_schedule(dec: Decoder, path: str) -> Solution | None:
    sched = json.loads(open(path).read())
    by_name = {e["ship"]: e["calls"] for e in sched["ships"]}
    routes = [route_from_calls(dec.inst, dec.ix[v], by_name.get(s.name, []), operate=True)
              for v, s in enumerate(dec.inst.ships)]
    return dec.decode(routes)


def from_routes_of(dec: Decoder, sched: dict) -> Solution | None:
    """Re-decode the routes (with their operating periods) of a schedule dict."""
    by_name = {e["ship"]: e["calls"] for e in sched["ships"]}
    routes = [route_from_calls(dec.inst, dec.ix[v], by_name.get(s.name, []), operate=True)
              for v, s in enumerate(dec.inst.ships)]
    return dec.decode(routes)


def from_monolith(dec: Decoder, *, time_limit: float, seed: int, threads: int | None) -> Solution | None:
    """First feasible plan from cuOpt on the whole (sparsified) model: the fallback start when neither
    the all-idle plan nor the shuttle plan is feasible. Useful for small instances only."""
    from mirp_alns.lp import solve_cuopt
    from mirp_alns.monolith import build_monolith, extract_schedule

    m = build_monolith(dec.inst, dec.nets)
    res = solve_cuopt(m.b, time_limit=time_limit, seed=seed, threads=threads, deterministic=False, callback=False)
    if res.x is None:
        return None
    return from_routes_of(dec, extract_schedule(m, res.x))
