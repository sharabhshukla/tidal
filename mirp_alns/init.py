"""Starting plans: the routes of an existing schedule (e.g. yesterday's plan), or cuOpt on the whole model."""

from __future__ import annotations

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.lp import solve_cuopt
from mirp_alns.monolith import build_monolith, extract_schedule
from mirp_alns.routes import route_from_calls


def from_schedule(dec: Decoder, sched: dict, threads: int | None = None) -> Solution | None:
    """Re-decode the routes (with their operating periods) of a schedule."""
    calls = {e["ship"]: e["calls"] for e in sched["ships"]}
    routes = [route_from_calls(dec.inst, dec.ix[v], calls.get(s.name, [])) for v, s in enumerate(dec.inst.ships)]
    return dec.decode(routes, threads=threads)


def from_monolith(dec: Decoder, *, time_limit: float, seed: int, threads: int | None) -> Solution | None:
    """First feasible plan from cuOpt on the whole (sparsified) model: the fallback start when neither
    the all-idle plan nor the shuttle plan is feasible. Useful for small instances only."""
    m = build_monolith(dec.inst, dec.nets)
    res = solve_cuopt(m.b, time_limit=time_limit, seed=seed, threads=threads, deterministic=False, callback=False)
    return None if res.x is None else from_schedule(dec, extract_schedule(m, res.x))
