"""MIRP ALNS on cuOpt: one command.

    python -m mirp_alns.solve <instance.json> --time-limit T --seed S [--threads N]
        [--out schedule.json] [--trace trace.json] [--pool route_pool.json] [--init schedule.json]

Pipeline:
  1. start: full-horizon producer->consumer shuttles with quantities from the exact LP (or the
     routes of --init, e.g. yesterday's plan); an infeasible shuttle plan is repaired by min-conflicts
     on the GPU screen, with cuOpt on the whole model as the last resort;
  2. local search (fastls.py): ~10,000 route moves screened on the GPU per step, the best decoded
     exactly; runs on every new current plan;
  3. ALNS: destroy operators pick ships and a time window, a time-restricted cuOpt sub-MIP
     re-plans them warm-started from the current plan (gets the search out of local optima);
  4. the best plan is re-solved by the exact full-plan LP before it is written.
Stops at the time limit minus a margin for writing output. The trace ([seconds, profit] per new
best) is rewritten after every improvement so callers can follow progress.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

START = time.perf_counter()

# ---- parameters ---------------------------------------------------------------
SAFETY_MARGIN = 8.0  # seconds kept free before the time limit for writing output
K_NEIGHBOURS = 8  # sailing restricted to the 8 nearest ports + 2 nearest producers
MONOLITH_START_SHARE = 0.2  # fallback start: share of the time limit for cuOpt on the whole model ...
MONOLITH_START_MAX = 60.0  # ... capped at this many seconds
POLISH_RESERVE = 2.5  # x the mean full-plan LP time, kept free to polish the best plan at the end
# --------------------------------------------------------------------------------


def _write(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)  # atomic: readers never see a half-written file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--time-limit", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="schedule.json")
    ap.add_argument("--trace")
    ap.add_argument("--pool")
    ap.add_argument("--init", help="schedule whose routes are the starting plan")
    args = ap.parse_args()

    from mirp_alns import alns, shuttle
    from mirp_alns.decoder import Decoder
    from mirp_alns.instance import load_instance
    from mirp_alns.lp import solve_cuopt
    from mirp_alns.monolith import build_monolith, extract_schedule
    from mirp_alns.network import IDLE_ROUTE, calls_of

    def log(msg):
        print(f"[{time.perf_counter() - START:7.1f}s] {msg}", flush=True)

    inst = load_instance(args.instance)
    dec = Decoder(inst, k_neighbours=K_NEIGHBOURS)
    deadline = START + args.time_limit - SAFETY_MARGIN
    trace, pool = [], {}

    def record(sol):
        for v, r in enumerate(sol.routes):
            if len(r) > 1:
                calls = tuple(calls_of(inst, dec.nets[v], r))
                pool.setdefault((v, calls), sol.profit)

    def on_best(sol):
        trace.append([time.perf_counter() - START, sol.profit])
        record(sol)
        if args.trace:
            _write(Path(args.trace), trace)

    sol = dec.from_schedule(json.loads(Path(args.init).read_text())) if args.init else None
    if args.init and sol is None:
        log("--init routes are not in the ship networks or are infeasible: shuttle start instead")
    if sol is None:
        idle = dec.decode([IDLE_ROUTE] * len(inst.ships), threads=args.threads)
        if idle is None:
            log("the all-idle plan is infeasible (e.g. mandatory production must be lifted): shuttles only")
        budget = min(MONOLITH_START_MAX, MONOLITH_START_SHARE * args.time_limit)  # per fallback
        sol = shuttle.build(dec, idle, threads=args.threads, repair_deadline=time.perf_counter() + budget, log=log)
        if sol is None:
            log(f"no feasible shuttle plan: cuOpt on the whole model for {budget:.0f}s to find a start")
            m = build_monolith(inst, dec.nets)
            res = solve_cuopt(m.b, time_limit=budget, seed=args.seed, threads=args.threads)
            sol = None if res.x is None else dec.from_schedule(extract_schedule(m, res.x))
        if sol is None:
            log("no feasible starting plan found")
            sys.exit(2)
    on_best(sol)
    log(f"initial profit {sol.profit:.2f}")

    stitched = not dec.exact_is_cheap()  # repairs skip the full-plan LP; polish the best plan once at the end
    reserve = POLISH_RESERVE * dec.seconds / max(1, dec.calls) if stitched else 0.0
    best, st = alns.run(dec, sol, seed=args.seed, threads=args.threads, deadline=deadline - reserve,
                        on_best=on_best, on_accept=record, log=log)
    if stitched:
        polished = dec.decode(best.routes, threads=args.threads)
        if polished is not None and polished.profit > best.profit + 1e-6:
            log(f"final full-plan LP: {best.profit:.2f} -> {polished.profit:.2f}")
            best = polished
            on_best(best)
    log(f"done: profit {best.profit:.2f} iterations {st.iterations} improvements {st.improvements} "
        f"deadline_hit {st.deadline_hit} local search steps {st.ls_steps} "
        f"decoder calls {dec.calls} ({dec.seconds:.1f}s) gains {st.op_gains}")

    _write(Path(args.out), best.schedule)
    pool_path = Path(args.pool) if args.pool else Path(args.out).with_name("route_pool.json")
    _write(pool_path, [
        dict(ship=inst.ships[v].name, profit_of_solution=pf,
             calls=[dict(port=inst.ports[p].name, arrival=a, departure=d) for p, a, d in calls])
        for (v, calls), pf in sorted(pool.items(), key=lambda kv: (kv[0][0], -kv[1]))
    ])


if __name__ == "__main__":
    main()
