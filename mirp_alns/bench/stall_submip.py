"""Stop a repair sub-MIP when it stops improving? (exp 013)

    python -m mirp_alns.bench.stall_submip <instance.json> <start_schedule.json> [--jobs 16] [--tau 8] [--chunk 2]

cuOpt 26.10 cannot interrupt a MIP on a condition (no stall parameter; callbacks return void; no
interrupt in the C API). The only way to stop on "no progress" is to solve in chunks: solve for
`chunk` seconds from the current plan; if the sub-MIP objective improved, solve another chunk
warm-started from the new incumbent; stop at the first chunk without improvement, or at `tau`.

For the same neighbourhoods (ALNS destroy operators, fixed seed) this compares:
  single  one solve of tau seconds, as the ALNS does now; also records when each incumbent arrived
  chunked the scheme above
Gain = profit of the exactly decoded plan minus the start plan's.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from mirp_alns.bench.parallel_submip import neighbourhoods
from mirp_alns.decoder import Decoder
from mirp_alns.init import from_schedule
from mirp_alns.instance import load_instance
from mirp_alns.lp import solve_cuopt
from mirp_alns.solve import K_NEIGHBOURS
from mirp_alns.submip import _route_end, build, routes_from_x

IMPROVED = 1e-6  # relative improvement of the sub-MIP objective that counts as progress


def setup(dec, sol, ships, t1, t2):
    free = {}
    for v in ships:
        a = min(t1, _route_end(dec, v, sol.routes[v]))
        free[v] = (a, min(t2, a + (t2 - t1)))
    return build(dec, sol, free)


def gain(dec, sol, xs, x):
    new = dec.decode(routes_from_x(dec, xs, x, sol.routes))
    return None if new is None else new.profit - sol.profit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("schedule")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--chunk", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dec = Decoder(load_instance(args.instance), k_neighbours=K_NEIGHBOURS)
    sol = from_schedule(dec, args.schedule)
    print(f"{dec.inst.name}: start {sol.profit:.1f}; {args.jobs} sub-MIPs; single {args.tau:g}s vs "
          f"chunks of {args.chunk:g}s up to {args.tau:g}s", flush=True)
    tot = dict(st=0.0, sg=0.0, ct=0.0, cg=0.0, si=0, ci=0)
    last_imp = []
    for j, (ships, t1, t2, tag) in enumerate(neighbourhoods(dec, sol, args.jobs, args.seed)):
        b, xs, x0, _, _, _ = setup(dec, sol, ships, t1, t2)
        c = np.asarray(b.obj)
        f0 = float(c @ x0)
        tol = IMPROVED * max(1.0, abs(f0))

        # single solve, as now
        r = solve_cuopt(b, time_limit=args.tau, seed=j, threads=args.threads, deterministic=False, x0=x0,
                        callback=True, extra={"presolve": 0})
        imp = [t for t, f, _ in r.incumbents if f < f0 - tol]
        last_imp.append(imp[-1] if imp else None)
        g1 = gain(dec, sol, xs, r.x) if r.x is not None else None

        # chunked: continue only while the last chunk improved
        t = time.perf_counter()
        x, fx, chunks = x0, f0, 0
        while time.perf_counter() - t < args.tau - 0.05:
            left = args.tau - (time.perf_counter() - t)
            rc = solve_cuopt(b, time_limit=min(args.chunk, left), seed=j + 1000 * chunks, threads=args.threads,
                             deterministic=False, x0=x, callback=False, extra={"presolve": 0})
            chunks += 1
            if rc.x is None:
                break
            f = float(c @ rc.x)
            if f >= fx - tol:
                break
            x, fx = rc.x, f
        ct = time.perf_counter() - t
        g2 = gain(dec, sol, xs, x) if x is not x0 else 0.0

        tot["st"] += r.seconds
        tot["ct"] += ct
        tot["sg"] += max(0.0, g1 or 0.0)
        tot["cg"] += max(0.0, g2 or 0.0)
        tot["si"] += (g1 or 0) > 1e-6
        tot["ci"] += (g2 or 0) > 1e-6
        print(f"  {j:2d} {tag:18s} bin {b.vtype.count('I'):5d}  single {r.seconds:4.1f}s gain {g1 or 0:10.1f} "
              f"(improving incumbents at {', '.join(f'{v:.1f}' for v in imp) or '-'})  |  chunked {chunks} x "
              f"{ct:4.1f}s gain {g2 or 0:10.1f}", flush=True)
    found = [v for v in last_imp if v is not None]
    print(f"TOTAL single: {tot['st']:.0f}s, {tot['si']} improving, gain {tot['sg']:.1f}, {tot['sg'] / tot['st']:.2f}/s"
          f"  |  chunked: {tot['ct']:.0f}s, {tot['ci']} improving, gain {tot['cg']:.1f}, "
          f"{tot['cg'] / tot['ct']:.2f}/s", flush=True)
    if found:
        q = np.quantile(found, [0.5, 0.9])
        print(f"last improving incumbent (single solves that improved, n={len(found)}): median {q[0]:.1f}s, "
              f"90% by {q[1]:.1f}s, max {max(found):.1f}s", flush=True)


if __name__ == "__main__":
    main()
