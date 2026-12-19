"""MIRP ALNS on cuOpt: one command.

    python -m mirp_alns.solve <instance.json> --time-limit T --seed S [--threads N]
        [--out schedule.json] [--trace trace.json] [--pool route_pool.json] [--init schedule.json]

Pipeline:
  1. start: full-horizon producer->consumer shuttles with quantities from the exact LP
     (or the routes of --init, e.g. yesterday's plan);
  2. ALNS: destroy operators pick ships and a time window, a time-restricted cuOpt sub-MIP
     re-plans them warm-started from the current plan;
  3. the best plan is re-solved by the exact full-plan LP before it is written.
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


def _portfolio(args) -> None:
    """N complete solves side by side (separate processes, so cuOpt runs them concurrently on the GPU),
    then the best verified-format plan is written as this run's output. 2 at a time was the measured
    sweet spot on a 16-thread laptop: more starves each cuOpt solve of CPU (exp 011)."""
    import subprocess

    out = Path(args.out)
    runs = []
    for i in range(args.parallel):
        d = out.with_name(f"{out.stem}.p{i}")
        d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "mirp_alns.solve", args.instance, "--time-limit", str(args.time_limit),
               "--seed", str(args.seed + i), "--threads", str(max(1, args.threads // args.parallel)),
               "--out", str(d / "schedule.json"), "--trace", str(d / "trace.json"), "--pool", str(d / "pool.json")]
        if args.init:
            cmd += ["--init", args.init]
        if args.quiet:
            cmd += ["--quiet"]
        runs.append((d, subprocess.Popen(cmd, stdout=open(d / "log.txt", "w"), stderr=subprocess.STDOUT)))
    best, trace = None, []
    for d, proc in runs:
        proc.wait()
        try:
            tr = json.loads((d / "trace.json").read_text())
            sched = json.loads((d / "schedule.json").read_text())
        except (OSError, ValueError):
            continue
        trace += tr
        if tr and (best is None or tr[-1][1] > best[0]):
            best = (tr[-1][1], sched, d)
    if best is None:
        print("no parallel search produced a plan", flush=True)
        sys.exit(2)
    _write(out, best[1])
    trace.sort()
    merged, top = [], float("-inf")
    for t, p in trace:  # the portfolio's best-so-far over time
        if p > top:
            merged.append([t, p])
            top = p
    if args.trace:
        _write(Path(args.trace), merged)
    pool_path = Path(args.pool) if args.pool else out.with_name("route_pool.json")
    _write(pool_path, json.loads((best[2] / "pool.json").read_text()))
    print(f"portfolio of {args.parallel}: best {best[0]:.2f} from {best[2].name}", flush=True)
    sys.exit(0)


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
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--parallel", type=int, default=1,
                    help="run N independent searches (seeds S..S+N-1, threads split) at once and keep the best")
    args = ap.parse_args()
    if args.parallel > 1:
        return _portfolio(args)

    from mirp_alns import alns, shuttle
    from mirp_alns.decoder import Decoder
    from mirp_alns.init import from_monolith, from_schedule
    from mirp_alns.instance import load_instance
    from mirp_alns.routes import IDLE_ROUTE, calls_of
    from mirp_alns.submip import EXACT_DECODE_BELOW

    def log(msg):
        if not args.quiet:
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

    sol = from_schedule(dec, args.init) if args.init else None
    if sol is None:
        idle = dec.decode([IDLE_ROUTE.copy() for _ in inst.ships], threads=args.threads)
        if idle is None:
            log("the all-idle plan is infeasible (e.g. mandatory production must be lifted): shuttles only")
        sol = shuttle.build(dec, idle, k_neighbours=K_NEIGHBOURS, threads=args.threads, log=log)
        if sol is None:
            budget = min(MONOLITH_START_MAX, MONOLITH_START_SHARE * args.time_limit)
            log(f"shuttle plan infeasible too: cuOpt on the whole model for {budget:.0f}s to find a start")
            sol = from_monolith(dec, time_limit=budget, seed=args.seed, threads=args.threads)
        if sol is None:
            log("no feasible starting plan found")
            sys.exit(2)
    on_best(sol)
    log(f"initial profit {sol.profit:.2f}")

    avg = dec.seconds / max(1, dec.calls)
    stitched = avg >= EXACT_DECODE_BELOW  # repairs skip the full-plan LP; polish the best plan once at the end
    reserve = POLISH_RESERVE * avg if stitched else 0.0
    best, st = alns.run(dec, sol, alns.Params(), seed=args.seed, threads=args.threads, deadline=deadline - reserve,
                        on_best=on_best, on_accept=record, log=log)
    if stitched:
        polished = dec.decode(best.routes, threads=args.threads)
        if polished is not None and polished.profit > best.profit + 1e-6:
            log(f"final full-plan LP: {best.profit:.2f} -> {polished.profit:.2f}")
            best = polished
            on_best(best)
    log(f"done: profit {best.profit:.2f} iterations {st.iterations} improvements {st.improvements} "
        f"deadline_hit {st.deadline_hit} ls steps {st.ls_steps} ({st.ls_seconds:.1f}s) decoder calls {dec.calls} ({dec.seconds:.1f}s) stacked LPs {dec.block_calls} ({dec.block_seconds:.1f}s) gains {st.op_gains}")

    _write(Path(args.out), best.schedule)
    if args.trace:
        _write(Path(args.trace), trace)
    pool_path = Path(args.pool) if args.pool else Path(args.out).with_name("route_pool.json")
    _write(pool_path, [
        dict(ship=inst.ships[v].name, profit_of_solution=pf,
             calls=[dict(port=inst.ports[p].name, arrival=a, departure=d) for p, a, d in calls])
        for (v, calls), pf in sorted(pool.items(), key=lambda kv: (kv[0][0], -kv[1]))
    ])
    sys.exit(0)


if __name__ == "__main__":
    main()
