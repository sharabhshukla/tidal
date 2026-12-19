"""Which cuOpt LP method should the decoder (full-plan quantity LP) use?

    python -m mirp_alns.bench.decoder_lp <instance.json> <schedule.json> [<instance> <schedule> ...]

For the routes of each schedule, the decoder LP is solved with dual simplex (CPU, current default),
barrier (GPU), PDLP (GPU) with default and tight tolerances, and the GPU methods with crossover.
Each result is turned into a schedule and checked by the verifier (verify_sea: sea-route distances
when the instance has them, else exactly verify.py). Reported: solve seconds, status, verified, profit
difference against dual simplex.
"""

from __future__ import annotations

import json
import sys
import time

from mirp_alns.decoder import QTY_EPS, Decoder, clean_schedule, schedule_profit
from mirp_alns.init import from_routes_of
from mirp_alns.instance import load_instance
from mirp_alns.lp import solve_cuopt
from mirp_alns.monolith import extract_schedule
from mirp_alns.solve import K_NEIGHBOURS
from mirp_alns.verify_sea import verify

TIGHT = {"absolute_primal_tolerance": 1e-8, "relative_primal_tolerance": 1e-8,
         "absolute_dual_tolerance": 1e-8, "relative_dual_tolerance": 1e-8,
         "absolute_gap_tolerance": 1e-8, "relative_gap_tolerance": 1e-8}
METHODS = [
    ("dual simplex (CPU)", dict(method=2)),
    ("barrier", dict(method=3)),
    ("barrier+crossover", dict(method=3, extra={"crossover": True})),
    ("PDLP", dict(method=1)),
    ("PDLP tight", dict(method=1, extra=TIGHT)),
    ("PDLP+crossover", dict(method=1, extra={"crossover": True})),
]


def bench(inst_path: str, sched_path: str) -> None:
    raw = json.load(open(inst_path))
    inst = load_instance(inst_path)
    dec = Decoder(inst, k_neighbours=K_NEIGHBOURS)
    sol = from_routes_of(dec, json.load(open(sched_path)))
    t = time.perf_counter()
    m = dec.model(sol.routes)
    print(f"\n{inst.name}: LP {m.b.n_vars} vars, {len(m.b.rlo)} rows (build {time.perf_counter() - t:.2f}s)", flush=True)
    ref = None
    for name, kw in METHODS:
        best_t, res = None, None
        for _ in range(2):  # 2nd solve: CUDA/library warm-up excluded
            r = solve_cuopt(m.b, time_limit=300, threads=8, **kw)
            best_t = r.seconds if best_t is None else min(best_t, r.seconds)
            res = r
        if res.x is None:
            print(f"  {name:20s} {res.status:14s} {best_t:7.2f}s  no solution", flush=True)
            continue
        sched = clean_schedule(extract_schedule(m, res.x, tol=QTY_EPS))
        rep = verify(raw, sched)
        profit = schedule_profit(inst, sched)
        ref = profit if ref is None else ref
        err = "" if rep["feasible"] else f"  e.g. {rep['errors'][0][:90]}"
        print(f"  {name:20s} {res.status:14s} {best_t:7.2f}s  verified {str(rep['feasible']):5s} "
              f"profit {profit:14.1f} ({profit - ref:+10.1f} vs dual simplex){err}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    for i in range(0, len(args), 2):
        bench(args[i], args[i + 1])
