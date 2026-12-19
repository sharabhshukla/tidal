"""Many decoder LPs at once: sequential vs threads vs cuOpt BatchSolve (exp 014).

    python -m mirp_alns.bench.batch_lp <instance.json> <schedule.json> [--n 20]
"""
import argparse
import json
import time
import warnings

import numpy as np

from mirp_alns.decoder import LP_EXTRA, LP_METHOD, Decoder
from mirp_alns.init import from_routes_of
from mirp_alns.instance import load_instance
from mirp_alns.lp import _data_model, _result, _settings, solve_cuopt, solve_lps
from mirp_alns.solve import K_NEIGHBOURS
from mirp_alns.warpsim import Screen

ap = argparse.ArgumentParser()
ap.add_argument("instance")
ap.add_argument("schedule")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()
dec = Decoder(load_instance(a.instance), k_neighbours=K_NEIGHBOURS)
sol = from_routes_of(dec, json.load(open(a.schedule)))
scr = Screen(dec, K_NEIGHBOURS)
calls = scr.calls(sol)
moves = scr.moves(calls, np.random.default_rng(0))
est, viol = scr.evaluate(calls, moves)
models = []
for i in np.argsort(-(est - 1e6 * np.maximum(0, viol))):
    r = scr.routes_of(sol, moves[int(i)])
    if r is not None:
        models.append(dec.model(r))
    if len(models) == a.n:
        break
bs = [m.b for m in models]
solve_cuopt(bs[0], time_limit=60, method=LP_METHOD, extra=LP_EXTRA)  # warm-up

t = time.perf_counter()
ref = [solve_cuopt(b, time_limit=60, method=LP_METHOD, extra=LP_EXTRA) for b in bs]
seq = time.perf_counter() - t
print(f"{dec.inst.name}: {len(bs)} LPs of ~{bs[0].n_vars} vars", flush=True)
print(f"  sequential          {seq:6.2f}s  ({seq / len(bs):.3f}s per LP)", flush=True)


def check(res):
    return sum(1 for x, y in zip(ref, res) if abs(x.objective - y.objective) <= 1e-6 * max(1.0, abs(x.objective)) and y.x is not None)


for w in (4, 8, len(bs)):
    t = time.perf_counter()
    res = solve_lps(bs, time_limit=60, method=LP_METHOD, extra=LP_EXTRA, workers=w)
    dt = time.perf_counter() - t
    print(f"  threads x{w:<3d}        {dt:6.2f}s  ({dt / len(bs):.3f}s per LP, {seq / dt:.1f}x)  same objective {check(res)}/{len(bs)}",
          flush=True)

from cuopt.linear_programming import solver  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dms = [_data_model(b, None, None) for b in bs]
    t = time.perf_counter()
    sols, _ = solver.BatchSolve(dms, _settings(False, time_limit=60, method=LP_METHOD, extra=LP_EXTRA))
    dt = time.perf_counter() - t
res = [_result(b, s, 0.0, False, False, []) for b, s in zip(bs, sols)]
print(f"  BatchSolve          {dt:6.2f}s  ({dt / len(bs):.3f}s per LP, {seq / dt:.1f}x)  same objective {check(res)}/{len(bs)}",
      flush=True)

from mirp_alns.lp import solve_lp_blocks  # noqa: E402

for name, ex in (("blocks PDLP+crossover", LP_EXTRA), ("blocks PDLP", {})):
    t = time.perf_counter()
    res = solve_lp_blocks(bs, time_limit=60, method=LP_METHOD, extra=ex)
    dt = time.perf_counter() - t
    worst = max((abs(x.objective - y.objective) / max(1.0, abs(x.objective)) for x, y in zip(ref, res) if y.x is not None), default=float("nan"))
    print(f"  {name:22s}{dt:6.2f}s  ({dt / len(bs):.3f}s per LP, {seq / dt:.1f}x)  same objective {check(res)}/{len(bs)}  "
          f"status {res[0].status}  worst rel. diff {worst:.1e}", flush=True)
