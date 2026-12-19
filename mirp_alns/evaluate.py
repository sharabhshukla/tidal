#!/usr/bin/env python3
"""FROZEN evaluation harness.

    python -m mirp_alns.evaluate --set dev --time-limit 300 --seed 0 --reruns 3 --tag exp001

For every instance of the set it runs the solver `--reruns` times with the
same seed (one process at a time, sequentially on the GPU):

    python -m <solver> <instance.json> --time-limit T --seed S --threads N \
        --out <run>/schedule.json --trace <run>/trace.json

then checks each schedule with verify.py (independent of the solver) and
reports per instance: feasible, verified profit, gap to the stored bound
(bounds.json), improvement over the frozen baseline (baselines.json), time to
best, wall time, the spread of profit across reruns and whether all reruns
produced an identical schedule (reported; not required since 2026-12-19, as
cuOpt's deterministic MIP mode drops MIP starts; decided by the user).

trace.json (optional, written by the solver): [[elapsed_seconds, profit], ...]
for every incumbent; "time to best" = first time the trace reaches its maximum.

Scoring: per instance, profit = mean verified profit over its reruns;
fitness = mean of those over the set. If any rerun of any instance is
infeasible / missing / over time, fitness = -inf.
A run is over time when its wall clock exceeds time_limit + GRACE seconds
(process start-up, CUDA init and output writing included); it is killed at
time_limit + KILL seconds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify import verify  # noqa: E402  (verify.py imports nothing from the solver)

GRACE = 30.0
KILL = 120.0


def canonical_hash(sched: dict) -> str:
    def rnd(o):
        if isinstance(o, float):
            return round(o, 6) + 0.0
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in sorted(o.items())}
        if isinstance(o, list):
            return [rnd(v) for v in o]
        return o
    body = {"ships": rnd(sched.get("ships")), "port_rates": rnd(sched.get("port_rates"))}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def run_one(solver: str, inst_path: Path, run_dir: Path, T: float, seed: int, threads: int) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    sched_path, trace_path = run_dir / "schedule.json", run_dir / "trace.json"
    for p in (sched_path, trace_path):
        p.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", solver, str(inst_path), "--time-limit", str(T), "--seed", str(seed),
           "--threads", str(threads), "--out", str(sched_path), "--trace", str(trace_path)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.perf_counter()
    with open(run_dir / "stdout.log", "w") as out, open(run_dir / "stderr.log", "w") as err:
        try:
            proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=T + KILL, cwd=HERE.parent, env=env)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "killed"
    wall = time.perf_counter() - t0
    inst = json.loads(inst_path.read_text())
    rec = dict(wall=wall, exit=code, over_time=wall > T + GRACE)
    if not sched_path.exists():
        return rec | dict(feasible=False, profit=None, errors=["no schedule.json written"], hash=None, ttb=None)
    try:
        sched = json.loads(sched_path.read_text())
        rep = verify(inst, sched)
    except Exception as exc:  # malformed output is infeasible
        return rec | dict(feasible=False, profit=None, errors=[f"verify crashed: {exc!r}"], hash=None, ttb=None)
    ttb = None
    if rep["feasible"] and trace_path.exists():
        try:
            trace = json.loads(trace_path.read_text())
            best = max(p for _, p in trace)  # time the solver first reached its own best incumbent
            ttb = min(t for t, p in trace if p >= best - 1e-6 * max(1.0, abs(best)))
        except Exception:
            ttb = None
    (run_dir / "verify.json").write_text(json.dumps(rep, indent=1))
    return rec | dict(feasible=rep["feasible"], profit=rep["profit"], errors=rep["errors"][:5],
                      hash=canonical_hash(sched), ttb=ttb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", help="dev | heldout | stress | path to a folder of instances")
    ap.add_argument("--time-limit", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reruns", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--solver", default="mirp_alns.solve", help="python module with the solve.py CLI")
    ap.add_argument("--tag", required=True, help="output folder name under mirp_alns/runs/")
    ap.add_argument("--only", nargs="*", help="restrict to instance names containing these strings")
    args = ap.parse_args()

    folder = Path(args.set) if os.sep in args.set else HERE / "data" / args.set
    instances = sorted(folder.glob("*.json"))
    if args.only:
        instances = [p for p in instances if any(s in p.stem for s in args.only)]
    bounds = json.loads((HERE / "bounds.json").read_text()) if (HERE / "bounds.json").exists() else {}
    baselines = json.loads((HERE / "baselines.json").read_text()) if (HERE / "baselines.json").exists() else {}
    out_dir = HERE / "runs" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for inst_path in instances:
        name = inst_path.stem
        runs = [run_one(args.solver, inst_path, out_dir / name / f"run{r}", args.time_limit, args.seed, args.threads)
                for r in range(args.reruns)]
        first = runs[0]
        ok = all(r["feasible"] and not r["over_time"] for r in runs)
        identical = len({r["hash"] for r in runs}) == 1 and first["hash"] is not None
        profits = [r["profit"] for r in runs]
        profit = sum(profits) / len(profits) if ok else None
        spread = (max(profits) - min(profits)) if ok else None
        bound = bounds.get(name, {}).get("bound")
        base = baselines.get(name, {}).get(str(int(args.time_limit)), {}).get("profit")
        gap = (bound - profit) / max(1.0, abs(bound)) if (profit is not None and bound is not None) else None
        impr = (profit - base) / max(1.0, abs(base)) if (profit is not None and base is not None) else None
        rows.append(dict(instance=name, feasible=ok, deterministic=identical, profit=profit, spread=spread,
                         profits=profits, baseline=base, improvement=impr, bound=bound,
                         gap=gap, ttb=first["ttb"], wall=max(r["wall"] for r in runs),
                         over_time=any(r["over_time"] for r in runs), errors=first["errors"]))
        print(f"  {name}: feasible={ok} profit={profit} det={identical} wall={rows[-1]['wall']:.0f}s", flush=True)

    valid = all(r["feasible"] for r in rows) and rows
    fitness = sum(r["profit"] for r in rows) / len(rows) if valid else -math.inf
    impr = [r["improvement"] for r in rows if r["improvement"] is not None]
    summary = dict(tag=args.tag, set=args.set, time_limit=args.time_limit, seed=args.seed, reruns=args.reruns,
                   threads=args.threads, solver=args.solver, fitness=fitness,
                   n_feasible=sum(r["feasible"] for r in rows), n_deterministic=sum(r["deterministic"] for r in rows),
                   n=len(rows), mean_improvement_vs_baseline=sum(impr) / len(impr) if impr else None)
    (out_dir / "report.json").write_text(json.dumps(dict(summary=summary, instances=rows), indent=1))
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k not in ("errors", "profits")] if rows else [])
        w.writeheader()
        for r in rows:
            w.writerow({k: v for k, v in r.items() if k not in ("errors", "profits")})

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    def pct(v, width):
        return f"{'-':>{width}s}" if v is None else f"{100 * v:+{width - 1}.2f}%"

    print(f"\n=== {args.tag}  set={args.set}  T={args.time_limit:g}s  seed={args.seed}  reruns={args.reruns}")
    print(f"{'instance':34s} {'feas':>4s} {'det':>3s} {'mean profit':>11s} {'spread':>8s} {'baseline':>11s} {'vs base':>8s} "
          f"{'bound':>11s} {'gap':>7s} {'ttb s':>6s} {'wall s':>6s}")
    for r in rows:
        print(f"{r['instance']:34s} {'Y' if r['feasible'] else 'N':>4s} {'Y' if r['deterministic'] else 'N':>3s} "
              f"{fmt(r['profit'], '11.1f')} {fmt(r['spread'], '8.1f')} {fmt(r['baseline'], '11.1f')} {pct(r['improvement'], 8)} "
              f"{fmt(r['bound'], '11.1f')} {pct(r['gap'], 7)} {fmt(r['ttb'], '6.0f')} {r['wall']:6.0f}")
        for e in (r["errors"] or [])[:2]:
            print(f"    ! {e}")
    print(f"fitness (mean over instances of mean verified profit over reruns) = {fitness:.2f}   feasible {summary['n_feasible']}/{len(rows)}   "
          f"deterministic {summary['n_deterministic']}/{len(rows)}   mean vs baseline = "
          f"{pct(summary['mean_improvement_vs_baseline'], 8).strip()}")


if __name__ == "__main__":
    main()
