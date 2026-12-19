"""Baseline: default cuOpt on the compact monolith (same CLI as solve.py).

    python -m mirp_alns.baselines.monolith_cuopt <instance.json> --time-limit T --seed S \
        --threads N --out schedule.json --trace trace.json [--bound-out bound.json]

cuOpt runs with its defaults (opportunistic mode, all heuristics) apart from the
seed, the thread count and the time limit; time spent loading and building the
model is deducted from the limit. cuOpt's dual bound (as a profit upper bound) is
written to solver_info.json next to --out (or to --bound-out) for bounds.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

START = time.perf_counter()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--time-limit", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace")
    ap.add_argument("--bound-out")
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()

    from mirp_alns.instance import load_instance
    from mirp_alns.lp import solve_cuopt
    from mirp_alns.monolith import build_monolith, extract_schedule

    inst = load_instance(args.instance)
    m = build_monolith(inst)
    remaining = args.time_limit - (time.perf_counter() - START) - 3.0
    res = solve_cuopt(m.b, time_limit=max(1.0, remaining), seed=args.seed, threads=args.threads,
                      deterministic=False, log=args.log)
    offset = time.perf_counter() - START - res.seconds  # time before the solve started
    print(f"status={res.status} profit={-res.objective:.2f} bound={-res.bound:.2f} solve_s={res.seconds:.1f}")
    if res.x is not None:
        with open(args.out, "w") as f:
            json.dump(extract_schedule(m, res.x), f)
    if args.trace:
        with open(args.trace, "w") as f:
            json.dump([[offset + t, -obj] for t, obj, _ in res.incumbents], f)
    info = Path(args.bound_out) if args.bound_out else Path(args.out).with_name("solver_info.json")
    with open(info, "w") as f:
        json.dump(dict(status=res.status, profit=-res.objective, bound=-res.bound, seconds=res.seconds), f)


if __name__ == "__main__":
    main()
