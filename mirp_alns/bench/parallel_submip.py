"""Do concurrent repair sub-MIPs keep their quality? (exp/mps-parallel)

    python -m mirp_alns.bench.parallel_submip <instance.json> <start_schedule.json> --workers 1 2 4 8 [--tau 8]

The same J neighbourhoods (from the ALNS destroy operators, fixed seed) are solved from the same
start plan by N worker processes at once (job j goes to worker j % N), each warm-started like in
the ALNS. Workers load and build everything first, then wait at a barrier, so only solving is
timed. Reported per N: wall time, summed improvement of the decoded plans over the start, and
improvement per wall second. MPS is on when the CUDA_MPS_PIPE_DIRECTORY daemon is running and the
variable is set for the workers; run once with and once without it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def neighbourhoods(dec, sol, n, seed):
    import numpy as np

    from mirp_alns import alns
    from mirp_alns.operators import destroy as D

    p = alns.Params()
    ctx = D.Ctx(dec)
    rng = np.random.default_rng(seed)
    names = list(p.destroy_ops)
    out = []
    for j in range(n):
        nb = D.OPERATORS[names[j % len(names)]](ctx, sol, rng, p.size)
        out.append((list(nb.ships), nb.t1, nb.t2, nb.tag))
    return out


def worker(args) -> None:
    from mirp_alns.decoder import Decoder
    from mirp_alns.init import from_schedule
    from mirp_alns.instance import load_instance
    from mirp_alns.solve import K_NEIGHBOURS
    from mirp_alns.submip import Neighbourhood, repair

    dec = Decoder(load_instance(args.instance), k_neighbours=K_NEIGHBOURS)
    sol = from_schedule(dec, args.schedule)
    jobs = json.loads(Path(args.jobs).read_text())
    mine = [(j, nb) for j, nb in enumerate(jobs) if j % args.n == args.k]
    Path(args.ready).touch()
    while not Path(args.go).exists():
        time.sleep(0.01)
    res = []
    for j, (ships, t1, t2, tag) in mine:
        t = time.time()
        new, info = repair(dec, sol, Neighbourhood(tuple(ships), t1, t2, tag), seed=j, threads=args.threads,
                           time_limit=args.tau)
        res.append(dict(job=j, tag=tag, status=info["status"], start=t, end=time.time(),
                        gain=(new.profit - sol.profit) if new is not None else None))
    Path(args.out).write_text(json.dumps(res))


def driver(args) -> None:
    from mirp_alns.decoder import Decoder
    from mirp_alns.init import from_schedule
    from mirp_alns.instance import load_instance
    from mirp_alns.solve import K_NEIGHBOURS

    dec = Decoder(load_instance(args.instance), k_neighbours=K_NEIGHBOURS)
    sol = from_schedule(dec, args.schedule)
    tmp = Path(tempfile.mkdtemp(prefix="psub_"))
    jobs = tmp / "jobs.json"
    jobs.write_text(json.dumps(neighbourhoods(dec, sol, args.jobs, args.seed)))
    mps = "on" if os.environ.get("CUDA_MPS_PIPE_DIRECTORY") else "off"
    print(f"start profit {sol.profit:.1f}; {args.jobs} sub-MIPs of {args.tau:g}s; MPS {mps}", flush=True)
    for n in args.workers:
        threads = max(1, args.total_threads // n)
        go = tmp / f"go{n}"
        procs = []
        for k in range(n):
            cmd = [sys.executable, "-m", "mirp_alns.bench.parallel_submip", "_worker", args.instance, args.schedule,
                   "--jobs-file", str(jobs), "--n", str(n), "--k", str(k), "--threads", str(threads),
                   "--tau", str(args.tau), "--ready", str(tmp / f"r{n}_{k}"), "--go", str(go),
                   "--out", str(tmp / f"o{n}_{k}.json")]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(tmp / f"e{n}_{k}.log", "w")))
        while not all((tmp / f"r{n}_{k}").exists() for k in range(n)):
            if any(p.poll() not in (None, 0) for p in procs):
                break
            time.sleep(0.05)
        t0 = time.time()
        go.touch()
        codes = [p.wait() for p in procs]
        wall = time.time() - t0
        rows = []
        for k in range(n):
            f = tmp / f"o{n}_{k}.json"
            rows += json.loads(f.read_text()) if f.exists() else []
        gains = [r["gain"] for r in rows if r["gain"] is not None]
        total = sum(max(0.0, g) for g in gains)
        st = {}
        for r in rows:
            st[r["status"]] = st.get(r["status"], 0) + 1
        per_job = {r["job"]: round(r["gain"] or 0.0, 1) for r in sorted(rows, key=lambda r: r["job"])}
        print(f"N={n:<2d} threads={threads:<2d} wall {wall:6.1f}s  solved {len(rows)}/{args.jobs}  "
              f"improving {sum(1 for g in gains if g > 1e-6):2d}  gain {total:10.1f}  gain/s {total / wall:8.1f}  "
              f"{st}  exit {set(codes)}", flush=True)
        print(f"      per job: {per_job}", flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        ap = argparse.ArgumentParser()
        ap.add_argument("_w")
        ap.add_argument("instance")
        ap.add_argument("schedule")
        ap.add_argument("--jobs-file", dest="jobs")
        for a in ("--n", "--k", "--threads"):
            ap.add_argument(a, type=int)
        ap.add_argument("--tau", type=float)
        for a in ("--ready", "--go", "--out"):
            ap.add_argument(a)
        return worker(ap.parse_args())
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("schedule")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-threads", type=int, default=16)
    driver(ap.parse_args())


if __name__ == "__main__":
    main()
