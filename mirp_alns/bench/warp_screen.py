"""Does the Warp screen rank route moves like the exact LP? (exp 014)

    python -m mirp_alns.bench.warp_screen <instance.json> <schedule.json> [--sample 200] [--top 10]

1. Speed: simulate all moves of the plan (and 1k / 10k replicas) on the GPU, and on the CPU with the
   same Warp kernel.
2. Ranking: decode a random sample of moves exactly (LP) and compare estimated with exact profit
   change: Spearman rank correlation, and how many of the screen's top moves improve exactly.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from mirp_alns.decoder import Decoder
from mirp_alns.init import from_routes_of
from mirp_alns.instance import load_instance
from mirp_alns.solve import K_NEIGHBOURS
from mirp_alns.warpsim import Screen


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("schedule")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    dec = Decoder(load_instance(args.instance), k_neighbours=K_NEIGHBOURS)
    sol = from_routes_of(dec, json.load(open(args.schedule)))
    scr = Screen(dec, K_NEIGHBOURS)
    base = scr.calls(sol)
    t = time.perf_counter()
    moves = scr.moves(base, rng)
    tg = time.perf_counter() - t
    est0, viol0 = scr.evaluate(base, [])
    print(f"{dec.inst.name}: plan {sol.profit:.1f} (LP); screen of the plan {est0[0]:.1f}, violation "
          f"{viol0[0]:.2f} kt; {len(moves)} moves generated in {tg:.2f}s", flush=True)

    # speed
    for dev in ("cuda:0", "cpu"):
        s = scr if dev == "cuda:0" else Screen(dec, K_NEIGHBOURS, device="cpu")
        for n in (len(moves), 1000, 10000):
            if dev == "cpu" and n > 1000:
                continue
            batch = [moves[i % len(moves)] for i in range(n)]
            s.evaluate(base, batch[:8])  # compile / warm up
            t = time.perf_counter()
            s.evaluate(base, batch)
            print(f"  {dev:7s} {n:6d} candidates: {time.perf_counter() - t:7.3f}s", flush=True)

    # ranking against the exact LP
    est, viol = scr.evaluate(base, moves)
    idx = rng.choice(len(moves), min(args.sample, len(moves)), replace=False)
    top = np.argsort(-(est - 1e6 * np.maximum(0, viol - viol0[0])))[:args.top]
    idx = np.unique(np.concatenate([idx, top]))
    exact = {}
    t = time.perf_counter()
    for i in idx:
        r = scr.routes_of(sol, moves[i])
        new = dec.decode(r) if r is not None else None
        exact[int(i)] = None if new is None else new.profit - sol.profit
    lp_s = time.perf_counter() - t
    ok = [i for i in idx if exact[int(i)] is not None]
    d_est = np.array([est[i] - est0[0] for i in ok])
    d_lp = np.array([exact[int(i)] for i in ok])
    print(f"  LP decoded {len(idx)} moves in {lp_s:.1f}s ({lp_s / len(idx):.2f}s each); feasible {len(ok)}", flush=True)
    print(f"  Spearman(screen change, LP change) = {spearman(d_est, d_lp):.3f}; "
          f"LP-improving moves: {int((d_lp > 1e-6).sum())} of {len(ok)}", flush=True)
    good = [exact[int(i)] for i in top]
    print(f"  screen's top {args.top}: LP change "
          f"{', '.join('infeasible' if g is None else f'{g:+.0f}' for g in good)}", flush=True)
    kinds = {}
    for i in ok:
        k = moves[i].kind
        kinds.setdefault(k, []).append(exact[int(i)])
    print("  LP change by move kind: " + "; ".join(
        f"{k} n={len(v)} improving {sum(1 for g in v if g > 1e-6)} best {max(v):+.0f}" for k, v in kinds.items()),
        flush=True)


if __name__ == "__main__":
    main()
