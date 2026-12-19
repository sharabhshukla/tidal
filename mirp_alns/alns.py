"""ALNS loop: operator registry, adaptive weights, acceptance, restarts.

Every random choice uses one numpy Generator seeded from --seed. cuOpt
sub-MIPs are opportunistic (not reproducible, see submip.py), and the loop
stops at the wall-clock deadline or after `max_iterations`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.operators import destroy as D
from mirp_alns.operators import repair as R


@dataclass
class Params:
    destroy_ops: tuple[str, ...] = ("random_ships", "time_window", "related_ships",
                                    "critical_port", "product_shortfall")
    repair_ops: tuple[str, ...] = ("submip",)
    size: float = 6000.0  # target free route binaries per neighbourhood
    size_max: float = 30000.0
    size_growth: float = 1.25  # after `stall` iterations without improvement
    stall: int = 8
    restart_after: int = 25  # go back to the best solution after this many non-improving iterations
    submip_time: float = 8.0  # seconds per sub-MIP
    max_iterations: int = 10_000
    reaction: float = 0.3
    segment: int = 10
    scores: tuple[float, float, float, float] = (10.0, 5.0, 2.0, 0.5)  # best, better, accepted, rejected
    temp0: float = 0.002  # SA start temperature as a fraction of |profit|
    local_search: bool = True  # GPU-screened one-ship moves (fastls.py) on every new current plan


@dataclass
class Stats:
    iterations: int = 0
    improvements: int = 0
    deadline_hit: bool = False
    op_calls: dict = field(default_factory=dict)
    op_gains: dict = field(default_factory=dict)
    ls_steps: int = 0
    ls_seconds: float = 0.0


def run(dec: Decoder, sol0: Solution, p: Params, *, seed: int, threads: int | None, deadline: float, on_best=None, on_accept=None, log=print) -> tuple[Solution, Stats]:
    rng = np.random.default_rng(seed)
    ctx = D.Ctx(dec)
    ops = [(d, r) for d in p.destroy_ops for r in p.repair_ops]
    weights = np.ones(len(ops))
    seg_score, seg_count = np.zeros(len(ops)), np.zeros(len(ops))
    cur = best = sol0
    st = Stats()
    size, since_best, since_improve = p.size, 0, 0
    t_start = time.perf_counter()
    scr, ls_done = None, None
    if p.local_search:
        from mirp_alns.fastls import local_search
        from mirp_alns.solve import K_NEIGHBOURS
        from mirp_alns.warpsim import Screen
        scr = Screen(dec, K_NEIGHBOURS)
    while st.iterations < p.max_iterations:
        if scr is not None and ls_done is not cur:
            new, ls = local_search(dec, scr, cur, deadline=deadline, threads=threads, rng=rng, log=log,
                                   on_best=(lambda s: on_best(s) if on_best and s.profit > best.profit + 1e-6 else None))
            st.ls_steps += ls["steps"]
            st.ls_seconds += ls["screen_s"] + ls["lp_s"]
            if new.profit > cur.profit + 1e-6:
                st.op_gains["local_search"] = st.op_gains.get("local_search", 0.0) + new.profit - cur.profit
                cur = new
                if cur.profit > best.profit + 1e-6:
                    best = cur
                    st.improvements += 1
                    since_best = 0
                    if on_best:
                        on_best(best)
            ls_done = cur
        left = deadline - time.perf_counter()
        if left < 1.0:
            st.deadline_hit = True
            break
        i = int(rng.choice(len(ops), p=weights / weights.sum()))
        dname, rname = ops[i]
        nb = D.OPERATORS[dname](ctx, cur, rng, size)
        new, info = R.OPERATORS[rname](dec, cur, nb, seed=seed * 100003 + st.iterations, threads=threads,
                                       time_limit=min(p.submip_time, left))
        st.iterations += 1
        st.op_calls[dname] = st.op_calls.get(dname, 0) + 1
        score = p.scores[3]
        if new is not None:
            gain = new.profit - cur.profit
            progress = (time.perf_counter() - t_start) / max(1e-9, deadline - t_start)
            temp = p.temp0 * max(1.0, abs(best.profit)) * max(0.0, 1.0 - progress)
            accept = gain > 1e-6 or (temp > 0 and gain > -1e9 and rng.random() < math.exp(gain / temp))
            if new.profit > best.profit + 1e-6:
                best, score = new, p.scores[0]
                st.improvements += 1
                since_best = 0
                if on_best:
                    on_best(best)
            elif gain > 1e-6:
                score = p.scores[1]
            elif accept:
                score = p.scores[2]
            if gain > 1e-6:
                st.op_gains[dname] = st.op_gains.get(dname, 0.0) + gain
                since_improve = 0
            else:
                since_improve += 1
            if accept:
                cur = new
                if on_accept:
                    on_accept(new)
        else:
            since_improve += 1
        since_best += 1
        seg_score[i] += score
        seg_count[i] += 1
        if st.iterations % p.segment == 0:
            used = seg_count > 0
            weights[used] = (1 - p.reaction) * weights[used] + p.reaction * seg_score[used] / seg_count[used]
            weights = np.maximum(weights, 0.05)
            seg_score[:], seg_count[:] = 0, 0
        if since_improve >= p.stall:
            size = min(size * p.size_growth, p.size_max)
            since_improve = 0
        if since_best >= p.restart_after:
            cur, since_best, size = best, 0, p.size
        log(f"it {st.iterations:4d} {dname:17s} ships={len(nb.ships)} win={nb.t1}-{nb.t2} bin={info.get('n_bin')} "
            f"{info.get('status')} {info.get('seconds', 0):.1f}s cur={cur.profit:.1f} best={best.profit:.1f}")
    return best, st
