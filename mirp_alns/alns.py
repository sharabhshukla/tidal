"""ALNS loop: local search, destroy + repair, adaptive operator weights, acceptance, restarts.

Every random choice uses one numpy Generator seeded from --seed. cuOpt
sub-MIPs are opportunistic (not reproducible, see submip.py), and the loop
stops at the wall-clock deadline or after MAX_ITERATIONS.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.fastls import local_search
from mirp_alns.operators.destroy import OPERATORS, Ctx
from mirp_alns.submip import repair
from mirp_alns.warpsim import Screen

SIZE = 6000.0  # target free route binaries per neighbourhood
SIZE_MAX = 30000.0
SIZE_GROWTH = 1.25  # after STALL iterations without improvement
STALL = 8
RESTART_AFTER = 25  # go back to the best solution after this many non-improving iterations
SUBMIP_TIME = 8.0  # seconds per sub-MIP
MAX_ITERATIONS = 10_000
REACTION = 0.3  # operator weights: weight of the last SEGMENT iterations' mean score
SEGMENT = 10
SCORE_BEST, SCORE_BETTER, SCORE_ACCEPTED, SCORE_REJECTED = 10.0, 5.0, 2.0, 0.5
TEMP0 = 0.002  # SA start temperature as a fraction of |profit|


@dataclass
class Stats:
    iterations: int = 0
    improvements: int = 0
    deadline_hit: bool = False
    op_gains: dict = field(default_factory=dict)
    ls_steps: int = 0


def run(dec: Decoder, sol0: Solution, *, seed: int, threads: int | None, deadline: float, on_best, on_accept,
        log) -> tuple[Solution, Stats]:
    rng = np.random.default_rng(seed)
    ctx = Ctx(dec)
    scr = Screen(dec)
    ops = list(OPERATORS)
    weights = np.ones(len(ops))
    seg_score, seg_count = np.zeros(len(ops)), np.zeros(len(ops))
    cur = best = sol0
    ls_done = None  # the plan the local search last finished on
    st = Stats()
    size, since_best, since_improve = SIZE, 0, 0
    t_start = time.perf_counter()

    def report(sol):  # live progress from inside the local search
        if sol.profit > best.profit + 1e-6:
            on_best(sol)

    while st.iterations < MAX_ITERATIONS:
        if ls_done is not cur:  # local search on every new current plan
            new, steps = local_search(dec, scr, cur, deadline=deadline, threads=threads, on_best=report, log=log)
            st.ls_steps += steps
            if new.profit > cur.profit + 1e-6:
                st.op_gains["local_search"] = st.op_gains.get("local_search", 0.0) + new.profit - cur.profit
                cur = new
                if cur.profit > best.profit + 1e-6:
                    best, since_best = cur, 0
                    st.improvements += 1
            ls_done = cur
        left = deadline - time.perf_counter()
        if left < 1.0:
            st.deadline_hit = True
            break
        i = int(rng.choice(len(ops), p=weights / weights.sum()))
        name = ops[i]
        nb = OPERATORS[name](ctx, cur, rng, size)
        new, info = repair(dec, cur, nb, seed=seed * 100003 + st.iterations, threads=threads,
                           time_limit=min(SUBMIP_TIME, left))
        st.iterations += 1
        score = SCORE_REJECTED
        since_improve += 1
        if new is not None:
            gain = new.profit - cur.profit
            progress = (time.perf_counter() - t_start) / max(1e-9, deadline - t_start)
            temp = TEMP0 * max(1.0, abs(best.profit)) * max(0.0, 1.0 - progress)
            accept = gain > 1e-6 or (temp > 0 and gain > -1e9 and rng.random() < math.exp(gain / temp))
            if new.profit > best.profit + 1e-6:
                best, score = new, SCORE_BEST
                st.improvements += 1
                since_best = 0
                on_best(best)
            elif gain > 1e-6:
                score = SCORE_BETTER
            elif accept:
                score = SCORE_ACCEPTED
            if gain > 1e-6:
                st.op_gains[name] = st.op_gains.get(name, 0.0) + gain
                since_improve = 0
            if accept:
                cur = new
                on_accept(new)
        since_best += 1
        seg_score[i] += score
        seg_count[i] += 1
        if st.iterations % SEGMENT == 0:
            used = seg_count > 0
            weights[used] = (1 - REACTION) * weights[used] + REACTION * seg_score[used] / seg_count[used]
            weights = np.maximum(weights, 0.05)
            seg_score[:], seg_count[:] = 0, 0
        if since_improve >= STALL:
            size = min(size * SIZE_GROWTH, SIZE_MAX)
            since_improve = 0
        if since_best >= RESTART_AFTER:
            cur, since_best, size = best, 0, SIZE
        log(f"it {st.iterations:4d} {name:17s} ships={len(nb.ships)} win={nb.t1}-{nb.t2} bin={info['n_bin']} "
            f"{info['status']} {info['seconds']:.1f}s cur={cur.profit:.1f} best={best.profit:.1f}")
    return best, st
