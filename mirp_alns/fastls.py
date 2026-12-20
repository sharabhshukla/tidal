"""Local search with GPU-screened moves, confirmed by the exact LP.

One step:
  1. screen ~10,000 candidates on the GPU (warpsim): every one-ship move of the plan, then pairs of
     the best one-ship moves on different ships;
  2. decode the TOP best-ranked exactly, BATCH at a time (concurrent LPs), each ship change allowed
     in at most MAX_REUSE of them (otherwise the list fills with pairs sharing one failing move);
  3. take the best improving move of the first batch that has one.
Stops at a local optimum (none of the TOP improves) or at the deadline.
"""

from __future__ import annotations

import time

import numpy as np

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.warpsim import Screen

REPLICAS = 10_000  # candidates screened per step
PAIR_TOP = 150  # best one-ship moves combined into pairs
TOP = 24  # moves decoded per step before declaring a local optimum
BATCH = 8  # moves decoded together
MAX_REUSE = 2
REPAIR_DECODE_EVERY = 10  # min_conflicts: steps between exact feasibility checks
VIOLATION_WEIGHT = 1e6  # moves that break more inventory limits than the plan rank last


def local_search(dec: Decoder, scr: Screen, sol: Solution, *, deadline: float, threads: int | None = None,
                 on_best=None, log=print) -> tuple[Solution, int]:
    """Returns the improved plan and the number of steps taken."""
    steps = 0
    tried: set = set()  # ship changes already decoded without improving
    while time.perf_counter() < deadline - 1.0:
        calls = scr.calls(sol)
        moves = [m for m in scr.moves(calls) if m.changes not in tried]
        if not moves:
            break
        (est0,), (viol0,) = scr.evaluate(calls, [])
        score = _score(scr, calls, moves, viol0)
        pairs = [m for m in scr.pairs(moves, score - est0, PAIR_TOP, max(0, REPLICAS - len(moves))) if m.changes not in tried]
        if pairs:
            moves += pairs
            score = np.concatenate([score, _score(scr, calls, pairs, viol0)])

        new = None
        ranked = [(m, r) for m in _diverse(moves, score) if (r := scr.routes_of(sol, m)) is not None]
        for b in range(0, len(ranked), BATCH):
            if time.perf_counter() > deadline - 1.0:
                break
            batch = ranked[b:b + BATCH]
            better = [(s, m) for (m, _), s in zip(batch, dec.decode_many([r for _, r in batch], threads=threads))
                      if s is not None and s.profit > sol.profit + 1e-6]
            if better:
                new, m = max(better, key=lambda c: c[0].profit)
                break
            tried.update(m.changes for m, _ in batch)
        if new is None:
            break
        steps += 1
        log(f"ls step {steps}: {m.kind} ships {list(m.ships)} {sol.profit:.1f} -> {new.profit:.1f} "
            f"({len(moves)} screened)")
        sol = new
        if on_best:
            on_best(sol)
    return sol, steps


def min_conflicts(dec: Decoder, scr: Screen, routes: list, *, deadline: float, threads: int | None = None,
                  log=print) -> Solution | None:
    """Repair an infeasible plan (after Minton et al.'s min-conflicts): always take the one-ship change
    that leaves the least inventory violation in the screen, ties by profit, never returning to a plan
    already visited. The screen is pessimistic, so the exact LP is also asked every few steps."""
    plan = Solution(list(routes), float("-inf"), {})
    calls = scr.calls(plan)
    visited = {_plan_key(calls)}
    step = 0
    while time.perf_counter() < deadline:
        moves = scr.moves(calls)
        if not moves:
            return None
        est, viol = scr.evaluate(calls, moves)
        for i in np.lexsort((-est, np.round(viol, 3))):
            new = list(calls)
            for v, c in moves[i].changes:
                new[v] = list(c)
            if _plan_key(new) not in visited and (r := scr.routes_of(plan, moves[i])) is not None:
                break
        else:
            return None
        calls, plan, step = new, Solution(r, float("-inf"), {}), step + 1
        visited.add(_plan_key(calls))
        if viol[i] < 1e-3 or step % REPAIR_DECODE_EVERY == 0:
            sol = dec.decode(plan.routes, threads=threads)
            log(f"min-conflicts step {step}: violation {viol[i]:.1f} kt, "
                + (f"feasible, profit {sol.profit:.1f}" if sol else "still infeasible"))
            if sol is not None:
                return sol
    return None


def _plan_key(calls) -> tuple:
    return tuple(tuple(c) for c in calls)


def _score(scr: Screen, calls, moves, viol0: float) -> np.ndarray:
    est, viol = scr.evaluate(calls, moves)
    return est - VIOLATION_WEIGHT * np.maximum(0.0, viol - viol0)


def _diverse(moves, score) -> list:
    used: dict = {}
    out = []
    for i in np.argsort(-score):
        m = moves[int(i)]
        if any(used.get(c, 0) >= MAX_REUSE for c in m.changes):
            continue
        for c in m.changes:
            used[c] = used.get(c, 0) + 1
        out.append(m)
        if len(out) == TOP:
            break
    return out
