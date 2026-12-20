"""Screened local search: GPU-screened one-ship route moves, confirmed by the exact LP (exp 014).

Each step simulates every one-ship move of the plan on the GPU (warpsim.Screen, ~0.05 s for ~1,000
moves), then solves the LPs of the `top` best-ranked moves as one block-diagonal PDLP (no crossover; ~1e-5
relative) and confirms the best of them with the exact LP (PDLP + crossover), accepting the first
that really improves. If the stacked LP fails (an infeasible plan among them), the moves are decoded
exactly instead, 8 at a time (concurrent LPs), taking the best improving move of a batch. It stops at a local optimum (none of the top `top` moves improves) or at the
deadline. Moves whose screened violation exceeds the plan's own are ranked last.
"""

from __future__ import annotations

import time

import numpy as np

from mirp_alns.decoder import Decoder, Solution
from mirp_alns.warpmoves import extra_moves
from mirp_alns.warpsim import Screen

TOP = 24  # moves decoded per step before declaring a local optimum
BATCH = 8  # decoded together (concurrent LPs); the best improving one is taken
REPLICAS = 10_000  # candidates screened per step: all one-ship moves, then two-ship pairs
PAIR_TOP = 150  # one-ship moves combined into pairs
MAX_REUSE = 2  # times one ship change may appear among the moves decoded in a step
EXTRA = False  # warpmoves operators (relocate, exchange, two_opt, reshuttle): -0.3% on mirp-cuda over 3 seeds (exp 015)
CONFIRM = 4  # exact decodes per step, best estimate first
BLOCKS = False  # rank the top moves with one block-diagonal PDLP (no crossover), confirm exactly


def _diverse(moves, score, top: int) -> list:
    """The `top` best-scored moves, each ship change appearing in at most MAX_REUSE of them (else the
    list fills with pairs that all share one failing move)."""
    used: dict = {}
    out = []
    for i in np.argsort(-score):
        m = moves[int(i)]
        if any(used.get(c, 0) >= MAX_REUSE for c in m.changes):
            continue
        for c in m.changes:
            used[c] = used.get(c, 0) + 1
        out.append(m)
        if len(out) == top:
            break
    return out


def _accept(st, sol, new, m, n_moves, log, on_best) -> bool:
    log(f"ls step {st['steps'] + 1}: {m.kind} ships {list(m.ships)} {sol.profit:.1f} -> {new.profit:.1f} "
        f"({n_moves} moves screened)")
    st["steps"] += 1
    if on_best:
        on_best(new)
    return True
VIOLATION_WEIGHT = 1e6


def local_search(dec: Decoder, scr: Screen, sol: Solution, *, deadline: float, threads: int | None = None,
                 top: int = TOP, rng: np.random.Generator | None = None, on_best=None, log=print) -> tuple[Solution, dict]:
    rng = rng or np.random.default_rng(0)
    st = dict(steps=0, decoded=0, screened=0, screen_s=0.0, lp_s=0.0, block_solves=0, block_fallbacks=0)
    tried: set = set()  # Move.changes decoded from earlier plans that did not improve
    while time.perf_counter() < deadline - 1.0:
        t = time.perf_counter()
        calls = scr.calls(sol)
        moves = scr.moves(calls, rng)
        if EXTRA:
            moves = list(dict.fromkeys(moves + extra_moves(scr, calls, rng)))
        moves = [m for m in moves if m.changes not in tried]
        if not moves:
            break
        est0, v0 = scr.evaluate(calls, [])
        est, viol = scr.evaluate(calls, moves)
        score = est - VIOLATION_WEIGHT * np.maximum(0.0, viol - v0[0])
        if REPLICAS > len(moves):  # two-ship candidates from the best one-ship moves, up to REPLICAS
            two = [m for m in scr.pairs(moves, score - est0[0], PAIR_TOP, REPLICAS - len(moves)) if m.changes not in tried]
            if two:
                est2, viol2 = scr.evaluate(calls, two)
                moves = moves + two
                score = np.concatenate([score, est2 - VIOLATION_WEIGHT * np.maximum(0.0, viol2 - v0[0])])
        st["screen_s"] += time.perf_counter() - t
        st["screened"] += len(moves)
        improved = False
        t = time.perf_counter()
        ranked = _diverse(moves, score, top)
        pairs = [(m, scr.routes_of(sol, m)) for m in ranked]
        pairs = [(m, r) for m, r in pairs if r is not None]
        est_lp = None
        if BLOCKS and pairs:  # stacked PDLP ranks a chunk; the exact LP confirms its best moves
            for b0 in range(0, len(pairs), BATCH):
                if time.perf_counter() > deadline - 1.0:
                    break
                chunk = pairs[b0:b0 + BATCH]
                est_lp = dec.estimate_many([r for _, r in chunk], threads=threads)
                if est_lp is None:
                    pairs = pairs[b0:]  # exact fallback below for this and the remaining chunks
                    break
                st["block_solves"] += 1
                order = sorted(range(len(chunk)), key=lambda j: -est_lp[j])
                for j in order[:CONFIRM]:
                    if est_lp[j] <= sol.profit + 1e-6 or time.perf_counter() > deadline - 1.0:
                        break
                    m, r = chunk[j]
                    new = dec.decode(r, threads=threads)
                    st["decoded"] += 1
                    if new is not None and new.profit > sol.profit + 1e-6:
                        improved = _accept(st, sol, new, m, len(moves), log, on_best)
                        sol = new
                        break
                if improved:
                    break
                tried.update(m.changes for m, _ in chunk)
        if not improved and pairs and (not BLOCKS or est_lp is None) and time.perf_counter() < deadline - 1.0:
            # stacked LP failed (an infeasible plan in the stack) or BLOCKS off: exact, 8 at a time
            if BLOCKS:
                st["block_fallbacks"] += 1
                log(f"ls: stacked LP failed for {len(pairs)} moves; exact decodes instead")
            for b0 in range(0, len(pairs), BATCH):
                if time.perf_counter() > deadline - 1.0:
                    break
                chunk = pairs[b0:b0 + BATCH]
                decoded = dec.decode_many([r for _, r in chunk], threads=threads)
                st["decoded"] += len(chunk)
                cand = [(new, m) for (m, _), new in zip(chunk, decoded) if new is not None and new.profit > sol.profit + 1e-6]
                if cand:
                    new, m = max(cand, key=lambda c: c[0].profit)
                    improved = _accept(st, sol, new, m, len(moves), log, on_best)
                    sol = new
                    break
                tried.update(m.changes for m, _ in chunk)
        st["lp_s"] += time.perf_counter() - t
        if not improved:
            break
    return sol, st
