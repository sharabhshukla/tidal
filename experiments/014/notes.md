# 014 — GPU-screened local search (NVIDIA Warp) + batched exact LPs (branch exp/warp-alns)

**Idea (user):** validate route moves with a CUDA simulation in Warp, 100s–1000s of candidates in
parallel, and make the exact LP fast by exploiting that neighbouring LPs are nearly the same.

## Screen (`mirp_alns/warpsim.py`)
One GPU thread per candidate simulates all days, ships and tanks with a greedy quantity rule
(producers: lift what would overflow, then load for the next consumer calls' free room; consumers:
discharge what fits and sell at max). Route costs are exact on the CPU. Moves: remove / insert /
swap port of a call, stay +-1, truncate route (~1,000 per plan on f01).
Benchmark `bench/warp_screen.py` on f01 at 128.9k:
- speed: 1,042 moves 0.04 s, 10,000 moves 0.19 s on the GPU; Warp's CPU backend 0.06 s for 1,000
- estimate of the plan itself: 113.4k against LP 128.9k (greedy quantities are pessimistic), but
  ranking holds: Spearman 0.72 between screened and exact change (143 random moves); 9 of the
  screen's top 10 moves improve exactly (+540 to +1,617 each); 27% of random moves improve
  (inserts improve most often).

## Local search (`mirp_alns/fastls.py`, on in alns.Params.local_search)
Step = screen all moves, decode the 24 best-ranked exactly (8 concurrent LPs at a time), take the best
improving move of the first batch that has one. Runs on every new current plan, between the cuOpt
sub-MIP iterations. First version (top 6, first improvement): f01 135,260 @300 s; top 20: 148,776.

## Exact LP for many neighbouring plans (`bench/batch_lp.py`, 20 top-screened candidates)

| 20 LPs | f01 (20k vars) | mirp-cuda (11k) | exact |
|---|---|---|---|
| sequential PDLP + crossover | 10.4–13.1 s | 8.1–9.0 s | yes |
| warm start from the plan's LP (values by key) | no gain (0.47 vs 0.47 s each) | no gain | yes |
| 8 threads (`lp.solve_lps`) | 4.5 s (2.3–2.9x) | 3.5–3.7 s (2.5x) | yes |
| cuOpt BatchSolve (deprecated; C++ threads) | 4.9 s | 3.5 s | yes |
| block-diagonal stack, PDLP (`lp.solve_lp_blocks`, user idea) | **3.2 s** | **1.3 s (7x)** | ~1e-5 rel. |
| block-diagonal stack + crossover | 12.3 s | 21.5 s | yes |

Why: PDLP on these LPs is launch-latency bound (f01: 1,200 iterations in 0.49 s, ~0.4 ms each), so
fewer iterations (warm start) barely matter, while concurrency does. The stack makes each iteration
one large SpMV and is the fastest, but cuOpt's crossover (CPU) runs on the whole stack and grows
faster than linearly, so a stacked solve is only approximate. Used as a ranker ("blocks": stack 8,
confirm the best with one exact LP; `fastls.BLOCKS`), 75% of confirmations improved, but end to end
it tied the 8-thread exact decode (f01 60 s: 139.2–139.8k vs 142.4k; mirp-cuda 300 s: 78.72M vs
78.75M). Default: 8 threads, exact. No stacked solve failed (an infeasible member would sink the
stack; the fallback to exact decodes was never needed).

## Results at 300 s (1 run each, seed 0; verified)

| instance | before (exp 012) @60 / @180 / @300 | local search @60 / @180 / @300 |
|---|---|---|
| f01 | 128,531 / 128,900 / 128,900 | 142,652 / 149,046 / **151,044 (+17.2%)** |
| f02 | 83,595 / 88,436 / 90,225 | 93,072 / 96,716 / **96,716 (+7.2%)** |
| f03 | 222,496 / 222,496 / 222,496 | 233,548 / 247,945 / **247,995 (+11.5%)** |
| mirp-cuda 30 d (sea routes) | – / 73.52M / 74.60M | – / 78.72M / **78.75M (+5.6%)** |

Family mean @300 s 165,251 against 147,207 (+12.3%); @180 s the new code beats the old @300 s on every
instance. mirp-cuda: gap to mirp-cuda CG (80.71M) 7.6% -> 2.4% (cuOpt start takes the first 62 s).
The local search finds most of the gain; sub-MIP iterations fall from 33 to 15–24 in 300 s.
API tests 7/7 (the warm-start test now asserts "never below the previous plan": PDLP + crossover may
pick an equally optimal vertex that moves cargo in fewer periods, +50 on dev01).

**Held-out (never used for tuning), 300 s:** g01 78,518 / 83,636 / **83,734** (@60/@180/@300) against
68,387 @300 s before (exp 010 code, +22.4%); g02 182,449 / 187,646 / **187,696** against 171,647 (+9.4%).
The gain carries over to unseen instances.
