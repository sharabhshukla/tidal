# MIRP ALNS on cuOpt: report

## Problem and model

This is a multi-product maritime inventory routing problem (MIRP). Producers and consumers each
have one tank per product, and ships share a single capacity across all products. Routing is free,
quantities are continuous, and a visit lasts 1–3 periods of one day. Profit is revenue minus
purchases, sailing, port fees, operating cost and charter (charged for the whole horizon if a ship
is used).

The compact model is Corollary 1 (Variation B) of `docs/mirp_cg_variations_v4.pdf`, extended to
several products. It has one time-space network per ship, with stay nodes (port, period, k).
`mirp_alns/verify.py` (frozen) checks every reported schedule independently.

## Algorithm

1. **Start.** Full-horizon producer→consumer shuttles, with quantities from the exact LP. There are
   two fallbacks: shuttles from an empty plan when the all-idle plan is infeasible, then cuOpt on
   the whole sparsified model (at most 60 s). An infeasible shuttle plan is first repaired by
   **min-conflicts** (after Minton et al.; `fastls.min_conflicts`): the GPU screen scores every
   one-ship change, the one leaving the least inventory violation is taken, plans are never
   revisited, and the exact LP checks feasibility every 10 steps.
2. **Local search on the GPU** (`fastls.py`, `warpsim.py`).
   - Each step screens about 10,000 candidates with an NVIDIA Warp kernel: one GPU thread per
     candidate simulates every day, ship and tank with a greedy quantity rule (~0.25 s per step).
   - Candidates: every one-ship move of the plan (remove, truncate, insert a visit or a round trip,
     change a port, stay longer or shorter, delay, activate an idle ship), plus pairs of the best
     150 on different ships.
   - The 24 best-ranked (each move in at most 2 of them) are decoded exactly, 8 LPs at a time, and
     the best improving one is taken. It runs on every new current plan until no ranked move
     improves. On f01 the screen ranks moves like the LP (Spearman 0.72; 9 of its top 10 improve).
3. **ALNS**, to leave local optima.
   - Destroy operators: random ships, time window, related ships, critical port, product
     shortfall. Each picks at least a 10-period window, sized to about 6,000 free binaries.
   - Repair: a **time-restricted cuOpt sub-MIP** (8 s) that models only the window. Ships with no
     stay in the window are constants, the past is fixed, and the fixed future is protected by exact
     end-of-window intervals (widened by 1e-6). It is warm-started from the current plan.
   - Acceptance: simulated annealing, adaptive operator weights and restarts.
4. **Exact LP** for quantities (cuOpt PDLP + crossover on the GPU), run after each change while it
   costs under 1 s. Otherwise sub-MIP plans are stitched from their own quantities and the best one
   is polished once at the end.
5. **Sparsity.** Sailing is limited to the 8 nearest ports plus the 2 nearest producers.

## Results

All results are verified feasible, seed 0, one run each unless stated. "Default cuOpt" is the
frozen baseline: cuOpt on the full dense monolith with default settings.

**30-day family** (40–60 ships and ports), RTX 500 Ada laptop GPU (4 GB):

| instance | default cuOpt | ALNS without local search, 300 s | current: 60 s / 180 s / 300 s |
|---|---|---|---|
| f01 (50 ships, 50 ports) | – | 128,900 | 154,407 / 160,117 / **160,167** (+24.3%) |
| f02 (40 ships, 40 ports) | – | 90,225 | 91,268 / 99,030 / **99,755** (+10.6%) |
| f03 (60 ships, 60 ports) | – | 222,496 | 246,075 / 256,246 / **256,246** (+15.2%) |
| g01, held-out (45 ships, 45 ports) | no solution | 68,387 | 88,216 / 90,962 / **91,806** (+34.2%) |
| g02, held-out (55 ships, 55 ports) | not run | 171,647 | 192,979 / 193,079 / **193,079** (+12.5%) |

The 180 s result is within 1% of the 300 s result on every family instance.

**mirp-cuda 30-day global example** (25 ships, 15 ports, 5 products, sea-route distances), 300 s:

| version | result |
|---|---|
| ALNS without local search | 74.60M |
| local search, cuOpt start (first plan at about 63 s), seeds 0–2 | mean 78.90M (78.47–79.34M) |
| current: min-conflicts start (first plan at 6–8 s, 75.46M), seeds 0–2 | mean **80.32M** (80.77 / 79.92 / 80.27M); mean 80.12M at 180 s |
| mirp-cuda column generation | 80.71M in 228 s (bound 83.02M) |

**Older sets** (before the local search; not re-run):

| set | time | default cuOpt | ALNS |
|---|---|---|---|
| dev (7 × 30 d, 4–10 ships) | 120 s | 18,501 | **31,681** (+71%; 1 run) |
| held-out ho01–04 (60/90 d, 8–12 ships) | 600 s | 39,789 / 24,778 / 44,511 / no solution | mean 52,544 over 5 seeds (before the slack fix) |
| stress (180 d, 100 ships, 100 ports) | 1,800 s | cannot build | 338,161 (the all-idle plan earns 136,278) |

**Gaps.** The LP relaxation of the monolith is essentially the same as cuOpt's branch-and-bound
bound (dev01: 25,973 against 25,909; dev06: identical), and 1.3–2× the best profit found. The
large gaps to `bounds.json` therefore reflect a weak LP, not necessarily weak solutions. For 50
ships and 50 ports, the dense LP (9.5M variables) did not converge on the 4 GB GPU.

**What did not help:** running 4–8 searches at once with CUDA MPS (CPU and GPU
saturate; 2 at once helped before the local search existed), stopping sub-MIPs when they stall
(cuOpt has no stall stop; restarting in chunks lost 85–97% of the gain), warm-starting PDLP from
the previous plan's LP (no speed-up: small PDLP solves are latency bound), solving the candidate
LPs as one block-diagonal LP (fast without crossover, but crossover is not block-wise; it tied with
8 concurrent exact LPs), and four extra two-ship / route-rebuilding operators (−0.3% over 3 seeds).

## Determinism

cuOpt 26.10's deterministic MIP mode drops warm starts and found no incumbent on these MIPs, so the
solver runs in opportunistic mode (a decision taken with the user). The same seed can give different
results; the local search's concurrent LP solves add to this. Seed spread is large on 90-day instances (ho04: 34.6k–63.4k).

## Known weaknesses

- **Single runs.** Since the local search, results depend on which local optimum the search
  reaches: per-instance results moved by up to ±8% between versions, and the mirp-cuda example
  ranges 79.92–80.77M over 3 seeds (one run of the previous version reached 81.12M). Only the mirp-cuda example was checked with several seeds.
- **Held-out ho01–04 and stress not re-validated** with the current code.
- **mirp-cuda example: 0.5% below column generation** (mean 80.32M at 300 s against 80.71M in
  228 s; one of three seeds beats it). Seeds wait in local optima for up to a minute or more until
  ALNS finds a way out. The min-conflicts repair has only been tested on this instance.
- **The screen's greedy quantities are pessimistic** (113k against the LP's 129k on f01): it ranks
  moves well, but the exact LP is still needed for every accepted move.
- **The API keeps jobs in memory.** Use one instance per GPU. It has no authentication.
