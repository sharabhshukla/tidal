# MIRP ALNS on cuOpt: report

## Problem and model

This is a multi-product maritime inventory routing problem (MIRP). Producers and consumers each
have one tank per product, and ships share a single capacity across all products. Routing is free,
quantities are continuous, and a visit lasts 1–3 periods of one day. Profit is revenue minus
purchases, sailing, port fees, operating cost and charter (charged for the whole horizon if a ship
is used).

The compact model is an arc-flow MILP over
several products. It has one time-space network per ship, with stay nodes (port, period, k).
`mirp_alns/verify.py` checks every reported schedule independently.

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
     improves. On a 50-ship test problem the screen ranks moves like the LP (Spearman 0.72; 9 of its
     top 10 improve).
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

All results are verified feasible. Example problem `instances/25_ships_30_days.json` (25 ships,
15 ports, 5 products, 30 days, sea-route distances), RTX 500 Ada laptop GPU (4 GB), 300 s:

| version | result |
|---|---|
| default cuOpt on the full model | no plan |
| ALNS without local search | 74.60M |
| local search, cuOpt start (first plan at about 63 s), seeds 0–2 | mean 78.90M (78.47–79.34M) |
| current: min-conflicts start (first plan at 6–8 s, 75.46M), seeds 0–2 | mean **80.32M** (80.77 / 79.92 / 80.27M); mean 80.12M at 180 s |
| column generation (reference) | 80.71M in 228 s (bound 83.02M) |

On 30-day test problems with 40–60 ships and ports, the local search raised the 300 s profit by
11–34% over ALNS alone, and the 180 s result was within 1% of the 300 s result.

**Gaps.** The LP relaxation of the full model is essentially the same as cuOpt's branch-and-bound
bound, and 1.3–2× the best profit found, so large gaps to cuOpt's bound reflect a weak LP, not
necessarily weak solutions. For 50 ships and 50 ports, the dense LP (9.5M variables) did not
converge on the 4 GB GPU.

**What did not help:** running 4–8 searches at once with CUDA MPS (CPU and GPU
saturate; 2 at once helped before the local search existed), stopping sub-MIPs when they stall
(cuOpt has no stall stop; restarting in chunks lost 85–97% of the gain), warm-starting PDLP from
the previous plan's LP (no speed-up: small PDLP solves are latency bound), solving the candidate
LPs as one block-diagonal LP (fast without crossover, but crossover is not block-wise; it tied with
8 concurrent exact LPs), and four extra two-ship / route-rebuilding operators (−0.3% over 3 seeds).

## Determinism

cuOpt 26.10's deterministic MIP mode drops warm starts and found no incumbent on these MIPs, so the
solver runs in opportunistic mode (a decision taken with the user). The same seed can give different
results; the local search's concurrent LP solves add to this.

## Known weaknesses

- **Few runs.** Results depend on which local optimum the search reaches: the example ranges
  79.92–80.77M over 3 seeds (one run of the previous version reached 81.12M).
- **0.5% below column generation** on the example (mean 80.32M at 300 s against 80.71M in
  228 s; one of three seeds beats it). Seeds wait in local optima for up to a minute or more until
  ALNS finds a way out. The min-conflicts repair has only been tested on this problem.
- **The screen's greedy quantities are pessimistic** (113k against the LP's 129k on a 50-ship test problem): it ranks
  moves well, but the exact LP is still needed for every accepted move.
- **The API keeps jobs in memory.** Use one instance per GPU. It has no authentication.
