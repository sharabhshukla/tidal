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
   the whole sparsified model (at most 60 s).
2. **ALNS.**
   - Destroy operators: random ships, time window, related ships, critical port, product
     shortfall. Each picks at least a 10-period window, sized to about 6,000 free binaries.
   - Repair: a **time-restricted cuOpt sub-MIP** (8 s) that models only the window. Ships with no
     stay in the window are constants, the past is fixed, and the fixed future is protected by exact
     end-of-window intervals (widened by 1e-6). It is warm-started from the current plan.
   - Acceptance: simulated annealing, adaptive operator weights and restarts.
3. **Exact LP** for quantities, run after each repair while it costs under 1 s. Otherwise plans are
   stitched from the sub-MIP quantities and the best one is polished once at the end.
4. **Sparsity.** Sailing is limited to the 8 nearest ports plus the 2 nearest producers.

## Results

All results are verified feasible. "Default cuOpt" is the frozen baseline: cuOpt on the full dense
monolith with default settings.

| set | time | default cuOpt | ALNS |
|---|---|---|---|
| dev (7 × 30 d, 4–10 ships) | 120 s | 18,501 | **31,681** (+71%; 1 run) |
| dev | 300 s (cuOpt) vs 120 s (ALNS) | 27,352 | 31,681 |
| held-out ho01–04 (60/90 d, 8–12 ships) | 600 s | 39,789 / 24,778 / 44,511 / no solution | mean 52,544 over 5 seeds (exp 005, before the slack fix) |
| family tune f01–f03 (30 d, 40–60 ships and ports) | 180 / 300 s | – | 145,428 / 146,604 mean (B → D: +69% / +62%) |
| family held-out g01 (45 ships, 45 ports) | 180 / 300 s | no solution | 67,967 / 68,387 |
| family held-out g02 (55 ships, 55 ports) | 180 / 300 s | not run | 171,447 / 171,647 |
| stress (180 d, 100 ships, 100 ports) | 1,800 s | cannot build | 338,161 (the all-idle plan earns 136,278) |
| mirp-cuda 30-day global example (25 ships, 15 ports, sea routes) | 300 s | – | 74.60M; mirp-cuda CG reached 80.71M in 228 s (bound 83.02M) |

**Gaps.** The LP relaxation of the monolith is essentially the same as cuOpt's branch-and-bound
bound (dev01: 25,973 against 25,909; dev06: identical), and 1.3–2× the best profit found. The
large gaps to `bounds.json` therefore reflect a weak LP, not necessarily weak solutions. For 50
ships and 50 ports, the dense LP (9.5M variables) did not converge on the 4 GB GPU.

**Speed.** On the 30-day family a feasible plan exists within 5–10 s, and 180 s reaches 99–100% of
the 300 s result.

## Determinism

cuOpt 26.10's deterministic MIP mode drops warm starts and found no incumbent on these MIPs, so the
solver runs in opportunistic mode (a decision taken with the user). The same seed can give different
results. Seed spread is large on 90-day instances (ho04: 34.6k–63.4k).

## Known weaknesses

- **Held-out ho01–04 not re-validated.** The validation used exp 005, which suffered false
  "Infeasible" sub-MIPs (30–90% of steps), later fixed by the 1e-6 slack. The current code has not
  been re-validated on ho01–04 or on stress since the cleanup.
- **mirp-cuda example: 7.6% below its column-generation solution.**
  - Mandatory production makes the idle and shuttle starts infeasible, so cuOpt spends up to 60 s
    finding a start.
  - 10-day windows are shorter than 17-day ocean legs.
  - The 8-nearest-port restriction cuts some lanes on a 15-port network.
- **Long horizons converge slowly.** Results vary a lot by seed, and there are only about 20–35
  ALNS steps in 300 s on the family instances.
- **The API keeps jobs in memory.** Use one instance per GPU. It has no authentication.

## Experiments

`experiments/summary.md` lists every experiment. Each `experiments/NNN/notes.md` records the
hypothesis, the change, the result and the decision.
