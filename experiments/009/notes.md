# 009 — 3-5 minute target on the 30-day family (40-60 ships, 40-60 ports)

Family (new, outside frozen data): tune `mirp_alns/family/tune/f01..f03`, held-out `family/heldout/g01..g02`
(generator, 30 days; f01 10p/40c/50 ships/5 products, f02 8/32/40/4, f03 12/48/60/6, g01 9/36/45/3, g02 11/44/55/5).
One 300 s run per instance (seed 0); profit at 180 s read from the incumbent trace.

| exp | change | f01 180/300 | f02 180/300 | f03 180/300 |
|---|---|---|---|---|
| A (007) | current | 77,727 / 85,374 | - | - |
| B (008) | sub-MIPs skip untouched ships | 86,979 / 92,028 | 53,747 / 59,060 | 117,861 / 120,564 |
| C | B + 3 s sub-MIPs + 3 s/ship pricing | 75,290 / 76,148 | - | - |
| **D** | B + shuttle start always | **128,562 / 130,097** | **85,275 / 87,270** | **222,446 / 222,446** |

Mean at 300 s: B 90,551 -> D 146,604 (+62%); at 180 s: 86,196 -> 145,428 (+69%).
Why: pricing one ship over a 10-day window rarely pays a 30-day charter, so greedy insertion spends
120 s adding ships badly; the shuttle builds a 4-11 s start with a few well-placed ships.
C rejected: 3 s sub-MIPs find too little; 3 s pricing builds a worse start.
**Dev regression (D, 120 s, 1 run):** 31,681 vs 007 26,862 / 005 27,843 (+14%); 6/7 better, dev06 -3%.
**Held-out family (D, 300 s):** g01 67,967 @180 / 68,387 @300 (start 64,106 at 6 s); g02 171,447 / 171,647
(start 168,576 at 7 s). Default cuOpt on the monolith (frozen baseline, 300 s) on g01: no solution
(NoTermination after 17.6 s of solving, ~7M binaries; likely the 4 GB GPU).
**Decision:** D is the new default (`solve.SHUTTLE_BELOW = inf`).
Not re-run with D: the 60/90-day held-out set (ho01-04) and stress.
