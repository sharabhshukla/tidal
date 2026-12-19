# 007 — bug fix: 1e-6 slack on end-of-window intervals; lean shuttle routes

1. `submip_tw.SLACK = 1e-6` widens the exact end-of-window intervals (inventory at tb, load bounds).
   With it the stress sub-MIPs that cuOpt called Infeasible solve (FeasibleFound in 10 s, HiGHS
   agreed they were feasible). Final schedules are still decoded by the exact LP and verified.
2. shuttle routes are re-decoded operating only where the LP moved cargo (321,211 -> 335,461 on stress).
**Expectation:** dev unchanged or better (the bug hit only ~2% there); stress improves beyond the start.
**Runs:** dev 120 s x 2 (regression check), stress 1,800 s seed 0.
**Result:**
- stress: 338,161 verified (idle 136,278; shuttle start 335,461). Sub-MIPs 115/115 FeasibleFound (was
  1,622/1,662 Infeasible). Only 115 iterations: the full-horizon decoder LP takes ~18 s per call on
  stress (32 calls = 570 s); this is the stress bottleneck now.
- dev: fitness 26,862.2 (+59.7% vs 120 s baseline) vs 005's 27,842.7: -3.5%, inside rerun spread
  (up to 11.6k on dev02); 0 infeasible sub-MIPs on dev (005 had 3).
**Decision:** keep both fixes (bug fix; no measurable dev change). Held-out needs re-validation.
