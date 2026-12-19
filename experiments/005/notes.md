# 005 — scaling fixes found by the held-out smoke test (bundled; validation-driven)

A 120 s smoke run of 002 on ho04 (90 days) returned the all-idle plan (16,858): sub-MIPs overran
their limit in Papilo (10.7 s), idle ships could never be activated by mid-horizon windows
(ships cannot wait outside a visit, so a route can only grow from where it ends), windows shrank
to 3 periods, and every sub-MIP carried all 90 days of inventories.
Changes (all structural, none tuned on held-out profit):
1. sub-MIP presolve off (`submip.PRESOLVE = 0`): time limits are honoured.
2. a freed ship's window starts no later than where its route ends; the window keeps its length.
3. minimum window 10 periods; random_ships/worst_ship use size-capped windows.
4. greedy insertion frees each ship over [1, L] sized to 15,000 binaries.
5. ALNS networks restricted to the 8 nearest ports + 2 nearest producers (baseline stays dense).
6. time-restricted sub-MIP (`submip_tw.py`): only periods [t1-3, t2+5] are modelled; the past is
   constant and the fixed future is protected by exact interval constraints at the window end.
**Expectation:** dev fitness >= 002 (27,096); ho04 smoke at 120 s went 16,858 -> 37,204.
**Result:** fitness 27,842.7 (+63.9% vs 120 s baseline) vs 002's 27,095.7: no regression on dev
(within noise), while ho04 becomes solvable. 7/7 feasible; spread 386..9,468.
**Decision:** 005 is the validation candidate (Phase 4: held-out, 5 seeds, 600 s).
