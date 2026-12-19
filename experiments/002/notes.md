# 002 — clip MIP start to bounds (bug fix)

**Change:** `submip.start_vector` clips x0 to [lb, ub].
**Why:** 001 showed cuOpt rejecting every MIP start whose LP-derived rates were ~1e-6 outside bounds.
**Expectation:** dev04/dev06 now improve like the other instances; fitness up substantially.
**Result:** fitness 27,095.7 (+59.3% vs 120 s baseline; 120 s ALNS ~= 300 s cuOpt mean 27,352).
Feasible 7/7; 6/7 beat baseline (dev04 -0.8%); spread between reruns 276..2,080.
Only 8-15 iterations per run, and 50-90% of them improve -> the search is time-starved.
Greedy init takes 27-52 s of the 120 s.

**Next:** measure sub-MIP time vs gain to make repairs cheaper (more iterations).
