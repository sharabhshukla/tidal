# 003 — shorter repairs: 2.5 s per sub-MIP and per greedy-insertion ship (was 8 s / 6 s)

**Change:** `alns.Params.submip_time` 8.0 -> 2.5; `solve.INIT_TIME` 6.0 -> 2.5.
**Why:** microbenchmark on dev02 (12 fixed neighbourhoods from the 120 s baseline solution):
gain/s 685 @2 s, 608 @4 s, 460 @8 s; 9/12 still improve at 2 s. 002 improved on 50-90% of
its only 8-15 iterations, so it is time-starved.
**Expectation:** ~3x iterations, fitness above 002's 27,096 on most instances.
**Result:** fitness 24,810.2 (+45.6% vs baseline) -- WORSE than 002 (27,096); spread up to 3,590.
Iterations rose to 31-63, but the greedy start collapsed at 2.5 s per ship (dev07 init 9,710 vs
20,199 in 002; dev04 17,510 vs 30,223): a full-horizon single-ship MIP from an idle fleet needs
more than 2.5 s. Two parameters were changed at once, so the ALNS-phase effect is confounded.
**Lesson:** the microbenchmark started from a good solution; it does not represent the init phase.
**Next:** 004 = restore INIT_TIME 6 s, keep submip_time 2.5 s (isolates the ALNS-phase change).
