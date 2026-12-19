# 001 — scaffold ALNS (reference candidate)

**Change:** none; first full evaluation of the Phase 2 scaffold.
- Greedy insertion: each ship gets a 6 s single-ship sub-MIP (capped at 40% of T).
- ALNS: 6 destroy operators with equal initial weights; repair = monolith sub-MIP
  (default cuOpt, warm-started, 8 s cap); target neighbourhood size 6,000 free binaries,
  growing ×1.25 after 8 stalls; restart from best after 25; SA temp 0.2% of |profit|.

**Why:** reference point for all later experiments.

**Expectation:** beats the 120 s baseline on most dev instances (dev01 smoke test: 17,965 vs 13,096).

**Eval:** `python -m mirp_alns.evaluate --set dev --time-limit 120 --reruns 2 --tag exp001`

**Result:** fitness 21,144.5 (mean vs 120 s baseline +39.4%), feasible 7/7.
Wins on dev01/02/03/05/07 (+23% .. +148%), but dev04 -45%, dev06 -51%: there every
sub-MIP returned NoTermination in 0.0 s (also dev05 run0 after init), so the ALNS spun
~1,000 empty iterations. Cause: cuOpt rejects the MIP start, "Initial solution violates
variable bounds" -- decoder LP rates lie ~1e-6 outside their bounds.
Where it works, gains come from related_ships, product_shortfall, critical_port;
random_ships / time_window / worst_ship gave nothing. Only 8-12 iterations per run
(each sub-MIP uses its full 8 s, mostly cuOpt presolve/probing).

**Next:** 002 = clip the MIP start to the variable bounds (bug fix only).
