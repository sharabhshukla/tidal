# 008 — faster steps at scale (user request: good solution in 5 minutes on 60 d / 50 ships / 100 ports)

Test instance (new, outside the frozen data): `mirp_alns/scale/scale01_p20c80_s50_k5_60d.json`
(generator spec: 20 producers, 80 consumers, 50 ships, 5 products, 60 days, seed 401, 2000x1400 nm).
Reference: code 007 for 3,600 s (`runs/ref007_scale01`) defines "good".

Changes:
1. sub-MIPs leave out ships with no port stay in the window (constants), and fix route arcs outside
   the window (lb = 1). Presolve is off, so before this cuOpt saw every ship's whole route as binaries.
2. plan stitching: when the full-plan LP averages >= 1 s (`submip_tw.EXACT_DECODE_BELOW`), a repair's
   plan is the current plan outside [ta, tb] plus the sub-MIP's quantities and rates inside it; the
   full-plan LP runs once at the end on the best plan (`solve.POLISH_RESERVE` = 2.5 x its mean time).
   Dev-sized instances keep the exact LP every step (unchanged behaviour there).
   Check on dev02 (forced stitching): 7/7 stitched plans verified; profit = exact LP in 6/7.
3. `lp.solve_cuopt` accepts an LP primal/dual warm start (benchmark only so far).
Benchmarks: `mirp_alns/bench/bench_decoder.py`, `mirp_alns/bench/bench_parallel.py`.
**Result (family f01, 300 s, 1 run):** 007 85,374 -> 008 92,028 (+7.8%); @180 s 77,727 -> 86,979.
The full-plan LP costs 0.13 s here, so stitching is inactive at this size; the gain is from smaller
sub-MIPs (start plan 74.8k -> 84.8k). The 60 d reference run was stopped when the target changed to
30 d / 50 ships / 50 ports; the dense LP bound (9.5M vars) was stopped unconverged at primal ~279k /
dual ~270k (PDLP, 2 min) to free the GPU: indicative only, not a proven bound.
