# 010 — mirp-cuda 30-day global example (sea routes, mandatory rates)

Instance: `instances/25_ships_30_days.json`, converted by `convert_mirp_cuda.py` from
mirp-cuda `examples/benchmark_30_days.py`. It has 25 ships (5 × 25 kt, 5 × 75 kt, 15 × 400 kt),
5 producers, 10 consumers, 5 products and 30 days. Sea distances come from mirp-cuda's
`sea_distance_nm` (searoute), stored as `distance_nm`; plans are checked with `verify_sea.py`.

Changes (start only; the ALNS loop is unchanged):
1. `instance.py`: an optional `distance_nm` matrix replaces Euclidean distances.
2. `shuttle.build` accepts no base plan: the all-idle plan is infeasible here, because mandatory
   production overflows the producer tanks by about day 12 unless ships lift it.
3. `init.from_monolith`: when the shuttle plan is infeasible too (it was here: trips chosen by
   margin do not guarantee lifting at every producer tank), cuOpt solves the whole sparsified model
   for min(60 s, 0.2 × T). Its first incumbent came at 7.1 s (57.0M); after 60 s it had 71.34M.
Family and dev instances never reach changes 2–3: their idle plan is feasible.

**Result (300 s, seed 0):** 71.34M at 62 s → 73.43M at 120 s → 74.57M at 240 s → **74.60M** at 300 s,
verified. mirp-cuda's column generation reached 80.71M in 228 s (bound 83.02M) in its best saved run
and 76.59M in 296 s in an older one.
**Likely causes of the gap:** about 60 s spent finding a start; 10-day windows against 17-day legs;
the 8-nearest-port restriction on a 15-port network.
