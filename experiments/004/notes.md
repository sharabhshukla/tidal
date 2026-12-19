# 004 — 2.5 s sub-MIPs in the ALNS only (greedy init back to 6 s per ship)

**Change vs 002:** `alns.Params.submip_time` 8.0 -> 2.5 (INIT_TIME stays 6.0).
**Why:** 003 confounded two changes; its loss came from the init. This isolates the ALNS-phase effect.
**Expectation:** init as in 002 (27-52 s), then ~3x the iterations; fitness >= 002 if the
dev02 microbenchmark (gain/s 685 @2 s vs 460 @8 s) carries over.
**Result:** fitness 26,853.4 (+56.3% vs baseline) vs 002's 27,095.7 -> no difference within noise.
Per-instance: better on dev02/03/04, worse on dev01/05/06/07 (spreads 450..6,190).
Operator gain/s (002 vs 003+004): related_ships 65/65, time_window 7/60, random_ships 14/57,
critical_port 45/46, product_shortfall 76/46, worst_ship 0/5 -> sub-MIP length barely changes
gain/s; worst_ship is dead weight in both settings.
**Finding:** rerun spread (cuOpt opportunistic) is 10-25% of profit, so 2 reruns cannot
resolve changes below ~10%. Research budget (3 h) reached after this experiment.
