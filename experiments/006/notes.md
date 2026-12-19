# 006 — full-horizon shuttle construction for long horizons (user-approved stress fix)

**Diagnosis (val005_stress):** all-idle plan 136,278 after 1,800 s. The verifier charges a used
ship's charter for the whole horizon (70 x 180 = 12,600 for a large ship), but on stress the
insertion pricer can free a ship for only 10 of 180 periods (15,000-binary budget / 3,540 arcs per
period), and ALNS windows are 10-20 periods: no route that fits a window pays its charter.
**Change:** `shuttle.py` gives idle ships whole-horizon producer->consumer shuttles chosen by margin
per day against remaining consumer demand; quantities from the exact decoder LP. Used only when the
largest ship's pricing window < 20% of the horizon (`solve.SHUTTLE_BELOW`). Window shares: dev 1.0,
ho01 0.58, ho02 0.44, ho03 0.37, ho04 0.27, stress 0.06 -> only stress changes; dev and held-out
validation results stay valid without re-running.
**Standalone check:** shuttle plan on stress decodes to 321,211, verified feasible (46 s, 20 ships).
Pruning loss-making ships by their own contribution lowered the total (289k), so the best round is kept.
**Run:** stress, 1,800 s, seed 0.
**Result:** (pending)

**Result (val006_stress):** 321,211 verified (2.36x the idle plan), but the ALNS made 0 improvements:
1,622 of 1,662 sub-MIPs returned Infeasible in ~0.01 s. HiGHS finds the same LPs feasible; cuOpt
rejects end-of-window intervals that are tight to ~1e-7 after LP rounding. The same false
infeasibility hit 30-90% of sub-MIPs in the held-out validation (val005) and ~2% on dev.
**Follow-up -> 007.**
