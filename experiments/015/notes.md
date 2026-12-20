# 015 — 10k candidates per step and richer operators (branch exp/warp-alns)

**10k replicas (commit 61d9cf1):** richer one-ship moves (longer stays, round trips, delays,
idle-ship activation; ~4,900 on f01) plus two-ship pairs of the best 150 one-ship moves, up to
10,000 candidates per step (~0.25 s generation + GPU screen). In a 60 s f01 run all 13 accepted
steps were pairs, mostly with round trips.

**Operators (`mirp_alns/warpmoves.py`, user idea):** relocate (call to another ship, 2 ships),
exchange (same-kind calls swap ports, 2 ships), two_opt (swap consecutive calls), reshuttle (rest of
route -> producer/consumer round trips). Plus diversity (`fastls._diverse`): one ship change may
appear in at most 2 of the 24 decoded moves (the 10k run on mirp-cuda stopped after 5 steps because
the top 24 were pairs of the same failing moves).

300 s, seed 0, one run each (@60 / @180 / @300); all verified:

| instance | before (exp 014) | 10k replicas | 10k + operators + diversity |
|---|---|---|---|
| f01 | 142,652 / 149,046 / 151,044 | 153,059 / 155,723 / 155,773 | 156,867 / 157,097 / **157,235** |
| f02 | 93,072 / 96,716 / 96,716 | 94,481 / 100,850 / **101,116** | 90,706 / 90,706 / 93,356 |
| f03 | 233,548 / 247,945 / 247,995 | 244,858 / 246,010 / 246,010 | 235,092 / 254,444 / **260,649** |
| g01 (held-out) | 78,518 / 83,636 / 83,734 | 87,057 / 89,456 / **89,456** | 83,661 / 83,832 / 84,443 |
| g02 (held-out) | 182,449 / 187,646 / 187,696 | 189,629 / 189,679 / 189,679 | 190,644 / 194,118 / **195,823** |
| sum of 5 | 771,235 | 782,034 (+1.4%) | **791,506 (+2.6%)** |
| mirp-cuda (M) | 78.72 / 78.75 | 78.28 / 78.31 | 78.97 / 78.99 |
| mirp-cuda, diversity only (no new operators) | | | 79.31 / **79.34** |

Accepted local-search steps by operator (all runs with the operators; pairs counted per part):
round_trip 70, insert 54, swap_port 41, truncate 24, reshuttle 12, exchange 10, stay +-1 6,
two_opt 4, remove 3, relocate 0.

**Reading:** the totals improve, but single instances swing by -7.7% (f02) to +5.9% (f03): the search
now ends in different local optima depending on its path, so one run per configuration no longer
separates changes of a few %. On mirp-cuda, diversity is the useful part (+1.3% alone; +0.9% with
the operators). relocate never won a step; reshuttle and exchange did.
**Kept:** everything (best sum), pending a multi-seed check.

## Multi-seed check on the mirp-cuda example (user: 3 settings, 3 seeds, 300 s)

| setting | seed 0 / 1 / 2 (M) | mean @180 s | mean @300 s | sd @300 s |
|---|---|---|---|---|
| 10k only (61d9cf1) | 78.31 / 78.35 / 78.54 | 78.37 | 78.40 | 0.12 |
| **10k + diversity** | **79.34 / 78.47 / 78.88** | **78.78** | **78.90** | 0.44 |
| 10k + operators + diversity | 78.99 / 78.38 / 78.60 | 78.63 | 78.66 | 0.31 |

Starts (cuOpt, not reproducible): 74.65 / 70.01 / 74.78M, the same for all settings per seed.
Diversity-only wins on every seed; the operators lose 0.24M on average on this instance (they add
~6,500 candidates that rarely win). Mean gap to mirp-cuda CG (80.71M): 2.2%; best seed 1.7%.
**Default now:** diversity on, operators off (`fastls.EXTRA = False`; `bench/solve_extra.py` turns
them on). The single-run family numbers above favoured the operators (+1.2% in total), but they
swing +-8% per instance; not re-checked with seeds.
