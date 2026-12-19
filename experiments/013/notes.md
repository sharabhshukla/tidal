# 013 — stop repair sub-MIPs when they stop improving (user idea)

cuOpt 26.10 has no stall stop: limits are time, node, work and gap only; MIP callbacks return void;
the C API has no interrupt. The only way is chunks: solve `chunk` s from the current plan, continue
from the new incumbent only while a chunk improves, up to 8 s. `mirp_alns/bench/stall_submip.py`
compares that with today's single 8 s solve on the same 16 neighbourhoods (decoded gains).

| stage | single 8 s: time, improving, gain/s | chunks of 4 s: time, improving, gain/s | last improvement in single solves |
|---|---|---|---|
| f01 start (126.5k) | 129 s, 11 of 16, **39.5** | 99 s, 5 of 16, 6.1 | median 5.9 s, 90% by 7.4 s |
| f01 late (128.9k) | 129 s, 3 of 16, **20.2** | 72 s, 1 of 16, 0.7 | median 6.4 s |
| mirp-cuda start (71.3M) | 125 s, 16 of 16, **212.7k** | 125 s, 16 of 16, 190.9k | median 4.9 s |

A 2 s chunk test found no improvement at all (first improvements came at 2.2 and 6.2 s).

**Reading:** on f01 the improvements arrive late in the solve (after 3–7 s of cuOpt work), and
a restart throws away the progress made so far (LP, heuristic population). A chunk without a new
incumbent is not a stalled solve: it is often 1–3 s from one. Stopping early loses most of the gain;
the time saved does not pay for it. On mirp-cuda nearly every solve improves early and keeps
improving, so the stop rarely fires and the restarts cost 10%.
**Decision:** rejected; the 8 s single solve stays. Unimproving solves late in the search (13 of 16 at
128.9k) are the real waste. The fix is not to stop them sooner but to make fewer of them: cheap route
moves between sub-MIPs (next experiment, if wanted).
