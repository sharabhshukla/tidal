# 012 — decoder LP on the GPU: PDLP + crossover (user decision)

**Request:** every LP should be solved on the GPU, with barrier or PDLP. The only LP the solver
builds itself is the decoder (full-plan quantities for fixed routes); it used CPU dual simplex.
Benchmark: `mirp_alns/bench/decoder_lp.py` (best of 2 solves; each result verified with
`verify_sea`, which applies `verify.py`'s rules).

| LP (vars) | dual simplex (CPU) | barrier | barrier+crossover | PDLP | PDLP tight (1e-8) | **PDLP+crossover** |
|---|---|---|---|---|---|---|
| dev02 (4k) | 0.04 s | 0.11 s, -0 | 0.11 s, -0 | 0.49 s | 0.45 s, -0 | 0.40 s, **+50** |
| f01 (20k) | 0.14 s | 0.13 s, -0.2 | 0.29 s, -0.2 | 0.50 s, **not verified** | 0.61 s, -0 | 0.53 s, +0 |
| mirp-cuda (11k) | 0.22 s | 0.12 s, -520 | 0.27 s, -520 | 0.35 s, **not verified** | 0.35 s, -500 | 0.33 s, **+4,500** |
| stress (254k) | 14.9 s | 0.93 s, -7,651 | 23.7 s, -7,651 | 2.57 s, **not verified** | 9.2 s, -7,650 | **7.1 s, +12,100** |

Profit is shown against dual simplex. "Not verified" means plain PDLP's ~1e-4 tolerance breaks
handling or capacity limits by 4e-4 to 3e-3 kt. Barrier's interior solution spreads cargo over more
handling periods, each costing operating cost. PDLP + crossover returns a vertex: it was verified on
all four, gave equal or higher profit, and was 2.1x faster on the large LP. It is slower on small
LPs (fixed GPU overhead), but those cost under 0.5 s.
**Change:** `decoder.LP_METHOD = 1` (PDLP), `LP_EXTRA = {"crossover": True}`, time limit 120 s.
**Regression (family tune, 300 s, 1 run):** f01 128,900 / 128,900 (180 / 300 s), f02 88,436 / 90,225,
f03 222,496 / 222,496. Mean 146,611 / 147,207, against dual simplex 145,428 / 146,604 (+0.8% / +0.4%,
within noise). API tests 7/7.
