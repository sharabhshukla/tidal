# Research loop summary (Phase 3)

Fitness = mean over dev instances of mean verified profit over 2 reruns, T = 120 s.
Default cuOpt monolith at 120 s: 18,501 (at 300 s: 27,352).

| exp | change | fitness | vs baseline | verdict |
|---|---|---|---|---|
| 001 | scaffold (8 s sub-MIP, 6 s/ship init) | 21,144.5 | +39.4% | bug: MIP starts rejected on 3 runs |
| 002 | clip MIP start to bounds | **27,095.7** | +59.3% | fix; best |
| 003 | 2.5 s sub-MIP **and** 2.5 s/ship init | 24,810.2 | +45.6% | worse: init collapses |
| 004 | 2.5 s sub-MIP, 6 s/ship init | 26,853.4 | +56.3% | = 002 within noise |

| 005 | scaling fixes (presolve off, route-end windows, k=8 sparsity, time-restricted sub-MIP) | **27,842.7** | +63.9% | = 002 on dev; makes 90-day instances work |

| 006 | full-horizon shuttle start (stress only) | stress 321,211 | idle was 136,278 | ALNS stuck: false Infeasible |
| 007 | 1e-6 slack on end-of-window intervals + lean shuttle | 26,862.2 | +59.7% | = 005 within noise; stress 338,161 |

Validation candidate: 005 (user chose 1 candidate x 5 seeds).
| 008 | sub-MIPs skip untouched ships; stitching when full LP is slow | family f01 92,028 @300 s | +7.8% vs 007 | |
| 009 | shuttle start always | dev 31,681 (1 run) | +72% vs 120 s baseline | family +62% @300 s vs 008 |
| 010 | mirp-cuda 30-day example: distance matrix, empty-plan shuttle, cuOpt fallback start | 74.60M @300 s | CG 80.71M @228 s | start-only changes |
| 011 | parallel sub-MIPs / MPS; `--parallel N` portfolio | mirp-cuda 76.12M @300 s (2 seeds) | +2.0% vs single | N=2 sweet spot; MPS no measurable gain; family no gain |
| 012 | decoder LP on GPU: PDLP + crossover | family 147,207 @300 s | +0.4% vs dual simplex | stress LP 2.1x faster, +12.1k |
| 013 | stall stop via chunked sub-MIPs | f01 gain/s 6.1 vs 39.5 | rejected | cuOpt has no stall stop; improvements arrive at 3-7 s |
| 014 | Warp-screened local search + concurrent exact LPs | family 165,251 @300 s; mirp-cuda 78.75M | +12.3% family, +5.6% mirp-cuda; held-out +9-22% | stacked PDLP 3-7x but crossover not block-wise |
| 015 | 10k replicas (pairs) + diverse decode list; operators relocate/exchange/two_opt/reshuttle (off) | mirp-cuda mean of 3 seeds 78.90M @300 s | +0.6% vs 10k only; operators -0.3% | starts vary 70.0-74.8M |

Code that only these experiments used (benchmark scripts in `mirp_alns/bench/`, the `--parallel`
portfolio, the block-diagonal LP ranker, the `warpmoves.py` operators) was removed when
`exp/warp-alns` became `main`; it is in git history at commit 8089d30.
