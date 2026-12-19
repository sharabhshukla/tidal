# 011 — parallel sub-MIPs on one GPU, with and without CUDA MPS (branch exp/mps-parallel)

**Question:** can several cuOpt repair sub-MIPs run at once on the GPU (CUDA Multi-Process Service)
and multiply the ALNS step rate?
Setup: RTX 500 Ada laptop (4 GB, compute capability 8.9), 16 CPU threads. MPS ran as a user-level
daemon (`nvidia-cuda-mps-control -d`, pipe and log folders in scratch); clients joined through
`CUDA_MPS_PIPE_DIRECTORY`. Benchmark: `mirp_alns/bench/parallel_submip.py`. It solves the same 12
operator neighbourhoods of f01 from its shuttle start (126,594), 8 s each, with N processes at once
(16/N threads each). Workers wait at a barrier, so only solving is timed.

| N × threads | MPS off: improving / gain per s | MPS on: improving / gain per s | wall |
|---|---|---|---|
| 1 × 16 | 7 of 12 / 8.8 | 8 of 12 / 11.2 | 102 s |
| 2 × 8 | 7 of 12 / **32.0** | 4 of 12 / 22.9 | 52 s |
| 4 × 4 | 0 of 12 / 0 | 1 of 12 / 3.9 | 26–29 s |
| 8 × 2 | 0 of 12 / 0 (3 found no solution) | 0 of 12 / 0 | 17–18 s |
| 1 × 4 (alone) | 3 of 12 / 15.4 | | 100 s |
| 1 × 2 (alone) | 1 of 12 / 3.9 | | 99 s |

**Reading:** 2 concurrent solves keep their quality (about 2–3.5× the gain rate of one). With 4 or
more, each solve is CPU-starved and returns its warm start. The limit is the CPU (branch-and-bound
and simplex threads, about 8 physical cores), not the GPU, so MPS makes no measurable difference
here. Gains per sub-MIP are small from this start, so the rates are noisy; the collapse at N >= 4
was consistent.

**Using it:** `solve.py --parallel N` runs N complete searches (seeds S..S+N-1, threads split) and
keeps the best (a portfolio; no merge logic). Each of the 2 searches made as many steps as a single
run (20–21 in 180 s on f01/f02), so total search work doubled.
- family f01/f02 at 180 s: 127,613 / 84,404 against single 128,048–128,562 / 85,275. No gain:
  both seeds start from the same shuttle plan and the search adds only 0.5–3% after it.
- mirp-cuda 30-day example at 300 s: **76.12M** against single 74.60M (+2.0%), verified with sea
  distances. The seed-1 search won from a worse cuOpt start (68.86M against 71.34M). The gap to
  mirp-cuda CG (80.71M) shrinks from 7.6% to 5.7%.

**Decision:** keep `--parallel` as an option (default 1). It helps where results vary by seed or
keep rising with time (mirp-cuda example, 90-day instances); it doesn't help on the 30-day family.
MPS isn't needed at N = 2. On a Cloud Run L4 the CPU count (not the GPU) bounds N, so 8 vCPU gives
2 searches × 4 threads; the benefit there is unmeasured.
Not done: parallel repair inside one search (disjoint neighbourhoods merged). On the family it is
bounded by the same small 180 → 300 s gain.

## Portfolio with MPS: 4, 6, 8 searches (mirp-cuda example, 300 s, 16 threads split)

| searches × threads | starts found | best profit | improvements per search | GPU peak / mean utilisation |
|---|---|---|---|---|
| 1 × 16 (no MPS) | 1 of 1 | 74.60M | 26 | – |
| **2 × 8** (no MPS) | 2 of 2 | **76.12M** | 18–23 | – |
| 4 × 4 (MPS) | 4 of 4 (66.0–69.8M) | 73.97M | 11–13 | 1.4 GB / 96% |
| 6 × 2 (MPS) | 4 of 6 | 71.27M | 0–1 | 2.6 GB / 95% |
| 8 × 2 (MPS) | 2 of 8 | 70.98M | 1 | 2.8 GB / 89% |

From 4 searches on, the GPU is saturated (about 95% utilisation) as well as the CPU. The cuOpt
whole-model start gets worse with fewer threads, and at 6–8 it often finds no start in its 60 s.
Searches then hardly improve. **2 searches is the maximum that pays on this machine.** A bigger
GPU and more CPU cores (e.g. an 8-vCPU Cloud Run L4 is not that) would be needed for 4+.
