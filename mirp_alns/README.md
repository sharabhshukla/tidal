# MIRP ALNS on cuOpt: solver and harness

All commands run from the repo root with the project venv (`.venv`, Python 3.14,
cuOpt 26.10.1 / CUDA 13).

```bash
.venv/bin/python -m mirp_alns.generate                       # (re)build data/{dev,heldout,stress}
.venv/bin/python mirp_alns/verify.py <instance.json> <schedule.json>
.venv/bin/python -m mirp_alns.evaluate --set dev --time-limit 300 --seed 0 --reruns 3 --tag exp001
.venv/bin/python -m mirp_alns.tests.test_verify <instance.json> <feasible schedule.json>
```

## Problem (as modelled)

* Ports are producers or consumers, with a tank per product handled (up to 6 products).
  Tank min/max are hard, as is the initial inventory.
* Producers sell to us at **$50/kt**. Production is flexible: 0 to 10–20 kt/day per product.
  Consumers buy at **$100/kt**. Sales are a decision in [0, 0.3–1.0] kt/day per product,
  and unmet demand is lost revenue.
* Ships have one capacity shared by all products (15/25/40 kt classes). They may load or
  discharge several products in one period, up to a handling limit (10/15/20 kt per period).
* **Free routing**: any port sequence, with no voyage rule. Quantities are continuous
  (no 0.25 grid). Both choices were confirmed by you.
* Visits last 1–3 periods, travel time is ceil(distance / (speed·24)), and the time step is 1 day.
* Profit = sales − purchases − sailing ($/nm × nm) − port fee per arrival − operating cost
  per loading/discharging period − charter ($/day × horizon for every ship that leaves idle).
* Geography is regional: 600×400 nm, or 800×500 for some instances. At the prompt's
  $50/kt margin, the global searoute distances used in mirp-cuda would make every voyage a loss.

## Files

| file | role | status |
|---|---|---|
| `instance.py` | JSON loader, distances, travel times, costs | shared by the solvers |
| `generate.py` | deterministic instance generator (seeded) | data source |
| `network.py` | per-ship time-space network, stay nodes (p,t,k) as in the PDF §1 | shared |
| `monolith.py` | compact arc-flow MILP (PDF Corollary 1, multi-product); reused later as the repair sub-MIP via `arc_mask` | shared |
| `lp.py` | sparse builder + cuOpt wrapper (MIP: seed, determinism mode, incumbent callback; LPs: method, several at once) | shared |
| `verify.py` | **FROZEN** independent checker; imports nothing from the solver | frozen after approval |
| `evaluate.py` | **FROZEN** harness: runs, verifies, checks reruns, prints dashboard | frozen after approval |
| `baselines/monolith_cuopt.py` | baseline: default cuOpt on the monolith, same CLI as `solve.py` | frozen |
| `baselines/assemble.py` | writes `baselines.json` and `bounds.json` from the baseline runs | run once |
| `baselines.json`, `bounds.json` | **FROZEN** once written | |
| `tests/test_verify.py` | tamper tests: 14 different violations are all rejected | |

### Solver CLI contract (what `evaluate.py` calls)

```
python -m <module> <instance.json> --time-limit T --seed S --threads N --out schedule.json --trace trace.json
```

`trace.json` = `[[elapsed_s, profit], ...]` per incumbent. It is used only for time to best.

### Scoring

* Fitness = mean verified profit over the set.
* It is −inf if any instance is infeasible, has no output, or runs over time,
  or if the reruns with the same seed differ.
* Over time means wall clock > T + 30 s. That margin covers process start, CUDA init
  and output writing; the run is killed at T + 120 s.
* Determinism is checked by hashing the whole schedule, with floats rounded to 1e-6.
* Also reported: improvement over the baseline at the same time limit, gap to
  `bounds.json`, time to best, and wall time.

### Bounds

There is no CG bound, as you asked. `bounds.json` holds the best dual bound cuOpt reports
for the full monolith. It is valid because it comes from a single cuOpt solve of the
original model. The compact LP relaxation is weak, so these gaps are large (about 180%
on dev01 after 60 s). Treat them as context only; improvement over the baseline is the
informative metric.

## Solver

```
python -m mirp_alns.solve <instance.json> --time-limit T [--seed S] [--threads N]
       [--out schedule.json] [--trace trace.json] [--pool route_pool.json] [--init previous_schedule.json]
```

Pipeline:

1. **Start.** Producer→consumer shuttles over the full horizon, chosen by margin per day against
   remaining demand. The exact LP sets the quantities (`shuttle.py`); a used ship pays charter for
   the whole horizon, so routes must span it. With `--init`, the routes of a previous plan are the
   start instead.
   - If the all-idle plan is infeasible (for example, mandatory production must be lifted), the
     shuttles are planned from an empty plan.
   - If that plan is infeasible too, min-conflicts repairs it on the GPU screen: the one-ship change
     that leaves the least inventory violation, step by step (`fastls.min_conflicts`).
   - If the repair fails, cuOpt solves the whole sparsified model for up to 60 s to find a first plan
     (`init.from_monolith`).
2. **Local search** (`fastls.py`, `warpsim.py`). Each step screens about 10,000 candidate route
   changes on the GPU with NVIDIA Warp, one thread per candidate simulating every day, ship and
   tank with a greedy quantity rule (~0.25 s). Candidates are every one-ship move of the plan
   (remove, truncate, insert a visit or a round trip, change a port, stay longer or shorter, delay,
   activate an idle ship) plus pairs of the best ones on different ships. The 24 best-ranked are
   decoded exactly, 8 LPs at a time, and the best improving one is taken. It runs on every new
   current plan until no ranked move improves.
3. **ALNS** (`alns.py`), to leave local optima. Destroy operators (`operators/destroy.py`: random
   ships, time window, related ships, critical port, product shortfall) choose ships and a time
   window. The repair (`submip.py`) is a cuOpt sub-MIP that models only that window: the past is
   constant, and exact end-of-window intervals keep the fixed future feasible. It is warm-started
   from the current plan. Acceptance uses simulated annealing, adaptive operator weights and
   restarts.
4. **Quantities.** The exact full-plan LP (`decoder.py`, cuOpt PDLP + crossover on the GPU) runs
   after each change while it is cheap (under 1 s). Otherwise each sub-MIP plan is stitched from
   its own quantities, and the best plan is polished by the LP once at the end.

Sailing is restricted to each port's 8 nearest ports plus its 2 nearest producers (`network.py`).
Ship networks are time-space graphs with stay nodes (port, period, k-th period of the visit).

| file | role |
|---|---|
| `solve.py` | CLI, the pipeline above, trace and route pool output (trace rewritten after every improvement) |
| `shuttle.py` | full-horizon shuttle start |
| `init.py` | warm start from a schedule; cuOpt whole-model fallback start |
| `fastls.py` | local search: screen moves on the GPU, confirm the best with the exact LP |
| `warpsim.py` | the GPU screen: route moves and their greedy inventory simulation (NVIDIA Warp) |
| `alns.py`, `operators/` | ALNS loop, destroy operators (the repair is in `submip.py`) |
| `submip.py` | time-restricted repair sub-MIP and plan stitching |
| `decoder.py` | exact LP: quantities, rates and inventories for fixed routes; several plans at once |
| `screen.py` | per-ship contribution, lost sales and shortfall statistics used by the operators |
| `routes.py`, `network.py` | route encoding, network masks, time-space networks |
| `verify_sea.py` | `verify.py`'s rules with an instance's own `distance_nm` matrix (sea routes) |
| `convert_mirp_cuda.py` | converts a mirp-cuda benchmark (`examples/benchmark_*_days.py`) to this format, with searoute distances |

Instances may carry an explicit `distance_nm` matrix (`{from: {to: nm}}`), which replaces Euclidean
distances. Use `verify_sea.py` for them; the frozen `verify.py` only knows Euclidean distances.

Data sets: `data/{dev,heldout,stress}` (frozen), `family/{tune,heldout}` (30 days, 40–60 ships and
ports), `scale/` (60 days, 50 ships, 100 ports; 30 days, 50 ships, 50 ports), and
`examples/25_ships_30_days.json` (the mirp-cuda 30-day global benchmark).
