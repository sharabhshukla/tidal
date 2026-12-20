# mirp_alns: the solver

Run from the repo root with the project venv (`uv sync`).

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
     (`solve.py`).
2. **Local search** (`fastls.py`, `warpsim.py`). Each step screens about 10,000 candidate route
   changes on the GPU with NVIDIA Warp, one thread per candidate simulating every day, ship and
   tank with a greedy quantity rule (~0.25 s). Candidates are every one-ship move of the plan
   (remove, truncate, insert a visit or a round trip, change a port, stay longer or shorter, delay,
   activate an idle ship) plus pairs of the best ones on different ships. The 24 best-ranked are
   decoded exactly, 8 LPs at a time, and the best improving one is taken. It runs on every new
   current plan until no ranked move improves.
3. **ALNS** (`alns.py`), to leave local optima. Destroy operators (`destroy.py`: random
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
| `fastls.py` | local search: screen moves on the GPU, confirm the best with the exact LP |
| `warpsim.py` | the GPU screen: route moves and their greedy inventory simulation (NVIDIA Warp) |
| `alns.py`, `destroy.py` | ALNS loop; destroy operators and the lost-sales statistics they rank by (the repair is in `submip.py`) |
| `submip.py` | time-restricted repair sub-MIP and plan stitching |
| `monolith.py`, `lp.py` | the arc-flow model (used by the exact LP, the sub-MIP and the fallback start); sparse builder and cuOpt calls |
| `decoder.py` | exact LP: quantities, rates and inventories for fixed routes; several plans at once; plans from a schedule |
| `network.py` | time-space networks, sailing restriction, routes as arc paths |
| `verify.py` | independent feasibility checker and profit; imports nothing from the solver |
| `verify_sea.py` | `verify.py`'s rules with an instance's own `distance_nm` matrix (sea routes) |

Instances may carry an explicit `distance_nm` matrix (`{from: {to: nm}}`), which replaces Euclidean
distances. Check them with `python -m mirp_alns.verify_sea`; `verify.py` only knows Euclidean distances.

Benchmark instances are in `instances/` at the repo root.
