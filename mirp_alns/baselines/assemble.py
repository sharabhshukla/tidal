"""Assemble baselines.json and bounds.json from finished baseline runs (run once).

    python -m mirp_alns.baselines.assemble runs/baseline_monolith_dev_300 runs/baseline_monolith_heldout_600

baselines.json : {instance: {"<time_limit>": {"method", "profit", "feasible", "ttb", "wall", "status"}}}
bounds.json    : {instance: {"bound": <profit upper bound>, "source": ...}}

The bound is the dual bound cuOpt reported for the full monolith (a single
cuOpt solve of the original model, hence valid for it); the best one over all
listed runs is kept. Nobody else writes these files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def main(run_dirs: list[str]) -> None:
    baselines, bounds = {}, {}
    for rd in run_dirs:
        rd = Path(rd) if Path(rd).is_absolute() else HERE / rd
        report = json.loads((rd / "report.json").read_text())
        T = str(int(report["summary"]["time_limit"]))
        for row in report["instances"]:
            name = row["instance"]
            info_path = rd / name / "run0" / "solver_info.json"
            info = json.loads(info_path.read_text()) if info_path.exists() else {}
            baselines.setdefault(name, {})[T] = dict(
                method="cuOpt default on monolith", profit=row["profit"], feasible=row["feasible"],
                ttb=row["ttb"], wall=row["wall"], status=info.get("status"), runs=row["profits"])
            b = info.get("bound")
            if b is not None and b == b and abs(b) != float("inf"):
                if name not in bounds or b < bounds[name]["bound"]:
                    bounds[name] = dict(bound=b, source=f"cuOpt monolith dual bound, {T}s run ({rd.name})")
    (HERE / "baselines.json").write_text(json.dumps(baselines, indent=1) + "\n")
    (HERE / "bounds.json").write_text(json.dumps(bounds, indent=1) + "\n")
    print(f"wrote baselines for {len(baselines)} instances, bounds for {len(bounds)}")


if __name__ == "__main__":
    main(sys.argv[1:])
