"""Tiny sparse (MI)LP builder and a cuOpt solve wrapper.

Rows are  lo <= A x <= hi.  The objective is minimised.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class Builder:
    lb: list = field(default_factory=list)
    ub: list = field(default_factory=list)
    obj: list = field(default_factory=list)
    vtype: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    cols: list = field(default_factory=list)
    vals: list = field(default_factory=list)
    rlo: list = field(default_factory=list)
    rhi: list = field(default_factory=list)

    def var(self, lb: float, ub: float, obj: float = 0.0, integer: bool = False) -> int:
        self.lb.append(lb), self.ub.append(ub), self.obj.append(obj), self.vtype.append("I" if integer else "C")
        return len(self.lb) - 1

    def vars(self, n: int, lb, ub, obj, integer: bool = False) -> np.ndarray:
        start = len(self.lb)
        self.lb.extend(np.broadcast_to(lb, n).tolist()), self.ub.extend(np.broadcast_to(ub, n).tolist())
        self.obj.extend(np.broadcast_to(obj, n).tolist()), self.vtype.extend(["I" if integer else "C"] * n)
        return np.arange(start, start + n)

    def row(self, coefs: dict[int, float] | list[tuple[int, float]], lo: float, hi: float) -> int:
        r = len(self.rlo)
        items = coefs.items() if isinstance(coefs, dict) else coefs
        for c, v in items:
            self.rows.append(r), self.cols.append(c), self.vals.append(v)
        self.rlo.append(lo), self.rhi.append(hi)
        return r

    @property
    def n_vars(self) -> int:
        return len(self.lb)

    def matrix(self) -> csr_matrix:
        return csr_matrix((self.vals, (self.rows, self.cols)), shape=(len(self.rlo), len(self.lb)))


@dataclass
class Result:
    status: str
    x: np.ndarray | None
    objective: float
    bound: float
    seconds: float
    incumbents: list = field(default_factory=list)  # (elapsed s, objective, bound)
    duals: np.ndarray | None = None  # LP only, when requested


def solve_cuopt(b: Builder, *, time_limit: float, seed: int = 0, threads: int | None = None,
                deterministic: bool = True, work_limit: float | None = None, log: bool = False,
                mip_gap: float | None = None, extra: dict | None = None, x0: np.ndarray | None = None,
                method: int | None = None, want_duals: bool = False, callback: bool = True,
                y0: np.ndarray | None = None) -> Result:
    """Solve with cuOpt. x0 = MIP start (complete vector); method = LP method
    (0 concurrent, 1 PDLP, 2 dual simplex, 3 barrier)."""
    from cuopt.linear_programming import data_model, solver, solver_settings
    from cuopt.linear_programming.internals import GetSolutionCallback

    A = b.matrix()
    dm = data_model.DataModel()
    dm.set_csr_constraint_matrix(A.data.astype(np.float64), A.indices.astype(np.int32), A.indptr.astype(np.int32))
    dm.set_constraint_lower_bounds(np.asarray(b.rlo, dtype=np.float64))
    dm.set_constraint_upper_bounds(np.asarray(b.rhi, dtype=np.float64))
    dm.set_objective_coefficients(np.asarray(b.obj, dtype=np.float64))
    dm.set_variable_lower_bounds(np.asarray(b.lb, dtype=np.float64))
    dm.set_variable_upper_bounds(np.asarray(b.ub, dtype=np.float64))
    is_mip = "I" in b.vtype
    dm.set_variable_types(np.asarray(b.vtype))
    if x0 is not None:  # MIP start, or LP primal warm start
        dm.set_initial_primal_solution(np.asarray(x0, dtype=np.float64))
    if y0 is not None and not is_mip:  # LP dual warm start
        dm.set_initial_dual_solution(np.asarray(y0, dtype=np.float64))

    s = solver_settings.SolverSettings()
    s.set_parameter("time_limit", float(time_limit))
    s.set_parameter("log_to_console", bool(log))
    if threads:
        s.set_parameter("num_cpu_threads", int(threads))
    if is_mip:
        s.set_parameter("random_seed", int(seed))
        s.set_parameter("mip_determinism_mode", 1 if deterministic else 0)
        if work_limit is not None:
            s.set_parameter("work_limit", float(work_limit))
        if mip_gap is not None:
            s.set_parameter("mip_relative_gap", float(mip_gap))
    if method is not None and not is_mip:
        s.set_parameter("method", int(method))
    for k, v in (extra or {}).items():
        s.set_parameter(k, v)

    incumbents: list = []
    t0 = time.perf_counter()
    if is_mip and callback:
        class _CB(GetSolutionCallback):
            def get_solution(self, solution, solution_cost, solution_bound, user_data):
                incumbents.append((time.perf_counter() - t0, float(solution_cost[0]), float(solution_bound[0])))

        s.set_mip_callback(_CB(), None)
    sol = solver.Solve(dm, s)
    seconds = time.perf_counter() - t0
    status = str(sol.get_termination_reason())
    x = np.asarray(sol.get_primal_solution(), dtype=float)
    obj = float(sol.get_primal_objective())
    bound = float("nan")
    try:
        if is_mip:
            bound = float(sol.get_milp_stats()["solution_bound"])
        else:
            bound = float(sol.get_dual_objective())
    except Exception:
        pass
    duals = None
    if want_duals and not is_mip:
        try:
            duals = np.asarray(sol.get_dual_solution(), dtype=float)
        except Exception:
            duals = None
    has_x = x.size == b.n_vars and np.all(np.isfinite(x)) and status not in ("Infeasible", "NoTermination", "Error")
    return Result(status, x if has_x else None, obj, bound, seconds, incumbents, duals)
