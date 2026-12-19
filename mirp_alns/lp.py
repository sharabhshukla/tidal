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
    from cuopt.linear_programming import solver
    from cuopt.linear_programming.internals import GetSolutionCallback

    dm = _data_model(b, x0, y0)
    is_mip = "I" in b.vtype
    s = _settings(is_mip, time_limit=time_limit, seed=seed, threads=threads, deterministic=deterministic,
                  work_limit=work_limit, log=log, mip_gap=mip_gap, extra=extra, method=method)

    incumbents: list = []
    t0 = time.perf_counter()
    if is_mip and callback:
        class _CB(GetSolutionCallback):
            def get_solution(self, solution, solution_cost, solution_bound, user_data):
                incumbents.append((time.perf_counter() - t0, float(solution_cost[0]), float(solution_bound[0])))

        s.set_mip_callback(_CB(), None)
    sol = solver.Solve(dm, s)
    return _result(b, sol, time.perf_counter() - t0, is_mip, want_duals, incumbents)


def solve_lps(bs: list[Builder], *, time_limit: float, method: int | None = None, extra: dict | None = None,
              threads: int | None = None, want_duals: bool = False, workers: int = 8) -> list[Result]:
    """Several LPs at once: one cuOpt Solve per thread, so small latency-bound PDLP solves overlap
    on the GPU (cuOpt releases the GIL while solving)."""
    from concurrent.futures import ThreadPoolExecutor

    from cuopt.linear_programming import solver

    def one(b):
        dm = _data_model(b, None, None)
        s = _settings(False, time_limit=time_limit, threads=threads, method=method, extra=extra)
        t0 = time.perf_counter()
        sol = solver.Solve(dm, s)
        return _result(b, sol, time.perf_counter() - t0, False, want_duals, [])

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(bs)))) as ex:
        return list(ex.map(one, bs))


def _data_model(b: Builder, x0, y0):
    from cuopt.linear_programming import data_model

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
    return dm


def _settings(is_mip: bool, *, time_limit: float, seed: int = 0, threads: int | None = None,
              deterministic: bool = True, work_limit: float | None = None, log: bool = False,
              mip_gap: float | None = None, extra: dict | None = None, method: int | None = None):
    from cuopt.linear_programming import solver_settings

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
    return s


def _result(b: Builder, sol, seconds: float, is_mip: bool, want_duals: bool, incumbents: list) -> Result:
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


def solve_lp_blocks(bs: list[Builder], *, time_limit: float, method: int | None = None,
                    extra: dict | None = None, threads: int | None = None, log: bool = False) -> list[Result]:
    """Several LPs as ONE block-diagonal LP (objectives summed): the blocks share no variables, so
    the stacked optimum is every block's optimum, and PDLP does one large SpMV per iteration
    instead of many small latency-bound ones. One status for all blocks: if any block is
    infeasible, every block comes back without a solution. Duals are not returned."""
    import scipy.sparse as sp
    from cuopt.linear_programming import data_model, solver

    A = sp.block_diag([b.matrix() for b in bs], format="csr")
    cat = lambda name: np.concatenate([np.asarray(getattr(b, name), dtype=np.float64) for b in bs])
    dm = data_model.DataModel()
    dm.set_csr_constraint_matrix(A.data.astype(np.float64), A.indices.astype(np.int32), A.indptr.astype(np.int32))
    dm.set_constraint_lower_bounds(cat("rlo"))
    dm.set_constraint_upper_bounds(cat("rhi"))
    dm.set_objective_coefficients(cat("obj"))
    dm.set_variable_lower_bounds(cat("lb"))
    dm.set_variable_upper_bounds(cat("ub"))
    dm.set_variable_types(np.array(["C"] * A.shape[1]))
    s = _settings(False, time_limit=time_limit, threads=threads, method=method, extra=extra, log=log)
    t0 = time.perf_counter()
    sol = solver.Solve(dm, s)
    seconds = time.perf_counter() - t0
    status = str(sol.get_termination_reason())
    x = np.asarray(sol.get_primal_solution(), dtype=float)
    ok = x.size == A.shape[1] and np.all(np.isfinite(x)) and "Optimal" in status
    out, o = [], 0
    for b in bs:
        xb = x[o:o + b.n_vars] if ok else None
        obj = float(np.asarray(b.obj) @ xb) if ok else float("nan")
        out.append(Result(status, xb, obj, float("nan"), seconds))
        o += b.n_vars
    return out
