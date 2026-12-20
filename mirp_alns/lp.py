"""Tiny sparse (MI)LP builder and cuOpt solve calls. Rows are lo <= A x <= hi; the objective is minimised."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

# Decoder LPs: PDLP on the GPU, then crossover to an exact vertex. PDLP alone (tolerance ~1e-4) breaks
# handling limits by ~5e-4 kt, which the verifier rejects.
LP_PARAMS = {"method": 1, "crossover": True}  # cuOpt method 1 = PDLP
LP_TIME_LIMIT = 120.0
LP_WORKERS = 8  # LPs solved at once: small PDLP solves are launch-latency bound and overlap well


class Builder:
    def __init__(self):
        self.lb, self.ub, self.obj, self.vtype, self.rows, self.cols, self.vals, self.rlo, self.rhi = ([] for _ in range(9))

    def var(self, lb: float, ub: float, obj: float = 0.0, integer: bool = False) -> int:
        self.lb.append(lb), self.ub.append(ub), self.obj.append(obj), self.vtype.append("I" if integer else "C")
        return len(self.lb) - 1

    def vars(self, n: int, lb, ub, obj, integer: bool = False) -> np.ndarray:
        start = len(self.lb)
        self.lb.extend(np.broadcast_to(lb, n).tolist()), self.ub.extend(np.broadcast_to(ub, n).tolist())
        self.obj.extend(np.broadcast_to(obj, n).tolist()), self.vtype.extend(["I" if integer else "C"] * n)
        return np.arange(start, start + n)

    def row(self, coefs: list[tuple[int, float]], lo: float, hi: float) -> None:
        r = len(self.rlo)
        for c, v in coefs:
            self.rows.append(r), self.cols.append(c), self.vals.append(v)
        self.rlo.append(lo), self.rhi.append(hi)


@dataclass
class Result:
    status: str
    x: np.ndarray | None
    seconds: float


def solve_cuopt(b: Builder, *, time_limit: float, seed: int, threads: int | None, extra: dict,
                x0: np.ndarray) -> Result:
    """A MIP in cuOpt's opportunistic (non-deterministic) mode, started from x0."""
    return _solve(b, time_limit, threads, {"random_seed": seed, "mip_determinism_mode": 0, **extra}, x0)


def solve_lps(bs: list[Builder], *, threads: int | None) -> list[Result]:
    """Several decoder LPs at once, one cuOpt Solve per thread."""
    with ThreadPoolExecutor(max_workers=min(LP_WORKERS, len(bs))) as ex:
        return list(ex.map(lambda b: _solve(b, LP_TIME_LIMIT, threads, LP_PARAMS, None), bs))


def _solve(b: Builder, time_limit: float, threads: int | None, params: dict, x0) -> Result:
    from cuopt.linear_programming import data_model, solver, solver_settings

    s = solver_settings.SolverSettings()
    s.set_parameter("time_limit", float(time_limit))
    s.set_parameter("log_to_console", False)
    if threads:
        s.set_parameter("num_cpu_threads", int(threads))
    for k, v in params.items():
        s.set_parameter(k, v)
    A = csr_matrix((b.vals, (b.rows, b.cols)), shape=(len(b.rlo), len(b.lb)))
    dm = data_model.DataModel()
    dm.set_csr_constraint_matrix(A.data.astype(np.float64), A.indices.astype(np.int32), A.indptr.astype(np.int32))
    dm.set_constraint_lower_bounds(np.asarray(b.rlo, dtype=np.float64))
    dm.set_constraint_upper_bounds(np.asarray(b.rhi, dtype=np.float64))
    dm.set_objective_coefficients(np.asarray(b.obj, dtype=np.float64))
    dm.set_variable_lower_bounds(np.asarray(b.lb, dtype=np.float64))
    dm.set_variable_upper_bounds(np.asarray(b.ub, dtype=np.float64))
    dm.set_variable_types(np.asarray(b.vtype))
    if x0 is not None:
        dm.set_initial_primal_solution(np.asarray(x0, dtype=np.float64))
    t0 = time.perf_counter()
    sol = solver.Solve(dm, s)
    seconds = time.perf_counter() - t0
    status = str(sol.get_termination_reason())
    x = np.asarray(sol.get_primal_solution(), dtype=float)
    has_x = x.size == len(b.lb) and np.all(np.isfinite(x)) and status not in ("Infeasible", "NoTermination", "Error")
    return Result(status, x if has_x else None, seconds)
