"""Job manager: a FIFO queue of solves, each run as `python -m mirp_alns.solve` in a subprocess.

A subprocess per solve isolates cuOpt's GPU memory, makes cancellation a kill, and runs exactly
the command that was benchmarked. `max_concurrent` solves run at once (1 per GPU by default).
Every result is checked by the frozen verifier before it is reported as succeeded.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from mirp_alns.instance import instance_from_dict
from mirp_alns.verify import verify

from api.config import REPO_ROOT, Settings
from api.schemas import Job, JobResult, JobStatus, Schedule, SolveRequest, Verification

FINISHED = (JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def verification_of(instance: dict, schedule: dict) -> Verification:
    rep = verify(instance, schedule)
    details = {k: rep[k] for k in ("revenue", "costs", "ships_used", "n_errors", "profit_unchecked") if k in rep}
    return Verification(feasible=bool(rep["feasible"]), profit=rep.get("profit"), errors=list(rep.get("errors", [])),
                        details=details)


def check_instance(instance: dict) -> None:
    """Raise ValueError if the solver cannot load the instance (names, products, start ports...)."""
    try:
        inst = instance_from_dict(instance)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"instance cannot be loaded: {exc!r}") from exc
    products = set(inst.products)
    ports = {p.name for p in inst.ports}
    if len(ports) != len(inst.ports):
        raise ValueError("port names must be unique")
    if len({s.name for s in inst.ships}) != len(inst.ships):
        raise ValueError("ship names must be unique")
    for p in inst.ports:
        if p.min_stay > p.max_stay:
            raise ValueError(f"port {p.name}: min_stay > max_stay")
        unknown = set(p.tanks) - products
        if unknown:
            raise ValueError(f"port {p.name}: unknown products {sorted(unknown)}")
    for s in inst.ships:
        if s.start_port not in ports:
            raise ValueError(f"ship {s.name}: unknown start_port {s.start_port}")
        if not 1 <= s.start_period <= inst.horizon:
            raise ValueError(f"ship {s.name}: start_period outside 1..{inst.horizon}")


@dataclass
class JobState:
    id: str
    instance: dict
    instance_name: str
    time_limit: float
    seed: int
    threads: int
    has_init: bool
    dir: Path
    status: JobStatus = JobStatus.queued
    created_at: datetime = field(default_factory=_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    started_mono: float | None = None
    error: str | None = None
    result: JobResult | None = None
    process: asyncio.subprocess.Process | None = None
    task: asyncio.Task | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)

    def progress(self) -> list[tuple[float, float]]:
        path = self.dir / "trace.json"
        try:
            return [(float(t), float(p)) for t, p in json.loads(path.read_text())]
        except (OSError, ValueError):
            return []


class JobManager:
    def __init__(self, settings: Settings):
        self.s = settings
        self.jobs: dict[str, JobState] = {}
        self.order: list[str] = []  # submission order, for queue positions and pruning
        self.slots = asyncio.Semaphore(settings.max_concurrent)
        settings.work_dir.mkdir(parents=True, exist_ok=True)

    # ---- queries ---------------------------------------------------------------------
    def counts(self) -> tuple[int, int]:
        queued = sum(1 for j in self.jobs.values() if j.status == JobStatus.queued)
        running = sum(1 for j in self.jobs.values() if j.status == JobStatus.running)
        return queued, running

    def view(self, job: JobState) -> Job:
        progress = job.progress()
        position = None
        if job.status == JobStatus.queued:
            queued = [i for i in self.order if self.jobs[i].status == JobStatus.queued]
            position = queued.index(job.id)
        elapsed = None
        if job.started_mono is not None:
            end = job.finished_at.timestamp() - job.started_at.timestamp() if job.finished_at else None
            elapsed = end if end is not None else time.monotonic() - job.started_mono
        best = job.result.profit if job.result else (progress[-1][1] if progress else None)
        return Job(id=job.id, status=job.status, instance_name=job.instance_name, time_limit=job.time_limit,
                   seed=job.seed, created_at=job.created_at, started_at=job.started_at,
                   finished_at=job.finished_at, queue_position=position, elapsed=elapsed, best_profit=best,
                   progress=progress, error=job.error)

    # ---- commands --------------------------------------------------------------------
    def submit(self, req: SolveRequest) -> JobState:
        s = self.s
        time_limit = s.default_time_limit if req.time_limit is None else req.time_limit
        if not s.min_time_limit <= time_limit <= s.max_time_limit:
            raise ValueError(f"time_limit must be within [{s.min_time_limit:g}, {s.max_time_limit:g}] s")
        instance = req.instance.model_dump()
        check_instance(instance)
        job_id = uuid.uuid4().hex[:12]
        jdir = s.work_dir / job_id
        jdir.mkdir(parents=True)
        (jdir / "instance.json").write_text(json.dumps(instance))
        if req.initial_schedule is not None:
            (jdir / "init.json").write_text(req.initial_schedule.model_dump_json())
        job = JobState(id=job_id, instance=instance, instance_name=req.instance.name, time_limit=time_limit,
                       seed=req.seed, threads=req.threads or s.default_threads,
                       has_init=req.initial_schedule is not None, dir=jdir)
        self.jobs[job_id] = job
        self.order.append(job_id)
        job.task = asyncio.create_task(self._run(job))
        self._prune()
        return job

    async def cancel(self, job: JobState) -> None:
        if job.status in FINISHED:
            return
        if job.process is not None and job.process.returncode is None:
            self._kill(job.process)
        if job.task is not None:
            job.task.cancel()
        self._finish(job, JobStatus.cancelled, "cancelled by request")

    async def shutdown(self) -> None:
        for job in list(self.jobs.values()):
            await self.cancel(job)

    # ---- internals -------------------------------------------------------------------
    async def _run(self, job: JobState) -> None:
        try:
            async with self.slots:
                if job.status != JobStatus.queued:
                    return
                await self._solve(job)
        except asyncio.CancelledError:
            if job.process is not None and job.process.returncode is None:
                self._kill(job.process)
        except Exception as exc:  # the job fails, the server keeps running
            self._finish(job, JobStatus.failed, f"internal error: {exc!r}")

    async def _solve(self, job: JobState) -> None:
        cmd = [self.s.python, "-m", "mirp_alns.solve", str(job.dir / "instance.json"),
               "--time-limit", f"{job.time_limit:g}", "--seed", str(job.seed), "--threads", str(job.threads),
               "--out", str(job.dir / "schedule.json"), "--trace", str(job.dir / "trace.json"),
               "--pool", str(job.dir / "route_pool.json")]
        if job.has_init:
            cmd += ["--init", str(job.dir / "init.json")]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")]))}
        job.status, job.started_at, job.started_mono = JobStatus.running, _now(), time.monotonic()
        with open(job.dir / "solver.log", "wb") as log:
            job.process = await asyncio.create_subprocess_exec(
                *cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=asyncio.subprocess.STDOUT,
                start_new_session=True)
            try:
                await asyncio.wait_for(job.process.wait(), timeout=job.time_limit + self.s.kill_grace)
            except asyncio.TimeoutError:
                self._kill(job.process)
                await job.process.wait()
                self._finish(job, JobStatus.failed, f"solver exceeded the time limit by {self.s.kill_grace:g}s and was killed")
                return
        code = job.process.returncode
        sched_path = job.dir / "schedule.json"
        if code != 0 or not sched_path.exists():
            tail = (job.dir / "solver.log").read_text(errors="replace")[-1500:]
            self._finish(job, JobStatus.failed, f"solver exited with code {code}: {tail}")
            return
        schedule = json.loads(sched_path.read_text())
        ver = await asyncio.to_thread(verification_of, job.instance, schedule)
        if not ver.feasible:
            self._finish(job, JobStatus.failed, "solver returned an infeasible schedule: " + "; ".join(ver.errors[:5]))
            return
        job.result = JobResult(job=self.view(job), profit=float(ver.profit), schedule=Schedule(**schedule),
                               verification=ver)
        self._finish(job, JobStatus.succeeded, None)

    def _finish(self, job: JobState, status: JobStatus, error: str | None) -> None:
        if job.status in FINISHED:
            return
        job.status, job.error, job.finished_at = status, error, _now()
        if job.result is not None:
            job.result.job = self.view(job)
        job.done.set()

    @staticmethod
    def _kill(proc: asyncio.subprocess.Process) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the solver and anything it started
        except ProcessLookupError:
            pass

    def _prune(self) -> None:
        finished = [i for i in self.order if self.jobs[i].status in FINISHED]
        for job_id in finished[: max(0, len(finished) - self.s.max_jobs_kept)]:
            job = self.jobs.pop(job_id)
            self.order.remove(job_id)
            shutil.rmtree(job.dir, ignore_errors=True)
