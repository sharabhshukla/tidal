"""MIRP ALNS solver as a REST API.

    uvicorn api.main:app --host 0.0.0.0 --port 8000      (from the repo root, with the project venv)

Endpoints
  GET    /health                  liveness, queue size
  POST   /jobs                    submit a solve (202), returns the job
  GET    /jobs                    list jobs (newest first)
  GET    /jobs/{id}               status, best profit so far, progress trace
  GET    /jobs/{id}/result        verified schedule (409 until the job succeeded)
  GET    /jobs/{id}/route-pool    routes seen during the search
  DELETE /jobs/{id}               cancel a queued or running job
  POST   /solve                   submit and wait for the result (one blocking call)
  POST   /verify                  check a schedule against an instance (no solve)
Interactive docs: /docs
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse

from api.config import Settings
from api.jobs import FINISHED, JobManager, JobState, check_instance, verification_of
from api.schemas import Health, Job, JobResult, JobStatus, SolveRequest, Verification, VerifyRequest


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.jobs = JobManager(settings)
        yield
        await app.state.jobs.shutdown()

    app = FastAPI(
        title="MIRP ALNS solver",
        version="1.0.0",
        description="Multi-product maritime inventory routing: shuttle start + ALNS with time-restricted "
                    "cuOpt sub-MIPs + exact LP quantities. Every returned schedule is checked by the verifier.",
        lifespan=lifespan,
    )

    def manager() -> JobManager:
        return app.state.jobs

    def get_job(job_id: str) -> JobState:
        job = manager().jobs.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"job {job_id} not found")
        return job

    def submit(req: SolveRequest) -> JobState:
        try:
            return manager().submit(req)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/health", response_model=Health)
    async def health() -> Health:
        queued, running = manager().counts()
        return Health(status="ok", queued=queued, running=running, max_concurrent=settings.max_concurrent,
                      time_limit={"default": settings.default_time_limit, "min": settings.min_time_limit,
                                  "max": settings.max_time_limit})

    @app.post("/jobs", response_model=Job, status_code=status.HTTP_202_ACCEPTED)
    async def create_job(req: SolveRequest) -> Job:
        return manager().view(submit(req))

    @app.get("/jobs", response_model=list[Job])
    async def list_jobs(status_filter: JobStatus | None = None, limit: int = 50) -> list[Job]:
        m = manager()
        ids = [i for i in reversed(m.jobs) if status_filter is None or m.jobs[i].status == status_filter]
        return [m.view(m.jobs[i]) for i in ids[: max(1, min(limit, 500))]]

    @app.get("/jobs/{job_id}", response_model=Job)
    async def read_job(job_id: str) -> Job:
        return manager().view(get_job(job_id))

    @app.get("/jobs/{job_id}/result", response_model=JobResult)
    async def read_result(job_id: str) -> JobResult:
        job = get_job(job_id)
        if job.status != JobStatus.succeeded:
            detail = f"job {job_id} is {job.status.value}" + (f": {job.error}" if job.error else "")
            raise HTTPException(status.HTTP_409_CONFLICT, detail)
        return job.result

    @app.get("/jobs/{job_id}/route-pool", response_class=FileResponse)
    async def read_route_pool(job_id: str) -> FileResponse:
        """Every route the search kept, as a JSON list: [{ship, profit_of_solution, calls}]."""
        job = get_job(job_id)
        path = job.dir / "route_pool.json"
        if not path.exists():
            raise HTTPException(status.HTTP_409_CONFLICT, f"job {job_id} is {job.status.value}: no route pool yet")
        return FileResponse(path, media_type="application/json")

    @app.delete("/jobs/{job_id}", response_model=Job)
    async def cancel_job(job_id: str) -> Job:
        job = get_job(job_id)
        if job.status in FINISHED:
            raise HTTPException(status.HTTP_409_CONFLICT, f"job {job_id} is already {job.status.value}")
        await manager().cancel(job)
        return manager().view(job)

    @app.post("/solve", response_model=JobResult)
    async def solve(req: SolveRequest) -> JobResult:
        """Blocking convenience call: the response arrives after the time limit (plus queueing).
        Clients need an HTTP timeout above the time limit; prefer /jobs for long or queued solves."""
        job = submit(req)
        await asyncio.shield(job.done.wait())
        if job.status != JobStatus.succeeded:
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR,
                                f"job {job.id} {job.status.value}: {job.error}")
        return job.result

    @app.post("/verify", response_model=Verification)
    async def verify_schedule(req: VerifyRequest) -> Verification:
        instance = req.instance.model_dump()
        try:
            check_instance(instance)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return await asyncio.to_thread(verification_of, instance, req.schedule.model_dump())

    return app


app = create_app()
