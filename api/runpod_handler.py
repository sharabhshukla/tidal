"""RunPod serverless worker: one job = one solve, same request and result as POST /solve.

Job input is a SolveRequest ({"instance": ..., "time_limit": ..., "seed": ..., "initial_schedule": ...});
the output is the verified JobResult, or {"error": ...}.

    python -m api.runpod_handler                       # serverless worker (in the container)
    python -m api.runpod_handler --test_input '{...}'  # one local job
"""

from __future__ import annotations

import runpod
from pydantic import ValidationError

from api.config import Settings
from api.jobs import JobManager
from api.schemas import JobStatus, SolveRequest

_manager: JobManager | None = None


async def handler(job: dict) -> dict:
    global _manager
    if _manager is None:  # created inside the worker's event loop
        _manager = JobManager(Settings.from_env())
    try:
        state = _manager.submit(SolveRequest.model_validate(job["input"]))
    except (ValidationError, ValueError) as exc:
        return {"error": str(exc)}
    await state.done.wait()
    if state.status != JobStatus.succeeded:
        return {"error": state.error or state.status.value}
    return state.result.model_dump(mode="json")


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
