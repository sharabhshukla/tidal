"""Settings, read from environment variables (prefix MIRP_API_)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"MIRP_API_{name}", default)


@dataclass(frozen=True)
class Settings:
    work_dir: Path  # one sub-folder per job: inputs, schedule, trace, route pool, log
    python: str  # interpreter that runs `python -m mirp_alns.solve` (needs cuOpt)
    max_concurrent: int  # solves running at once; 1 per GPU is the tested setting
    default_time_limit: float  # seconds
    min_time_limit: float
    max_time_limit: float
    default_threads: int
    kill_grace: float  # seconds past the time limit before a solve is killed
    max_jobs_kept: int  # finished jobs kept in memory (and on disk) before the oldest are dropped

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            work_dir=Path(_env("WORK_DIR", str(REPO_ROOT / "api_jobs"))),
            python=_env("PYTHON", sys.executable),
            max_concurrent=int(_env("MAX_CONCURRENT", "1")),
            default_time_limit=float(_env("DEFAULT_TIME_LIMIT", "180")),
            min_time_limit=float(_env("MIN_TIME_LIMIT", "20")),
            max_time_limit=float(_env("MAX_TIME_LIMIT", "900")),
            default_threads=int(_env("THREADS", "8")),
            kill_grace=float(_env("KILL_GRACE", "60")),
            max_jobs_kept=int(_env("MAX_JOBS_KEPT", "200")),
        )
