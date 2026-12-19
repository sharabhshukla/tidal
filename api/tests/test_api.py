"""API tests. The solve tests run the real solver (cuOpt on the GPU) on a small dev instance.

    .venv/bin/python -m pytest api/tests -q
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import REPO_ROOT, Settings
from api.main import create_app

INSTANCE = json.loads((REPO_ROOT / "mirp_alns/data/dev/dev01_p2c6_s4_k3.json").read_text())


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import sys

    settings = Settings(work_dir=Path(tmp_path_factory.mktemp("jobs")), python=sys.executable, max_concurrent=1,
                        default_time_limit=20, min_time_limit=15, max_time_limit=120, default_threads=8,
                        kill_grace=60, max_jobs_kept=50)
    with TestClient(create_app(settings)) as c:
        yield c


def wait(client, job_id, timeout=150):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(1)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


@pytest.fixture(scope="module")
def solved(client):
    r = client.post("/jobs", json={"instance": INSTANCE, "time_limit": 20, "seed": 0})
    assert r.status_code == 202, r.text
    job = wait(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    return job


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["max_concurrent"] == 1


def test_solve_job_end_to_end(client, solved):
    result = client.get(f"/jobs/{solved['id']}/result").json()
    assert result["verification"]["feasible"] is True
    assert result["profit"] == pytest.approx(result["verification"]["profit"])
    assert result["profit"] > 0
    assert solved["progress"] and solved["best_profit"] == pytest.approx(solved["progress"][-1][1], rel=1e-6)
    assert {s["ship"] for s in result["schedule"]["ships"]} == {s["name"] for s in INSTANCE["ships"]}
    pool = client.get(f"/jobs/{solved['id']}/route-pool").json()
    assert isinstance(pool, list) and pool


def test_warm_start_from_previous_plan(client, solved):
    prev = client.get(f"/jobs/{solved['id']}/result").json()["schedule"]
    r = client.post("/jobs", json={"instance": INSTANCE, "time_limit": 15, "initial_schedule": prev})
    job = wait(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    # starts from the previous plan: its routes re-decoded, never worse (an equally optimal LP vertex
    # may move cargo in fewer periods, saving operating cost)
    assert job["progress"][0][1] >= solved["best_profit"] - 1e-6 * abs(solved["best_profit"])


def test_verify_endpoint(client, solved):
    sched = client.get(f"/jobs/{solved['id']}/result").json()["schedule"]
    ok = client.post("/verify", json={"instance": INSTANCE, "schedule": sched}).json()
    assert ok["feasible"] is True
    bad = copy.deepcopy(sched)
    for e in bad["ships"]:
        for c in e["calls"]:
            for o in c["operations"]:
                o["quantity"] *= 50  # far beyond capacity and handling limits
    report = client.post("/verify", json={"instance": INSTANCE, "schedule": bad}).json()
    assert report["feasible"] is False and report["errors"]


def test_cancel_running_job(client):
    r = client.post("/jobs", json={"instance": INSTANCE, "time_limit": 60})
    job_id = r.json()["id"]
    time.sleep(3)
    assert client.delete(f"/jobs/{job_id}").json()["status"] == "cancelled"
    assert client.get(f"/jobs/{job_id}/result").status_code == 409
    assert client.delete(f"/jobs/{job_id}").status_code == 409


def test_rejects_bad_requests(client):
    bad = copy.deepcopy(INSTANCE)
    bad["ships"][0]["start_port"] = "NOWHERE"
    r = client.post("/jobs", json={"instance": bad})
    assert r.status_code == 422 and "start_port" in r.text
    r = client.post("/jobs", json={"instance": INSTANCE, "time_limit": 5})
    assert r.status_code == 422 and "time_limit" in r.text
    r = client.post("/jobs", json={"instance": {"name": "x"}})
    assert r.status_code == 422
    assert client.get("/jobs/doesnotexist").status_code == 404


def test_blocking_solve(client):
    r = client.post("/solve", json={"instance": INSTANCE, "time_limit": 15, "seed": 1})
    assert r.status_code == 200, r.text
    assert r.json()["verification"]["feasible"] is True
