# tidal REST API and RunPod worker

FastAPI service around `mirp_alns.solve`. The solver produces a near-optimal schedule for a
multi-product maritime inventory routing instance within a time limit. The pipeline is:

1. a full-horizon producer-to-consumer shuttle start;
2. a local search that screens ~10,000 route changes per step on the GPU (NVIDIA Warp) and confirms
   the best with the exact LP;
3. ALNS with time-restricted cuOpt sub-MIPs, to leave local optima;
4. an exact LP for the quantities (cuOpt PDLP + crossover).

Every schedule the API returns has passed the frozen verifier (`mirp_alns/verify.py`).

## Run

Run from the repo root, using the project venv (Python 3.14, cuOpt with CUDA 13, an NVIDIA GPU):

```bash
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Interactive docs are at `http://localhost:8000/docs`.

## Endpoints

| method | path | what |
|---|---|---|
| GET | `/health` | liveness, queued and running job counts, time limit bounds |
| POST | `/jobs` | submit a solve; returns `202` and the job (`id`, `status`, ...) |
| GET | `/jobs` | list jobs, newest first (`?status_filter=running&limit=50`) |
| GET | `/jobs/{id}` | status, `best_profit` so far, `progress` = `[[seconds, profit], ...]`, `queue_position` |
| GET | `/jobs/{id}/result` | verified schedule, profit and verifier report; `409` until the job has succeeded |
| GET | `/jobs/{id}/route-pool` | ship routes seen during the search |
| DELETE | `/jobs/{id}` | cancel a queued or running job (the solve is killed and its result discarded) |
| POST | `/solve` | submit and wait: the response arrives after the time limit |
| POST | `/verify` | check any schedule against an instance; no solve, CPU only |

Job lifecycle: `queued` → `running` → `succeeded` | `failed` | `cancelled`. A job fails when the
solver crashes, overruns the time limit by the kill grace, or returns a schedule the verifier rejects.

## Request

```json
{
  "instance": { "name": "...", "horizon": 30, "products": ["product_a"], "ports": [...], "ships": [...] },
  "time_limit": 180,
  "seed": 0,
  "threads": 8,
  "initial_schedule": null
}
```

- `instance`: the solver's instance format, the same as the files in `mirp_alns/data/`. The OpenAPI
  schema documents every field. The API checks it before queueing: names must be unique, products
  must be known, and start ports and periods must be valid.
- `time_limit`: in seconds. The default is 180. The API enforces the configured `[min, max]` bounds.
- `initial_schedule`: an optional warm start, such as yesterday's plan. Its routes become the
  starting plan, so a rolling re-plan starts from a good solution instead of from scratch.

## Example

```bash
curl -s -X POST localhost:8000/jobs -H 'content-type: application/json' \
     -d "{\"instance\": $(cat mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json), \"time_limit\": 180}"
# -> {"id": "df73fbdd5c6b", "status": "queued", ...}
curl -s localhost:8000/jobs/df73fbdd5c6b          # poll: status, best_profit, progress
curl -s localhost:8000/jobs/df73fbdd5c6b/result   # schedule + verification once succeeded
```

## How long to give it

These are single-run results on an RTX 500 Ada laptop GPU (4 GB):

| size | 60 s | 180 s | 300 s |
|---|---|---|---|
| 30 days, 45 ships, 45 ports (g01) | 84,371 | 89,677 | 89,827 |
| 30 days, 55 ships, 55 ports (g02) | 192,280 | 192,330 | 192,330 |
| mirp-cuda 30-day example (25 ships, 15 ports, sea routes) | not measured¹ | 79.30M | 79.33M |

¹ The start search gets 20% of the time limit (at most 60 s); in the 300 s run the first plan came
at 63 s. A 60 s limit leaves the start 12 s, which may not be enough on this instance.

A feasible plan exists within about 5–10 s on the family instances (about 60 s on the mirp-cuda
example, where cuOpt must find the start), and 180 s gets within 0.2% of the 300 s result. Default
cuOpt on the full MIP finds no solution at these sizes.

## Configuration

Set these as environment variables.

| variable | default | meaning |
|---|---|---|
| `MIRP_API_WORK_DIR` | `./api_jobs` | one folder per job: inputs, schedule, trace, route pool, solver log |
| `MIRP_API_MAX_CONCURRENT` | `1` | solves at once; keep 1 per GPU (cuOpt uses the whole GPU) |
| `MIRP_API_DEFAULT_TIME_LIMIT` | `180` | seconds |
| `MIRP_API_MIN_TIME_LIMIT` / `MIRP_API_MAX_TIME_LIMIT` | `20` / `900` | allowed range |
| `MIRP_API_THREADS` | `8` | CPU threads per solve |
| `MIRP_API_KILL_GRACE` | `60` | seconds past the time limit before a solve is killed |
| `MIRP_API_MAX_JOBS_KEPT` | `200` | finished jobs kept; the oldest are deleted, including their folders |
| `MIRP_API_PYTHON` | the server's Python | interpreter used for `python -m mirp_alns.solve` |

## Docker and Google Cloud Run (GPU)

```bash
# local, with Podman (NVIDIA CDI: `nvidia-ctk cdi generate` once) - Docker works the same with --gpus all
podman build -t mirp-api .
podman run --rm --device nvidia.com/gpu=all -p 8080:8080 mirp-api

# Cloud Run: Cloud Build builds the image on Google's side, so no local Docker is needed
PROJECT_ID=my-project REGION=us-central1 deploy/cloud_run.sh
```

Local Podman pitfalls seen on this machine:

- **Stale GPU config.** If `podman run` fails with `cannot stat .../libEGL_nvidia.so.<old version>`,
  the NVIDIA driver was updated after the CDI spec was generated. Regenerate it with
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`. Without root, generate it into any
  folder and add `podman --cdi-spec-dir <folder> run ...`.
- **Empty replies from `localhost`.** Use `http://127.0.0.1:8080`: `localhost` may resolve to IPv6
  `::1`, which rootless port mapping doesn't forward.

## RunPod serverless

`api/runpod_handler.py` runs the same job runner as a RunPod queue worker: a job's `input` is a
`POST /solve` request body and its `output` is the verified result (or `{"error": ...}`).
`deploy/runpod.sh` creates the template and an endpoint on an RTX 2000 Ada that scales to zero.

```bash
deploy/runpod.sh
runpodctl serverless run <endpoint-id> --input '{"instance": {...}, "time_limit": 180}'
python -m api.runpod_handler --test_input '{"input": {"instance": {...}, "time_limit": 30}}'  # locally
```

To push an image built locally instead of using Cloud Build:
`gcloud auth configure-docker REGION-docker.pkg.dev`, then
`podman push mirp-api REGION-docker.pkg.dev/PROJECT/REPO/mirp-solver:TAG`, then
`gcloud run deploy` with `--image` set to that tag and the flags from `deploy/cloud_run.sh`.

**Image.** The base is `nvidia/cuda:13.5.1-base-ubuntu24.04`. On top of it the build installs
Python 3.14 and the dependencies locked in `uv.lock` (cuOpt for CUDA 13), then copies only
`mirp_alns/` and `api/`. The container runs as a non-root user and listens on `$PORT` (8080).

**CUDA driver.** Cloud Run mounts the NVIDIA driver; the L4 runs driver 580, which is CUDA 13.0.
cuOpt's wheels use the CUDA 13.5 runtime, so the image carries NVIDIA's forward-compatibility
libraries. `docker/entrypoint.sh` turns them on only when the host driver is older than the
runtime: they must stay off on newer drivers. To force a choice, set `MIRP_CUDA_COMPAT=on` or `off`.

**Cloud Run settings used by `deploy/cloud_run.sh`, and why:**

| flag | why |
|---|---|
| `--gpu 1 --gpu-type nvidia-l4` | one L4 (24 GB); Cloud Run requires at least 4 CPU and 16 GiB with it |
| `--cpu 8 --memory 32Gi` | 8 cuOpt threads; the ship networks of a 50-ship instance need a few GB |
| `--no-cpu-throttling` | `POST /jobs` returns at once and the solve continues in the background; it needs CPU between requests |
| `--max-instances 1` | jobs live in one process's memory, so a second instance would answer 404 for them |
| `--concurrency 20` | status polls run in parallel; solves queue one per GPU anyway |
| `--timeout 3600` | lets the blocking `POST /solve` wait for long time limits |
| `--no-allow-unauthenticated` | callers need an identity token (`gcloud auth print-identity-token`) |
| `--min-instances 0` | scales to zero when idle. Set `MIN_INSTANCES=1` to avoid cold starts, but an idle GPU instance is billed |

**Caveats on Cloud Run:**

- **Cold starts.** A cold start pulls a multi-GB image and loads CUDA, which takes tens of seconds
  to minutes. The first solve after a cold start also pays cuOpt's initialisation and the compilation of
  the Warp kernel (a few seconds each).
- **Scale to zero can lose jobs.** With `min-instances 0`, an instance whose only activity is a
  background job can be shut down after the idle period, and the job is lost. Keep polling
  `GET /jobs/{id}` while it runs, use `POST /solve`, or set `MIN_INSTANCES=1`.
- **Results don't persist.** `/tmp` is in-memory, so results vanish when the instance stops. Fetch
  each result when its job finishes. For durable results, have the client store them, or mount a
  Cloud Storage volume as `MIRP_API_WORK_DIR`.
- **One GPU.** One instance means one GPU, so throughput is one solve at a time. To scale out,
  move the job store to a shared queue (for example Pub/Sub or Redis), run Cloud Run worker
  instances that each take jobs, and keep an API front end.

## Design notes

- Each solve runs as a subprocess (`python -m mirp_alns.solve`). This has three benefits:
  - cuOpt's GPU memory is released when the job ends;
  - cancelling a job means killing its process group;
  - the API runs exactly the command that was benchmarked.
- The solver rewrites `trace.json` atomically after every improvement. `/jobs/{id}` reads it, so
  progress is visible while the job runs.
- Jobs are held in memory. A restart forgets them, though their folders stay on disk. For several
  servers or GPUs, put a shared queue in front (for example Redis with one worker per GPU) and keep
  this service as the worker.
- There is no authentication. Put the service behind your gateway.

## Tests

```bash
.venv/bin/python -m pytest api/tests -q
```

The tests run real solves on a small dev instance, so they need the GPU (about 35 s).
