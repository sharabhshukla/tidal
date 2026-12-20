# Tidal

**GPU-accelerated fleet and inventory planning for maritime shipping.**

[![ci](https://github.com/sharabhshukla/tidal/actions/workflows/ci.yml/badge.svg)](https://github.com/sharabhshukla/tidal/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)
![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900.svg)
![Google Cloud Run](https://img.shields.io/badge/deploy-Cloud%20Run%20GPU-4285F4.svg)

A shipping operator that serves a network of production and consumption ports has to decide, every
day, which vessel calls at which port, when, and how much of each product it loads or discharges.
Every port must stay supplied without its storage overflowing or running dry, and every voyage,
port call and charter adds cost.

Tidal plans this for the whole fleet over a planning horizon. Given ports, products and vessels, it
returns a voyage schedule for each vessel, with port calls and cargo quantities, that maximises
profit while keeping inventory at every port within its limits. In operations research terms, it
solves the multi-product **maritime inventory routing problem**.

- **Fleet scale in minutes.** A 30-day plan for 50 vessels and 50 ports in about 3 minutes. The
  same problem given to a general-purpose MIP solver as one model finds no plan at all.
- **Every plan verified.** An independent checker validates each schedule (routes, sailing times,
  vessel capacity, port inventory and cost) before it is returned.
- **Re-planning.** Yesterday's plan can seed today's run, so rolling re-plans start from a good
  schedule.
- **Production deployment.** A REST API on Google Cloud Run with an NVIDIA L4 GPU, scaling to zero
  when idle.

## How it works

```mermaid
flowchart LR
    A[Initial plan<br/>shuttle routes] --> B[GPU local search<br/>~10,000 candidate changes]
    B --> C[Exact cargo LP<br/>on the most promising]
    C -->|improved| B
    C -->|no improvement| D[Large neighbourhood search<br/>re-optimise a time window]
    D --> B
```

1. **Initial plan.** Vessels shuttle between producers and consumers over the full horizon; cargo
   quantities come from an exact linear program. If the plan breaks inventory limits, a min-conflicts
   search on the GPU repairs it.
2. **GPU local search.** An [NVIDIA Warp](https://github.com/NVIDIA/warp) kernel simulates about
   10,000 candidate route changes in parallel, one GPU thread each, day by day for every vessel,
   port and product. The most promising are priced exactly with the
   [NVIDIA cuOpt](https://github.com/NVIDIA/cuopt) LP solver, and the best improvement is applied.
3. **Large neighbourhood search** (ALNS). When no single change helps, a time window of the plan is
   freed and re-optimised as a small cuOpt MIP, warm-started from the current plan.

The model, the algorithm and the results are documented in
[REPORT.md](REPORT.md).

## Results

Profit of the verified plan on 30-day problems, one run each, on a 4 GB laptop GPU:

| problem | vessels × ports | cuOpt, full model | Tidal, 60 s | Tidal, 180 s | Tidal, 300 s |
|---|---|---|---|---|---|
| f01 | 50 × 50 | – | 154,407 | 160,117 | **160,167** |
| f02 | 40 × 40 | – | 91,268 | 99,030 | **99,755** |
| f03 | 60 × 60 | – | 246,075 | 256,246 | **256,246** |
| g01 (held out) | 45 × 45 | no plan | 88,216 | 90,962 | **91,806** |
| g02 (held out) | 55 × 55 | – | 192,979 | 193,079 | **193,079** |

On a global network with real sea-route distances (25 vessels, 15 ports, 5 products) Tidal reaches
80.3M in 5 minutes (mean of 3 runs, 79.9–80.8M). That is 0.5% below a column-generation solution
(80.7M in 228 s) and about 3% below the proven upper bound (83.0M).

On Cloud Run (NVIDIA L4) a solve takes roughly twice as long as on the laptop to reach the same
profit (measured on g01 with an earlier version).

## Deploy on Google Cloud Run

Build the image from the `Dockerfile` into Artifact Registry and deploy it as a Cloud Run service
with one NVIDIA L4 GPU, from the console or with `gcloud`:

```bash
IMAGE=europe-west1-docker.pkg.dev/my-project/tidal/tidal-solver
gcloud builds submit --region europe-west1 --tag "$IMAGE" --machine-type e2-highcpu-8 --timeout 3600s .
gcloud run deploy tidal-solver --region europe-west1 --image "$IMAGE" \
  --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --cpu 8 --memory 32Gi --no-cpu-throttling \
  --min-instances 0 --max-instances 1 --concurrency 20 --timeout 3600 --port 8080 \
  --set-env-vars MIRP_API_THREADS=8 --no-allow-unauthenticated
```

This needs the Cloud Run, Cloud Build and Artifact Registry APIs enabled, an Artifact Registry
Docker repository (`tidal` above), and Cloud Run GPU quota in the region. Callers authenticate with
an identity token:

```bash
URL=$(gcloud run services describe tidal-solver --region europe-west1 --format 'value(status.url)')
TOKEN=$(gcloud auth print-identity-token)

curl -H "Authorization: Bearer $TOKEN" "$URL/health"

# submit a 3-minute solve, then poll it
curl -X POST "$URL/jobs" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d "{\"instance\": $(cat mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json), \"time_limit\": 180}"
curl -H "Authorization: Bearer $TOKEN" "$URL/jobs/<job-id>"          # status and best profit so far
curl -H "Authorization: Bearer $TOKEN" "$URL/jobs/<job-id>/result"   # verified schedule
```

| setting | value | why |
|---|---|---|
| GPU | 1 × NVIDIA L4 | one solve at a time per GPU; Cloud Run requires at least 4 vCPU and 16 GiB with it |
| CPU / memory | 8 vCPU / 32 GiB | 8 solver threads; the vessel networks of a 50-vessel problem need a few GB |
| CPU allocation | always allocated (`--no-cpu-throttling`) | `POST /jobs` returns at once and the solve continues in the background |
| instances | min 0, max 1 | no cost when idle; jobs are held in one instance's memory, so a second instance would not know them |
| concurrency | 20 | status polls run in parallel; solves queue one per GPU |
| request timeout | 3600 s | `POST /solve` waits for the whole solve |
| authentication | required | callers send an identity token |

**Operational notes**

- **Cold starts.** The first request after scaling to zero pulls the image and loads CUDA, and the
  first solve also initialises cuOpt and compiles the Warp kernel (about 12 s of the time limit).
  Set `--min-instances 1` to avoid this; an idle GPU instance is billed.
- **Keep background jobs alive.** With `--min-instances 0`, an instance whose only activity is a
  background job can be shut down. Poll `GET /jobs/{id}` while it runs, or use `POST /solve`.
- **Fetch results promptly.** Results live in the instance's in-memory `/tmp` and vanish when it
  stops. For durable results, store them client-side or mount a Cloud Storage volume as
  `MIRP_API_WORK_DIR`.
- **CUDA driver.** The L4 driver supports CUDA 13.0 and cuOpt uses the 13.5 runtime, so the image
  carries NVIDIA's forward-compatibility libraries; `docker/entrypoint.sh` enables them only when the
  host driver is older than the runtime (`MIRP_CUDA_COMPAT=auto`, `on` or `off`).
- **Scaling out.** One instance is one GPU and one solve at a time. For more throughput, put a shared
  queue (for example Pub/Sub or Redis) in front and run one worker instance per GPU.

## REST API

Interactive OpenAPI documentation is served at `/docs`.

| method | path | description |
|---|---|---|
| GET | `/health` | liveness, queued and running jobs, allowed time limits |
| POST | `/jobs` | submit a solve; returns `202` with the job id |
| GET | `/jobs` | list jobs, newest first (`?status_filter=running&limit=50`) |
| GET | `/jobs/{id}` | status, best profit so far, progress `[[seconds, profit], ...]`, queue position |
| GET | `/jobs/{id}/result` | verified schedule, profit and verification report (`409` until the job succeeds) |
| GET | `/jobs/{id}/route-pool` | vessel routes found during the search |
| DELETE | `/jobs/{id}` | cancel a queued or running job |
| POST | `/solve` | submit and wait; the response arrives when the solve finishes |
| POST | `/verify` | check any schedule against a problem; no solve, CPU only |

A job moves from `queued` to `running` to `succeeded`, `failed` or `cancelled`. It fails if the
solver crashes, overruns its time limit by the kill grace, or returns a schedule the verifier rejects.

**Request body** (`POST /jobs` and `POST /solve`):

```json
{
  "instance": { "name": "...", "horizon": 30, "products": ["..."], "ports": [...], "ships": [...] },
  "time_limit": 180,
  "seed": 0,
  "threads": 8,
  "initial_schedule": null
}
```

- `instance`: the problem, in the format described below. It is validated before it is queued
  (unique names, known products, valid start ports and days).
- `time_limit`: seconds; default 180, allowed 20–900.
- `initial_schedule`: optional warm start, such as yesterday's plan, for rolling re-planning.

**Choosing a time limit.** A first feasible plan is found within 5–10 s on a laptop GPU, and 180 s
gets within 1% of the 300 s result. On Cloud Run allow about twice the laptop time: 180 s there
gives roughly the laptop's 60–120 s quality.

**Configuration** (environment variables):

| variable | default | meaning |
|---|---|---|
| `MIRP_API_DEFAULT_TIME_LIMIT` | `180` | seconds |
| `MIRP_API_MIN_TIME_LIMIT` / `MIRP_API_MAX_TIME_LIMIT` | `20` / `900` | allowed range |
| `MIRP_API_THREADS` | `8` | CPU threads per solve |
| `MIRP_API_MAX_CONCURRENT` | `1` | solves at once; keep 1 per GPU |
| `MIRP_API_KILL_GRACE` | `60` | seconds past the time limit before a solve is killed |
| `MIRP_API_MAX_JOBS_KEPT` | `200` | finished jobs kept before the oldest are deleted |
| `MIRP_API_WORK_DIR` | `/tmp/api_jobs` in the image | one folder per job: inputs, schedule, progress, log |

Each solve runs in its own process, so GPU memory is released when it ends, cancelling is a clean
kill, and the service runs exactly the command that was benchmarked. The API itself has no
authentication; on Cloud Run, IAM provides it.

## Problem format

A problem is one JSON document:

- **ports:** producer or consumer, location, port fee, minimum and maximum stay, and storage per
  product (inventory limits, initial inventory, daily production or consumption range, price);
- **ships:** vessel capacity shared by all products, speed, cost per nautical mile, charter rate,
  loading rate, start port and start day;
- **horizon** in days and the list of **products**.

Sea distances can be given explicitly (`distance_nm`) or derived from coordinates. See
[mirp_alns/README.md](mirp_alns/README.md) for the full format and the problem generator.

## Development

Requires an NVIDIA GPU with a CUDA 13 driver, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sharabhshukla/tidal && cd tidal
uv sync
uv run python -m mirp_alns.solve mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json \
    --time-limit 180 --out schedule.json
uv run python mirp_alns/verify.py mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json schedule.json
uv run uvicorn api.main:app --port 8000      # the REST API, with docs at /docs
uv run pytest api/tests -q                   # API tests: real solves on the GPU, about 35 s
```

| path | contents |
|---|---|
| `mirp_alns/` | solver, problem generator, verifier, evaluation harness and data sets |
| `api/` | REST API: job queue, live progress, verified results |
| `Dockerfile`, `docker/` | container image |
| `REPORT.md` | model, algorithm, results and known limitations |
| `docs/` | mathematical model reference |

## License

[MIT](LICENSE)
