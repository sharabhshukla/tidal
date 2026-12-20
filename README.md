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
   quantities come from an exact linear program.
2. **GPU local search.** An [NVIDIA Warp](https://github.com/NVIDIA/warp) kernel simulates about
   10,000 candidate route changes in parallel, one GPU thread each, day by day for every vessel,
   port and product. The most promising are priced exactly with the
   [NVIDIA cuOpt](https://github.com/NVIDIA/cuopt) LP solver, and the best improvement is applied.
3. **Large neighbourhood search** (ALNS). When no single change helps, a time window of the plan is
   freed and re-optimised as a small cuOpt MIP, warm-started from the current plan.

The model, the algorithm, the results and every experiment behind them are documented in
[REPORT.md](REPORT.md).

## Results

Profit of the verified plan on 30-day problems, one run each, on a 4 GB laptop GPU:

| problem | vessels × ports | cuOpt, full model | Tidal, 60 s | Tidal, 180 s | Tidal, 300 s |
|---|---|---|---|---|---|
| f01 | 50 × 50 | – | 153,855 | 154,105 | **154,214** |
| f02 | 40 × 40 | – | 90,727 | 96,569 | **96,569** |
| f03 | 60 × 60 | – | 245,195 | 253,573 | **253,623** |
| g01 (held out) | 45 × 45 | no plan | 84,371 | 89,677 | **89,827** |
| g02 (held out) | 55 × 55 | – | 192,280 | 192,330 | **192,330** |

On a global network with real sea-route distances (25 vessels, 15 ports, 5 products) Tidal reaches
79.3M in 5 minutes, within 2% of a column-generation solution. On Cloud Run (NVIDIA L4) a solve
takes roughly twice as long as on the laptop to reach the same profit: g01 reaches 83,550 in 120 s.

## Deploy on Google Cloud Run

Build the image from the `Dockerfile` into Artifact Registry and deploy it as a Cloud Run service
with one NVIDIA L4 GPU, from the console or with `gcloud`:

```bash
IMAGE=europe-west1-docker.pkg.dev/my-project/tidal/tidal-solver
gcloud builds submit --region europe-west1 --tag "$IMAGE" --machine-type e2-highcpu-8 --timeout 3600s .
gcloud run deploy tidal-solver --region europe-west1 --image "$IMAGE" \
  --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --cpu 8 --memory 32Gi --no-cpu-throttling \
  --min-instances 0 --max-instances 1 --concurrency 20 --timeout 3600 --port 8080 \
  --no-allow-unauthenticated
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
| GPU | 1 × NVIDIA L4 | one solve at a time per GPU |
| CPU / memory | 8 vCPU / 32 GiB, CPU always allocated | solves continue after `POST /jobs` returns |
| instances | min 0, max 1 | no cost when idle; jobs are held in the instance's memory |
| request timeout | 3600 s | `POST /solve` waits for the whole solve |

The endpoints, request format and configuration are described in [api/README.md](api/README.md).

## Problem format

A problem is one JSON document:

- **ports:** producer or consumer, location, port fee, minimum and maximum stay, and storage per
  product (inventory limits, initial inventory, daily production or consumption range, price);
- **vessels:** capacity shared by all products, speed, cost per nautical mile, charter rate,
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
```

| path | contents |
|---|---|
| `mirp_alns/` | solver, problem generator, verifier, evaluation harness and data sets |
| `api/` | REST API: job queue, live progress, verified results |
| `Dockerfile`, `docker/` | container image |
| `experiments/` | research log: hypothesis, result and decision for each experiment |
| `REPORT.md` | model, algorithm, results and known limitations |
| `docs/` | mathematical model reference |

## License

[MIT](LICENSE)
