# tidal

**A GPU solver for multi-product maritime inventory routing.** Ports produce or consume products and
store them; a fleet of ships moves them between ports. Tidal decides which ship visits which port
when, and how much of each product it loads or discharges, so that profit is as high as possible
while inventory at every port stays within its bounds. It applies to any bulk products moved by
sea, for example liquid or dry bulk products. Built on [NVIDIA cuOpt](https://github.com/NVIDIA/cuopt)
and [NVIDIA Warp](https://github.com/NVIDIA/warp).

[![ci](https://github.com/sharabhshukla/tidal/actions/workflows/ci.yml/badge.svg)](https://github.com/sharabhshukla/tidal/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)
![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900.svg)

- **Fast:** a verified plan for 30 days, 50 ships and 50 ports in about 3 minutes, on a 4 GB laptop
  GPU, where cuOpt on the full model finds no solution at all.
- **Verified:** every plan is checked by an independent verifier before it is returned.
- **Deployable:** a REST API, a container image, and ready deploy scripts for Google Cloud Run
  (GPU) and RunPod serverless.

## How it works

```mermaid
flowchart LR
    A[Start plan<br/>producer→consumer shuttles] --> B[Local search on the GPU<br/>Warp screens ~10,000 moves]
    B --> C[Exact LP<br/>cuOpt PDLP + crossover<br/>on the 24 best]
    C -->|improved| B
    C -->|local optimum| D[ALNS<br/>destroy a window,<br/>repair with a cuOpt sub-MIP]
    D --> B
```

1. **Start.** Full-horizon shuttles between producers and consumers, with quantities from an exact LP.
2. **Local search.** One NVIDIA Warp kernel simulates ~10,000 candidate route changes at once (one GPU
   thread each, every day, ship, port and product). The 24 most promising are priced exactly with cuOpt's LP
   solver on the GPU, 8 at a time, and the best improving one is taken.
3. **ALNS** to escape local optima: free a time window of the plan and re-optimise it with a small
   cuOpt MIP, warm-started from the current plan, accepted by simulated annealing.

The model, the algorithm and every experiment behind it are written up in [REPORT.md](REPORT.md).

## Results

Profit of the verified plan, one run each, on an RTX 500 Ada laptop GPU (4 GB):

| instance (30 days) | ships × ports | cuOpt, full model | tidal, 60 s | tidal, 180 s | tidal, 300 s |
|---|---|---|---|---|---|
| f01 | 50 × 50 | – | 153,855 | 154,105 | **154,214** |
| f02 | 40 × 40 | – | 90,727 | 96,569 | **96,569** |
| f03 | 60 × 60 | – | 245,195 | 253,573 | **253,623** |
| g01 (held out) | 45 × 45 | no solution | 84,371 | 89,677 | **89,827** |
| g02 (held out) | 55 × 55 | – | 192,280 | 192,330 | **192,330** |

On the 30-day global example from mirp-cuda (25 ships, 15 ports, 5 products, real sea-route distances)
it reaches 79.33M in 300 s, about 2% below that project's column generation (80.71M). Known
weaknesses are listed in the report.

## Quick start

Needs an NVIDIA GPU with a CUDA 13 driver and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sharabhshukla/tidal && cd tidal
uv sync

# solve and verify
uv run python -m mirp_alns.solve mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json \
    --time-limit 180 --out schedule.json
uv run python mirp_alns/verify.py mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json schedule.json

# or as a REST API (interactive docs at http://localhost:8000/docs)
uv run uvicorn api.main:app --port 8000
```

Instances are JSON: ports with storage per product (inventory bounds, production or consumption rate,
price), and ships (capacity shared by all products, speed, costs, start). See [mirp_alns/README.md](mirp_alns/README.md) for the
format and the generator.

## Deploy

The image is published to `ghcr.io/sharabhshukla/tidal` on every push to `main`.

```bash
# local container (Podman; with Docker use --gpus all)
podman run --rm --device nvidia.com/gpu=all -p 8080:8080 ghcr.io/sharabhshukla/tidal

# RunPod serverless endpoint (RTX 2000 Ada, scales to zero)
deploy/runpod.sh
runpodctl serverless run <endpoint-id> --input '{"instance": {...}, "time_limit": 180}'

# Google Cloud Run with an L4 GPU
PROJECT_ID=my-project REGION=us-central1 deploy/cloud_run.sh
```

The REST API (job queue, live progress, verified results) is described in
[api/README.md](api/README.md). A RunPod job takes the same JSON as `POST /solve` and returns the
same result.

## Repository

| path | contents |
|---|---|
| `mirp_alns/` | the solver (`python -m mirp_alns.solve`), instance generator, verifier, evaluation harness, data sets |
| `api/` | FastAPI service and the RunPod serverless worker |
| `Dockerfile`, `docker/`, `deploy/` | container image and deploy scripts |
| `experiments/` | research log: one folder per experiment with hypothesis, result and decision |
| `docs/` | model reference (`mirp_cg_variations_v4.pdf`) |
| `REPORT.md` | model, algorithm, results and known weaknesses |

## License

[MIT](LICENSE)
