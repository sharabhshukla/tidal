# MIRP: maritime inventory routing with ALNS on NVIDIA cuOpt

This project plans tanker routes and cargo for multi-product maritime inventory routing: which ship
visits which port when, and what it loads and discharges, so that profit is as high as possible
while every tank stays within its bounds. The solver finds a near-optimal, verified plan within a
time limit (typically 3 minutes) and can be called as a REST API. It combines an ALNS with cuOpt
sub-MIPs and a local search that screens ~10,000 route changes per step on the GPU (NVIDIA Warp).

| folder | what |
|---|---|
| `mirp_alns/` | the solver (`python -m mirp_alns.solve`), instance generator, frozen verifier and evaluation harness, data sets |
| `api/` | FastAPI service around the solver: job queue, live progress, verified results |
| `Dockerfile`, `docker/`, `deploy/` | container image (CUDA 13, cuOpt) and Google Cloud Run GPU deployment |
| `experiments/` | research log: one folder per experiment (hypothesis, result, decision, code snapshot) |
| `docs/` | model reference (`mirp_cg_variations_v4.pdf`) |
| `REPORT.md` | algorithm, results against baselines, known weaknesses |

## Quick start

```bash
uv sync                                                    # Python 3.14, cuOpt (CUDA 13); needs an NVIDIA GPU
.venv/bin/python -m mirp_alns.solve mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json \
    --time-limit 180 --out schedule.json --trace trace.json
.venv/bin/python mirp_alns/verify.py mirp_alns/family/heldout/g01_p9c36_s45_k3_30d.json schedule.json

.venv/bin/uvicorn api.main:app --port 8000                 # REST API, docs at /docs
```

See `mirp_alns/README.md` for the model and the harness, and `api/README.md` for the API, the
container image and Cloud Run.
