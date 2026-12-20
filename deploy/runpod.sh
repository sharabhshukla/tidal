#!/usr/bin/env bash
# Deploy the solver as a RunPod serverless endpoint (queue-based: one job = one solve).
#
#   deploy/runpod.sh                      # image ghcr.io/sharabhshukla/tidal:latest, RTX 2000 Ada
#   IMAGE=... GPU="NVIDIA L4" deploy/runpod.sh
#
# Needs runpodctl with an API key (runpodctl doctor). Workers scale from 0, so the endpoint costs
# nothing while idle; the first job after a pause pulls the image and compiles the Warp kernel.
# Call it:  runpodctl serverless run <endpoint-id> --input '{"instance": {...}, "time_limit": 180}'
set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/sharabhshukla/tidal:latest}"
GPU="${GPU:-NVIDIA RTX 2000 Ada Generation}"
NAME="${NAME:-tidal}"
WORKERS_MAX="${WORKERS_MAX:-1}"

template=$(runpodctl template create --serverless --name "$NAME-$(date +%Y%m%d-%H%M%S)" --image "$IMAGE" \
  --docker-start-cmd "python,-m,api.runpod_handler" --container-disk-in-gb 30 \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')

# CUDA >= 13.0: docker/entrypoint.sh adds forward-compat libraries on 13.0-13.4 drivers.
# Timeout: the API allows time limits up to 900 s, plus start-up and verification.
runpodctl serverless create --name "$NAME" --template-id "$template" --gpu-id "$GPU" \
  --min-cuda-version 13.0 --workers-min 0 --workers-max "$WORKERS_MAX" \
  --idle-timeout 5 --execution-timeout 1200
