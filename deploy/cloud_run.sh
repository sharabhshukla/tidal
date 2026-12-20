#!/usr/bin/env bash
# Build the image with Cloud Build, push it to Artifact Registry and deploy it as a Cloud Run GPU service.
#
#   PROJECT_ID=my-project REGION=us-central1 deploy/cloud_run.sh
#
# Needs: gcloud (logged in), APIs run.googleapis.com, cloudbuild.googleapis.com, artifactregistry.googleapis.com.
# Pick a REGION that offers Cloud Run L4 GPUs (e.g. us-central1, europe-west1, europe-west4, asia-southeast1).
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-tidal-solver}"
REPO="${REPO:-tidal}"
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"
cd "$(dirname "$0")/.."

gcloud artifacts repositories describe "$REPO" --project "$PROJECT_ID" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --project "$PROJECT_ID" --location "$REGION" --repository-format docker

# the image is large (cuOpt + CUDA libraries): a bigger build machine and timeout help
gcloud builds submit --project "$PROJECT_ID" --region "$REGION" --tag "$IMAGE" \
  --machine-type e2-highcpu-8 --timeout 3600s .

# Settings that matter for this service:
#   --gpu 1 --gpu-type nvidia-l4      one L4 (24 GB); needs >= 4 CPU and >= 16 GiB memory
#   --no-cpu-throttling               CPU stays on after POST /jobs returns, so background solves keep running
#   --max-instances 1                 jobs live in one process's memory: a second instance would not know them
#   --concurrency 20                  many status polls at once; solves themselves are queued one per GPU
#   --timeout 3600                    lets the blocking POST /solve wait for long time limits
#   --no-gpu-zonal-redundancy         uses the regular (non-redundant) GPU quota
gcloud run deploy "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --image "$IMAGE" \
  --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy \
  --cpu 8 --memory 32Gi --no-cpu-throttling \
  --max-instances 1 --min-instances "${MIN_INSTANCES:-0}" --concurrency 20 --timeout 3600 \
  --port 8080 --startup-probe "httpGet.path=/health,initialDelaySeconds=5,periodSeconds=10,failureThreshold=30,timeoutSeconds=5" \
  --set-env-vars "MIRP_API_THREADS=8,MIRP_API_MAX_TIME_LIMIT=${MAX_TIME_LIMIT:-900}" \
  --no-allow-unauthenticated

echo "deployed: $(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)')"
echo "call it with: curl -H \"Authorization: Bearer \$(gcloud auth print-identity-token)\" <url>/health"
