# tidal: MIRP solver REST API (default command) or RunPod serverless worker, cuOpt (CUDA 13) on an NVIDIA GPU.
#
# Cloud Run mounts the NVIDIA driver at run time (L4: driver 580 = CUDA 13.0). The cuOpt wheels use
# the CUDA 13.5 runtime, so the image carries NVIDIA's forward-compatibility libraries (part of the
# nvidia/cuda base image); docker/entrypoint.sh enables them only when the host driver is older
# than the runtime needs.
#
#   build:  podman build -t mirp-api .         (or docker build)
#   local:  podman run --rm --device nvidia.com/gpu=all -p 8080:8080 mirp-api   (docker: --gpus all)
#   deploy: deploy/cloud_run.sh (Cloud Run, REST API) or deploy/runpod.sh (RunPod serverless worker)

ARG CUDA_IMAGE=nvidia/cuda:13.5.1-base-ubuntu24.04
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.14

FROM ${UV_IMAGE} AS uv

# ---- build: Python 3.14 + locked dependencies in /opt/venv ----------------------------------
FROM ${CUDA_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON=3.14 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=automatic
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# ---- runtime ------------------------------------------------------------------------------
FROM ${CUDA_IMAGE}
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates tini \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 app
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY mirp_alns/ mirp_alns/
COPY api/ api/
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh && chown -R app /app

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    MIRP_API_WORK_DIR=/tmp/api_jobs \
    MIRP_API_MAX_CONCURRENT=1 \
    MIRP_API_THREADS=4 \
    MIRP_CUDA_COMPAT=auto
# Cloud Run GPU services set NVIDIA_VISIBLE_DEVICES themselves; these help docker/podman runs
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

USER app
EXPOSE 8080
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
# one worker: jobs live in this process's memory
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-graceful-shutdown 10"]
