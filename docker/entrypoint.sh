#!/bin/sh
# Enable NVIDIA's CUDA forward-compatibility libraries only when the host driver is older than the
# CUDA runtime in the image (Cloud Run L4: driver 580 = CUDA 13.0; image runtime: CUDA 13.5).
# On a newer driver the compat libraries must NOT be used (CUDA error 803), hence the check.
#   MIRP_CUDA_COMPAT=auto (default) | on | off
set -eu

COMPAT_DIR=/usr/local/cuda/compat
mode="${MIRP_CUDA_COMPAT:-auto}"

driver_cuda() {
    # CUDA version the host driver supports, e.g. 13000 for 13.0; 0 if no driver is visible
    python - <<'EOF' 2>/dev/null || echo 0
import ctypes
v = ctypes.c_int(0)
for name in ("libcuda.so.1", "/usr/local/nvidia/lib64/libcuda.so.1"):
    try:
        ctypes.CDLL(name).cuDriverGetVersion(ctypes.byref(v))
        break
    except OSError:
        continue
print(v.value)
EOF
}

runtime_cuda() {
    # CUDA runtime the image needs: the nvidia/cuda base image sets CUDA_VERSION (e.g. 13.5.1 -> 13050)
    v="${CUDA_VERSION:-0.0}"
    major=${v%%.*}; rest=${v#*.}; minor=${rest%%.*}
    echo $((major * 1000 + minor * 10))
}

if [ -d "$COMPAT_DIR" ] && [ "$mode" != off ]; then
    have=$(driver_cuda); need=$(runtime_cuda)
    if [ "$mode" != on ] && { [ "$have" -eq 0 ] || [ "$need" -eq 0 ]; }; then
        echo "entrypoint: cannot tell driver ($have) or runtime ($need) CUDA version: forward-compat left off" >&2
    elif [ "$mode" = on ] || [ "$have" -lt "$need" ]; then
        export LD_LIBRARY_PATH="$COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo "entrypoint: host driver supports CUDA $have < $need: using forward-compat libraries" >&2
    else
        echo "entrypoint: host driver supports CUDA $have (image runtime $need): no forward-compat needed" >&2
    fi
fi

mkdir -p "${MIRP_API_WORK_DIR:-/tmp/api_jobs}"
exec "$@"
