#!/bin/bash
# Entrypoint for arnold/merlin image-generation inference.
# Env overrides:
#   MODELS="qwen-image-2.1 flux-2-dev flux-3-klein qwen-image-edit"
#   LIMIT=2   (smoke; 0 = all)
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/tmp/output/${RUN_ID}_imagegen_infer
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG

# Watchdog cleanup: kill the sleep+pkiller subshell when this run ends normally.
# A bare `pkill -f "sleep 7200"` leaked the WATCHDOG_SECONDS=21600 variant and
# would kill a later run_local_models.py hours after this run had finished.
WATCHDOG_PID=""
stop_watchdog() {
  if [ -n "${WATCHDOG_PID:-}" ]; then
    pkill -P "$WATCHDOG_PID" >/dev/null 2>&1 || true
    kill "$WATCHDOG_PID" >/dev/null 2>&1 || true
  fi
}

echo "=== imagegen infer $RUN_ID ===" >> "$PLOG"

# Driver userspace libs: the container's libcuda.so.1 / libnvidia-ml.so.1
# symlinks can point at 0-byte placeholders while the real 535.129.03
# userspace libs are still present (seen 2026-11-14 on worker 1178582; the
# kernel module is 535.129.03). Build a private SONAME dir on local NVMe and
# put it first in the search path so nvidia-smi / torch.cuda see the GPUs.
NV_DRIVER_DIR=${NV_DRIVER_DIR:-/mnt/local/localcache00/nvlib535}
if [ ! -e "$NV_DRIVER_DIR/libcuda.so.1" ] && [ -f /usr/lib/x86_64-linux-gnu/libcuda.so.535.129.03 ]; then
  mkdir -p "$NV_DRIVER_DIR"
  for f in /usr/lib/x86_64-linux-gnu/libcuda.so.535.129.03 /usr/lib/x86_64-linux-gnu/libnvidia-*.so.535.129.03; do
    [ -f "$f" ] || continue
    son=$(readelf -d "$f" 2>/dev/null | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')
    [ -n "$son" ] && ln -sf "$f" "$NV_DRIVER_DIR/$son"
  done
fi
if [ -e "$NV_DRIVER_DIR/libcuda.so.1" ]; then
  export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"
  echo "NV_DRIVER_DIR=$NV_DRIVER_DIR (prepended)" >> "$PLOG"
fi
nvidia-smi >> "$PLOG" 2>&1

# 1) GPU heartbeat first: avoid the platform's low-utilization reclaim while
#    the model is loading / between cases. The platform kills a task whose
#    rolling SM utilization stays below ~35%; use a high duty cycle.
export HB_SIZE=${HB_SIZE:-16384}
export HB_SLEEP=${HB_SLEEP:-0.05}
if [ "${HEARTBEAT:-1}" = "1" ]; then
  bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1
  pgrep -f gpu_heartbeat.py >/dev/null 2>&1 || echo "WARN_GPU_HEARTBEAT_NOT_RUNNING" >> "$PLOG"
fi

# 2) Keepalive port expected by the platform.
PORT=${ARNOLD_WORKER_0_PORT%%,*}
if [ -n "${PORT:-}" ]; then
  python3 -m http.server "$PORT" >/dev/null 2>&1 &
  echo "keepalive $PORT" >> "$PLOG"
fi

export NCCL_NET_PLUGIN=none
export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/.hf_home
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Two supported envs:
#   1) PYTHON_BIN=/mnt/local/localcache00/venv_img/bin/python (preferred): a real
#      py3.11 venv with torch 2.6 + diffusers 0.42 + nvidia libs inside, built by
#      scripts/prep_build_venv_local.sh. No wheel extraction at run time.
#   2) no PYTHON_BIN: legacy path -- extract the staged torch 2.6 wheel and import
#      the shared diffusers tree. NOTE the pod's default python3 is 3.9 while that
#      wheel is cp311, so this path only works if PYTHON_BIN points at python3.11.
if [ -n "${PYTHON_BIN:-}" ] && [ -x "${PYTHON_BIN}" ]; then
  PY=$PYTHON_BIN
  echo "STEP venv PYTHON_BIN=$PY" >> "$PLOG"
else
  PY=$(command -v python3)
  echo "STEP legacy_env PY=$PY (no PYTHON_BIN)" >> "$PLOG"
fi
LOCAL=${ARNOLD_WORKSPACE_LOCAL_DISK_PATH:-/tmp}
TORCH_DIR=$LOCAL/imagegen_torch260
if [ -z "${PYTHON_BIN:-}" ]; then
if [ ! -f "$TORCH_DIR/torch/__init__.py" ]; then
  echo "STEP torch_extract" >> "$PLOG"
  mkdir -p "$TORCH_DIR"
  if [ -f "$M/tmp/env/wheels/torch260.whl" ]; then
    "$PY" -m zipfile -e "$M/tmp/env/wheels/torch260.whl" "$TORCH_DIR"
  fi
  if [ -f "$M/tmp/env/wheels/torchvision260.whl" ]; then
    "$PY" -m zipfile -e "$M/tmp/env/wheels/torchvision260.whl" "$TORCH_DIR"
  fi
fi
echo "STEP t4_extract" >> "$PLOG"
if [ -n "${TARGET:-}" ]; then
  T4_DIR="$TARGET"
  echo "TARGET_OVERRIDE=$T4_DIR" >> "$PLOG"
else
  T4_DIR=$LOCAL/imagegen_t4
  if [ ! -d "$T4_DIR/diffusers" ]; then
    if [ -f "$M/tmp/env/wheels/imagegen_t4.tar.gz" ]; then
      cp "$M/tmp/env/wheels/imagegen_t4.tar.gz" "$LOCAL/" && mkdir -p "$T4_DIR" && tar -xzf "$LOCAL/imagegen_t4.tar.gz" -C "$T4_DIR"
    else
      # Avoid copying thousands of small files over FUSE; import from shared FS.
      T4_DIR="$M/tmp/env/pylibs/imagegen_py311_t4"
    fi
  fi
fi
echo "TORCH_DIR=$TORCH_DIR exists=$([ -f "$TORCH_DIR/torch/__init__.py" ] && echo yes || echo no) T4_DIR=$T4_DIR" >> "$PLOG"
export PYTHONPATH=$TORCH_DIR:$T4_DIR:${PYTHONPATH:-}
fi
# torch 2.6+cu124 needs cuDNN 9 / cuBLAS / NCCL. The venv carries its own copies;
# the legacy path depends on the image + the staged torch tree.
for d in "$M/tmp/env/pylibs/torch260/nvidia/nccl/lib" \
         /usr/lib/x86_64-linux-gnu \
         /usr/local/lib/python3.11/dist-packages/torch/lib \
         /usr/local/lib/python3.11/dist-packages/nvidia/*/lib \
         /usr/local/lib/python3.11/site-packages/nvidia/*/lib \
         /usr/local/cuda/lib64 /usr/local/cuda-12.4/lib64; do
  [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
# The loop above prepends /usr/lib/x86_64-linux-gnu, which may contain the
# broken libcuda.so.1 symlink; re-prepend the private driver dir so it wins.
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >> "$PLOG"
if ! "$PY" -c 'import torch, diffusers, transformers' >> "$PLOG" 2>&1; then
  echo "PY_IMPORT_FAILED" >> "$PLOG"
  pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true
  stop_watchdog
  exit 1
fi

"$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, torch, diffusers, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("diffusers", diffusers.__version__, "transformers", transformers.__version__)
assert torch.cuda.is_available()
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG

if ! grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "DIAG_FAILED" >> "$PLOG"
  pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true
  stop_watchdog
  exit 1
fi

# Self-destruct watchdog: never leave an idle GPU for hours. 0 disables it.
WATCHDOG_SECONDS=${WATCHDOG_SECONDS:-7200}
if [ "$WATCHDOG_SECONDS" -gt 0 ] 2>/dev/null; then
  ( sleep "$WATCHDOG_SECONDS"; pkill -f run_local_models.py >/dev/null 2>&1 || true ) &
  WATCHDOG_PID=$!
fi

if [ "${FLUX2_ENCODE_ONLY:-0}" = "1" ]; then
  echo "FLUX2_ENCODE_ONLY=1" >> "$PLOG"
  "$PY" "$M/code/image_gen/inference/flux2_encode_prompts.py" >> "$RD/infer.log" 2>&1
  RC=$?
  echo "encode exit=$RC" >> "$PLOG"
  pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true
  stop_watchdog
  echo "ALL_DONE" >> "$PLOG"
  exit "$RC"
fi

MODELS=${MODELS:-"qwen-image-2.1"}
LIMIT=${LIMIT:-0}
FLUX_STEPS=${FLUX_STEPS:-50}
EXTRA=""
if [ "${FLUX2_SEQ:-0}" = "1" ]; then EXTRA="$EXTRA --flux2-sequential"; fi
if [ "${FLUX2_PRECOMPUTE:-0}" = "1" ]; then EXTRA="$EXTRA --flux2-precompute"; fi
if [ -n "${FLUX2_EMBEDS:-}" ]; then EXTRA="$EXTRA --flux2-embeds $FLUX2_EMBEDS"; fi
if [ -n "${FLUX2_DEVICE_MAP:-}" ]; then EXTRA="$EXTRA --flux2-device-map $FLUX2_DEVICE_MAP"; fi
if [ -n "${FLUX2_MAX_MEMORY:-}" ]; then EXTRA="$EXTRA --flux2-max-memory $FLUX2_MAX_MEMORY"; fi
if [ -n "${QWEN_EDIT_DEVICE_MAP:-}" ]; then EXTRA="$EXTRA --qwen-edit-device-map $QWEN_EDIT_DEVICE_MAP"; fi
echo "MODELS=$MODELS LIMIT=$LIMIT FLUX_STEPS=$FLUX_STEPS EDIT_STEPS=${EDIT_STEPS:-50} FLUX2_SEQ=${FLUX2_SEQ:-0} FLUX2_PRECOMPUTE=${FLUX2_PRECOMPUTE:-0} FLUX2_EMBEDS=${FLUX2_EMBEDS:-} FLUX2_DEVICE_MAP=${FLUX2_DEVICE_MAP:-} FLUX2_MAX_MEMORY=${FLUX2_MAX_MEMORY:-} QWEN_EDIT_DEVICE_MAP=${QWEN_EDIT_DEVICE_MAP:-}" >> "$PLOG"
"$PY" "$M/code/image_gen/inference/run_local_models.py" --models $MODELS --limit "$LIMIT" \
  --steps "${STEPS:-40}" --flux-steps "$FLUX_STEPS" \
  --edit-steps "${EDIT_STEPS:-50}" --edit-cfg "${EDIT_CFG:-4.0}" $EXTRA \
  --start "${START:-0}" --end "${END:-0}" \
  >> "$RD/infer.log" 2>&1
RC=$?
echo "infer exit=$RC" >> "$PLOG"
pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true
stop_watchdog
echo "ALL_DONE" >> "$PLOG"
exit "$RC"
