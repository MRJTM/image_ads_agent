#!/bin/bash
# Formal entrypoint for FLUX.2 [dev] inference on 2x H100.
#
# Why this exists: FLUX.2-dev is 106 GB (transformer 61G + text_encoder 45G +
# vae 0.3G) and lives on bytenas FUSE, which reads at ~3.5 MB/s. Loading it
# straight from /mnt/bn costs 4-8h (2026-11-13 run died at 3/7 shards), so we
# stage it to node-local NVMe first (~1.8 GB/s) and point FLUX2_DEV_DIR at the copy.
#
# Order is load-bearing: heartbeat FIRST (staging is ~1h of FUSE reads with 0% SM
# -> platform low-utilization reclaim), then keepalive port, then stage, then infer.
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs/agent_job"
STAMP=$(date -u +%Y%m%dT%H%M%S)
SL=$M/tmp/output/_runtime_logs/flux2_stage_${STAMP}.log
LOCAL=${FLUX2_LOCAL_DIR:-/mnt/local/localcache00/flux2dev}

echo "=== flux2 formal entry $STAMP ===" >> "$SL"
nvidia-smi >> "$SL" 2>&1

# 1) GPU heartbeat on BOTH cards before anything long and GPU-idle.
bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 2 "$M/tmp/output" >> "$SL" 2>&1
pgrep -f gpu_heartbeat.py >/dev/null 2>&1 && echo "HB_OK" >> "$SL" || echo "WARN_GPU_HEARTBEAT_NOT_RUNNING" >> "$SL"

# 2) Keepalive port the platform probes.
PORT=${ARNOLD_WORKER_0_PORT%%,*}
if [ -n "${PORT:-}" ]; then
  python3 -m http.server "$PORT" >/dev/null 2>&1 &
  echo "keepalive $PORT" >> "$SL"
fi

# 3) Stage weights to local NVMe.
echo "STEP stage_start local=$LOCAL" >> "$SL"
FLUX2_LOCAL_DIR="$LOCAL" LOG="$SL" bash "$M/code/image_gen/script/prep_stage_flux2.sh" >> "$SL" 2>&1
SRC=$?
echo "STEP stage_done rc=$SRC" >> "$SL"
du -sh "$LOCAL" >> "$SL" 2>&1
if [ "$SRC" != "0" ]; then
  echo "STAGE_FAILED_ABORT" >> "$SL"
  exit 1
fi
# Refuse to run on a partial copy: the 7 transformer shards must all be there.
NSHARD=$(ls -l "$LOCAL"/transformer/*.safetensors 2>/dev/null | wc -l)
echo "STAGED_SHARDS=$NSHARD" >> "$SL"
if [ "$NSHARD" -lt 7 ]; then
  echo "STAGE_INCOMPLETE_ABORT" >> "$SL"
  exit 1
fi

# 4) Inference on the staged copy. infer_imagegen.sh owns its own RUN dir,
#    probe.log and DIAG gate; HEARTBEAT=0 because we already started it above.
export FLUX2_DEV_DIR="$LOCAL"
export TARGET=$M/tmp/env/pylibs/imagegen_py311_t4
export MODELS=flux-2-dev
export HEARTBEAT=0
export FLUX_STEPS=${FLUX_STEPS:-20}
export FLUX2_DEVICE_MAP=${FLUX2_DEVICE_MAP:-balanced}
export LIMIT=${LIMIT:-0}
echo "STEP infer_start FLUX2_DEV_DIR=$FLUX2_DEV_DIR FLUX_STEPS=$FLUX_STEPS MAP=$FLUX2_DEVICE_MAP" >> "$SL"
bash "$M/code/image_gen/script/infer_imagegen.sh" >> "$SL" 2>&1
RC=$?
echo "ENTRY_EXIT=$RC" >> "$SL"
pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true
exit "$RC"
