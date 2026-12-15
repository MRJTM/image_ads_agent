#!/bin/bash
# Re-generate the two FLUX.2 cases whose reference images are below the
# pipeline's 64px minimum (50x58 at index 36, 1x1 at index 75). The patched
# load_refs() in run_local_models.py upscales them first. Each entry selects a
# single case so every other result record is preserved untouched.
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs/agent_job"
export PYTHON_BIN=/mnt/local/localcache00/venv_img/bin/python
export FLUX2_DEV_DIR=/mnt/local/localcache00/flux2dev
export MODELS=flux-2-dev
export HEARTBEAT=0
export FLUX_STEPS=20
export FLUX2_DEVICE_MAP=balanced
export LIMIT=0
export WATCHDOG_SECONDS=0

export START=36 END=37
bash "$M/code/image_gen/script/infer_imagegen.sh" > "$M/tmp/output/_runtime_logs/flux2_fix36.log" 2>&1

export START=75 END=76
bash "$M/code/image_gen/script/infer_imagegen.sh" > "$M/tmp/output/_runtime_logs/flux2_fix75.log" 2>&1

echo ALL_FIX_DONE
