#!/bin/bash
# Debug/run image generation on a 1xH100 workspace worker.
# Uses node-local disk for torch 2.6 and the diffusers/transformers target.
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/tmp/output/${RUN_ID}_diag_worker
mkdir -p "$RD"
PLOG=$RD/worker.log
exec > >(tee -a "$PLOG") 2>&1
echo "=== diag_imagegen_worker $RUN_ID host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

LOCAL=${ARNOLD_WORKSPACE_LOCAL_DISK_PATH:-/tmp}
TORCH_DIR=$LOCAL/imagegen_torch260
if [ ! -f "$TORCH_DIR/torch/__init__.py" ]; then
  mkdir -p "$TORCH_DIR"
  cp "$M/tmp/env/wheels/torch260.whl" "$LOCAL/" && python3 -m zipfile -e "$LOCAL/torch260.whl" "$TORCH_DIR"
  cp "$M/tmp/env/wheels/torchvision260.whl" "$LOCAL/" && python3 -m zipfile -e "$LOCAL/torchvision260.whl" "$TORCH_DIR"
fi
T4_DIR=$LOCAL/imagegen_t4
[ -d "$T4_DIR/diffusers" ] || cp -a "$M/tmp/env/pylibs/imagegen_py311_t4" "$T4_DIR"

PY=$M/.venv/bin/python
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$TORCH_DIR/torch/lib:$TORCH_DIR/torchvision.libs:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$TORCH_DIR:$T4_DIR
echo "LOCAL=$LOCAL TORCH_DIR=$TORCH_DIR T4_DIR=$T4_DIR"

"$PY" -u - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "tv", torchvision.__version__, "cuda", torch.cuda.is_available(), flush=True)
from transformers import Qwen3VLForConditionalGeneration
print("qwen3vl OK", flush=True)
import diffusers
from diffusers import QwenImage21Pipeline
print("pipeline OK", diffusers.__version__, flush=True)
PY
RC=$?
echo "IMPORT_RC=$RC"
if [ "$RC" -ne 0 ]; then
  exit "$RC"
fi

"$PY" "$M/code/image_gen/inference/run_local_models.py" --models qwen-image-2.1 --limit 2
echo "RUN_RC=$?"
