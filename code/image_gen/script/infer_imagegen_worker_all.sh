#!/bin/bash
# Run the full open-model comparison on a 1xH100 workspace worker.
# Resumable: run_local_models.py skips existing PNGs.
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/tmp/output/${RUN_ID}_worker_all
mkdir -p "$RD"
PLOG=$RD/run.log
exec > >(tee -a "$PLOG") 2>&1
echo "=== infer_imagegen_worker_all $RUN_ID host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

LOCAL=${ARNOLD_WORKSPACE_LOCAL_DISK_PATH:-/tmp}
TORCH_DIR=$LOCAL/imagegen_torch260
if [ ! -f "$TORCH_DIR/torch/__init__.py" ]; then
  mkdir -p "$TORCH_DIR"
  [ -f "$M/tmp/env/wheels/torch260.whl" ] && python3 -m zipfile -e "$M/tmp/env/wheels/torch260.whl" "$TORCH_DIR"
  [ -f "$M/tmp/env/wheels/torchvision260.whl" ] && python3 -m zipfile -e "$M/tmp/env/wheels/torchvision260.whl" "$TORCH_DIR"
fi
T4_DIR=$LOCAL/imagegen_t4
if [ ! -d "$T4_DIR/diffusers" ]; then
  if [ -f "$M/tmp/env/wheels/imagegen_t4.tar.gz" ]; then
    cp "$M/tmp/env/wheels/imagegen_t4.tar.gz" "$LOCAL/" && mkdir -p "$T4_DIR" && tar -xzf "$LOCAL/imagegen_t4.tar.gz" -C "$T4_DIR"
  else
    T4_DIR="$M/tmp/env/pylibs/imagegen_py311_t4"
  fi
fi

PY=$M/.venv/bin/python
export LD_LIBRARY_PATH=$M/tmp/env/pylibs/torch260/nvidia/nccl/lib:/usr/lib/x86_64-linux-gnu:$TORCH_DIR/torch/lib:$TORCH_DIR/torchvision.libs:${LD_LIBRARY_PATH:-}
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

cd "$M"
# Qwen-Image-2.1 (100 cases; skips existing)
"$PY" code/image_gen/inference/run_local_models.py --models qwen-image-2.1 --limit 0 --steps 40 --cfg 1.0
echo "QWEN_RC=$?"

# FLUX 3 Image Klein (16-step distilled; prompt upsampler disabled in code)
"$PY" code/image_gen/inference/run_local_models.py --models flux-3-klein --limit 0 --flux3-steps 16 --flux3-cfg 4.0
echo "FLUX3_RC=$?"

# FLUX.2 [dev] (32B + 24B text encoder; CPU offload)
"$PY" code/image_gen/inference/run_local_models.py --models flux-2-dev --limit 0 --flux-steps 50 --flux-cfg 4.0
echo "FLUX2_RC=$?"

echo "ALL_DONE"
