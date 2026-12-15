#!/bin/bash
# Build a CLEAN image-gen venv and swap it into <repo>/.venv.
#
# Why: the repo already had a .venv from an unrelated uv env (proton / cbor2 /
# agent-detector). pip against it failed two ways -- OSError uninstalling
# bin/proton, and ResolutionImpossible against its pinned deps. So build in a
# fresh directory, verify the imports, then swap .venv atomically.
#
# Why a venv at all: the arnold workspace worker's default python3 is 3.9.2 while
# the staged torch wheel is cp311, so the old "extract wheel to /tmp + PYTHONPATH"
# path died at import (PY_IMPORT_FAILED). One shared py3.11 venv under the repo
# makes every worker ready in seconds instead of minutes.
#
# Contents: torch 2.6.0+cu124 (local wheels, offline), diffusers 0.42.1,
# transformers 4.57.6, accelerate 1.15.0 -- covers flux-2-dev, flux-3-klein,
# qwen-image-2.1, qwen-image-edit. The badcase VLM judge keeps its own env
# (envs/unifiedreward: transformers 5.x + fla, incompatible with diffusers 0.42).
set -eu
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
PY311=${PY311:-/home/tiger/.local/bin/python3.11}
NEW=$M/.venv-img
OLD=$M/.venv

[ -x "$PY311" ] || { echo "[venv] missing $PY311"; exit 1; }
echo "[venv] base: $($PY311 -V 2>&1)"
rm -rf "$NEW"
"$PY311" -m venv "$NEW"
"$NEW/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
PIP="$NEW/bin/python -m pip"

echo "[venv] torch 2.6.0+cu124 (offline wheels)"
$PIP install --no-index --find-links "$M/tmp/env/wheels" "torch==2.6.0" 2>&1 | tail -3

echo "[venv] diffusers stack (bytedpypi)"
$PIP install --index-url https://bytedpypi.byted.org/simple/ --trusted-host bytedpypi.byted.org \
  "diffusers==0.42.1" "transformers==4.57.6" "accelerate==1.15.0" "safetensors" \
  "pillow" "numpy<3" "huggingface_hub" "sentencepiece" "protobuf" "ftfy" 2>&1 | tail -3

echo "[venv] verify"
"$NEW/bin/python" - <<'PY'
import torch, diffusers, transformers, accelerate, PIL, numpy
print("torch       ", torch.__version__, "cuda", torch.cuda.is_available(), "ndev", torch.cuda.device_count())
print("diffusers   ", diffusers.__version__)
print("transformers", transformers.__version__)
print("accelerate  ", accelerate.__version__)
print("numpy       ", numpy.__version__, "pillow", PIL.__version__)
from diffusers import Flux2Pipeline  # noqa: F401
print("Flux2Pipeline import OK")
PY

echo "[venv] swap into .venv"
if [ -d "$OLD" ]; then
  mv "$OLD" "$M/.venv-legacy-$(date -u +%Y%m%dT%H%M%S)"
fi
mv "$NEW" "$OLD"
echo "[venv] size: $(du -sh "$OLD" | cut -f1)"
echo "VENV_READY $OLD"
