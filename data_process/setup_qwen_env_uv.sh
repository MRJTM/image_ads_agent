#!/bin/bash
# 用 uv 在 worker 上重建 py3.11 的 .venv，装 vLLM 0.18 + torch 2.10 cu128。
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
LOG=$M/tmp/logs/qwen_setup_uv.log
UV=$HOME/.local/bin/uv
mkdir -p "$M/tmp/logs"
echo "=== setup(uv) start $(date -u +%T) host=$(hostname) ===" >> "$LOG"
"$UV" --version >> "$LOG" 2>&1

cd "$M"
rm -rf .venv
"$UV" venv --python 3.11 .venv >> "$LOG" 2>&1 || { echo "VENV_FAILED" >> "$LOG"; exit 1; }
PY=$M/.venv/bin/python

export UV_LINK_MODE=copy
"$UV" pip install --python "$PY" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    "vllm==0.18.0" "torch==2.10.0+cu128" "torchaudio==2.10.0+cu128" >> "$LOG" 2>&1 \
    || echo "PIP_FAILED" >> "$LOG"

"$PY" - <<'PY' >> "$LOG" 2>&1
import torch
print("python", __import__("sys").version)
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
import vllm
print("vllm", vllm.__version__)
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1
open("/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/logs/qwen_env_ok", "w").write("ok")
PY
echo "=== setup(uv) done $(date -u +%T) ===" >> "$LOG"
