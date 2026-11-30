#!/bin/bash
# 在 8 卡调试 worker 上把 Qwen3.8 推理环境同步到仓库 .venv，并起 vLLM 服务。
# 用法（在 worker 上执行）：bash data_process/setup_qwen_env.sh
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
LOG=$M/tmp/logs/qwen_setup.log
mkdir -p "$M/tmp/logs"
echo "=== setup start $(date -u +%T) host=$(hostname) ===" >> "$LOG"

python3 --version >> "$LOG" 2>&1
nvidia-smi -L | head -8 >> "$LOG" 2>&1

# 1) 重建 .venv（保留 system-site-packages，供 CTR 等脚本复用）
VENV=$M/.venv
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c "import sys" >/dev/null 2>&1; then
  rm -rf "$VENV"
  python3 -m venv --system-site-packages "$VENV" >> "$LOG" 2>&1 || \
    python3 -m venv --system-site-packages --without-pip "$VENV" >> "$LOG" 2>&1
fi
PY=$VENV/bin/python
echo "PY=$PY" >> "$LOG"

# 2) 安装 vLLM 0.18 + torch 2.10 cu128（CUDA 12.x，适配 12.4 驱动）
if ! "$PY" -c "import vllm, torch; assert torch.__version__.startswith('2.10')" >/dev/null 2>&1; then
  echo "installing vllm 0.18 + torch 2.10 cu128 ..." >> "$LOG"
  python3 -m pip --python "$PY" install --no-compile --upgrade \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      "vllm==0.18.0" "torch==2.10.0+cu128" "torchaudio==2.10.0+cu128" \
      >> "$LOG" 2>&1 || echo "PIP_FAILED" >> "$LOG"
fi

# 3) 验证
"$PY" - <<'PY' >> "$LOG" 2>&1
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
import vllm
print("vllm", vllm.__version__)
assert torch.cuda.is_available() and torch.cuda.device_count() >= 8
open("/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/logs/qwen_env_ok", "w").write("ok")
PY

echo "=== env ready $(date -u +%T) ===" >> "$LOG"
