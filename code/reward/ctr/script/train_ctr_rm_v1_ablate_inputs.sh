#!/bin/bash
# 特征消融入口：同一份数据、同一超参，分别只保留 视觉 / 结构化 / 文本 三路输入。
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_ID=$(date -u +%Y%m%dT%H%M%S)
RD=$M/code/reward/ctr/runs/arnold_split_$RUN_ID
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG
echo "=== ctr_rm split_diag run $RUN_ID host=$(hostname) ===" >> "$PLOG"

# 项目内持久化 venv：优先复用 .venv，缺失时就地创建（--system-site-packages 继承镜像里的 torch）
VENV_PY=$M/.venv/bin/python
if [ ! -x "$VENV_PY" ] || ! timeout 60 "$VENV_PY" -c 'import numpy' >/dev/null 2>&1; then
  echo "venv missing or broken -> rebuilding $M/.venv" >> "$PLOG"
  rm -rf "$M/.venv"
  python3 -m venv --without-pip --system-site-packages "$M/.venv" >> "$PLOG" 2>&1 || true
fi
pick_py() {
  for p in "$VENV_PY" python3 /mnt/bn/genai-global-apply-ml/zhijie/code/algo/mayi-vla/.venv/bin/python; do
    if timeout 180 "$p" -c 'import torch, numpy' >/dev/null 2>&1; then echo "$p"; return 0; fi
  done
  echo python3
}
PY=$(pick_py)
echo "PY=$PY" >> "$PLOG"
export PYTHON_BIN="$PY"

bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1

PORT=${ARNOLD_WORKER_0_PORT%%,*}
if [ -n "${PORT:-}" ]; then
  "$PY" -m http.server "$PORT" >/dev/null 2>&1 &
  echo "keepalive on $PORT" >> "$PLOG"
fi

export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=16

"$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, sys, numpy as np, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devs", torch.cuda.device_count())
assert torch.cuda.is_available(), "no cuda"
sys.path.insert(0, "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent")
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1
from code.reward.ctr.data.dataset import STRUCT_DIM
vis = np.load("/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/cache/data/vision_emb.npz")
print("vision_emb entries", len(vis.files))
m = CTRRewardModelV1(struct_dim=STRUCT_DIM).to("cuda")
x = torch.randn(2, 8, 512, device="cuda"); mask = torch.ones(2, 8, dtype=torch.bool, device="cuda")
t = torch.randn(2, 512, device="cuda"); s = torch.randn(2, STRUCT_DIM, device="cuda")
print("forward ok", tuple(m.score(x, mask, t, t, s).shape))
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG

if grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "$(date -u +%T) diag passed -> split diagnostics" >> "$PLOG"
  for MODE in time random campaign; do
    echo "$(date -u +%T) start split=$MODE" >> "$PLOG"
    "$PY" "$M/code/reward/ctr/train/train_ctr_rm_v1.py" \
        --run-name "diag_$MODE" --split-mode "$MODE" \
        --epochs 20 --batch 256 --eval-every 25 --lr 0.001 \
        2>&1 | tee "$RD/train_log_$MODE.txt"
    echo "$(date -u +%T) done split=$MODE exit=${PIPESTATUS[0]}" >> "$PLOG"
  done
else
  echo "$(date -u +%T) diag FAILED -> skip ablation" >> "$PLOG"
fi
