#!/bin/bash
# arnold 正式任务入口：diag-first + 每次 RUN 隔离 + GPU 心跳先行。
# 结构照 merlin-formal-task skill 的 entry_diag_first_iso.sh.tpl。
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_ID=$(date -u +%Y%m%dT%H%M%S)
RD=$M/code/reward/ctr/runs/arnold_$RUN_ID
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG

echo "=== ctr_rm arnold run $RUN_ID host=$(hostname) ===" >> "$PLOG"

# 1) 选解释器：优先项目内持久化 venv（.venv），其次镜像自带 python3
VENV_PY=$M/.venv/bin/python
if [ ! -x "$VENV_PY" ] || ! timeout 60 "$VENV_PY" -c 'import numpy' >/dev/null 2>&1; then
  echo "venv missing or broken -> rebuilding $M/.venv" >> "$PLOG"
  rm -rf "$M/.venv"
  python3 -m venv --without-pip --system-site-packages "$M/.venv" >> "$PLOG" 2>&1 || true
fi
pick_py() {
  for p in "$VENV_PY" python3 /mnt/bn/genai-global-apply-ml/zhijie/code/algo/mayi-vla/.venv/bin/python; do
    if timeout 180 "$p" -c 'import torch, numpy' >/dev/null 2>&1; then
      echo "$p"; return 0
    fi
  done
  echo python3
}
PY=$(pick_py)
echo "PY=$PY" >> "$PLOG"
export PYTHON_BIN="$PY"

# 2) GPU 心跳最先起（抢在 import/加载之前）
bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1

# 3) 端口保活（平台健康探测；ARNOLD_WORKER_0_PORT 可能是逗号列表）
PORT=${ARNOLD_WORKER_0_PORT%%,*}
if [ -n "${PORT:-}" ]; then
  "$PY" -m http.server "$PORT" >/dev/null 2>&1 &
  echo "keepalive on $PORT" >> "$PLOG"
fi

# 4) NCCL 简化（单卡训练用不到，保留以防镜像注入）
export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=16

# 5) diag：torch+cuda、数据缓存、模型前向，一次跑通才算 OK
"$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, sys, numpy as np
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devs", torch.cuda.device_count())
assert torch.cuda.is_available(), "no cuda"
sys.path.insert(0, "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent")
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1
from code.reward.ctr.data.dataset import STRUCT_DIM

vis = np.load("/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/cache/data/vision_emb.npz")
print("vision_emb entries", len(vis.files))
txt = np.load("/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/cache/data/text_emb.npz")
print("text_emb entries", len(txt.files))

dev = "cuda"
m = CTRRewardModelV1(struct_dim=STRUCT_DIM).to(dev)
x = torch.randn(2, 8, 512, device=dev)
mask = torch.ones(2, 8, dtype=torch.bool, device=dev)
t = torch.randn(2, 512, device=dev)
s = torch.randn(2, STRUCT_DIM, device=dev)
out = m.score(x, mask, t, t, s)
print("forward ok", tuple(out.shape))
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG

# 6) 诊断通过才接力正式训练
if grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "$(date -u +%T) diag passed -> training (run_$RUN_ID)" >> "$PLOG"
  "$PY" "$M/code/reward/ctr/train/train_ctr_rm_v1.py" \
      --run-name full_v1 --epochs 20 --batch 256 --eval-every 25 --lr 0.001 \
      2>&1 | tee "$RD/train_log.txt"
  rc=${PIPESTATUS[0]}
  echo "$(date -u +%T) train exit=$rc" >> "$PLOG"
else
  echo "$(date -u +%T) diag FAILED -> skip training" >> "$PLOG"
fi
