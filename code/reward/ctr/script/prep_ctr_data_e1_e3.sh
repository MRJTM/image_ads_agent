#!/bin/bash
# E1（CLIP-L/14 编码器）+ E3（低层图像统计）联合实验：
#   1) 用 L/14 重算视觉/文本特征（写入独立缓存，不覆盖基线）
#   2) 用 L/14 特征训练一版
#   3) 用原 B/32 特征 + 14 维图像统计训练一版
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_ID=$(date -u +%Y%m%dT%H%M%S)
RD=$M/code/reward/ctr/runs/arnold_e1e3_$RUN_ID
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG
echo "=== ctr_rm E1/E3 run $RUN_ID host=$(hostname) ===" >> "$PLOG"

# 模型缓存放共享盘，避免每个任务重新下载
export HF_HOME=$M/tmp/env/hf_cache
export TRANSFORMERS_CACHE=$M/tmp/env/hf_cache
export CTR_CLIP_MODEL=openai/clip-vit-large-patch14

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

bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1

PORT=${ARNOLD_WORKER_0_PORT%%,*}
[ -n "${PORT:-}" ] && { "$PY" -m http.server "$PORT" >/dev/null 2>&1 & echo "keepalive on $PORT" >> "$PLOG"; }

export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=16

"$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, sys, numpy as np, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devs", torch.cuda.device_count())
assert torch.cuda.is_available(), "no cuda"
base="/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/cache/data"
for f in ("aweme_urls.json", "image_stats.npz", "vision_emb.npz"):
    p=os.path.join(base,f); print(f, os.path.exists(p))
print("HF_HOME", os.environ.get("HF_HOME"))
from transformers import CLIPModel
name=os.environ.get("CTR_CLIP_MODEL")
m=CLIPModel.from_pretrained(name)
print("clip ok", m.config.vision_config.projection_dim)
open(os.environ["PLOG"],"a").write("DIAG_OK\n")
PYDIAG

if grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "$(date -u +%T) diag passed" >> "$PLOG"

  echo "$(date -u +%T) [E1] encoding features with L/14" >> "$PLOG"
  "$PY" "$M/code/reward/ctr/data/prepare_data.py" --skip-images --workers 16 \
      --vision-emb-name vision_emb_l14 --text-emb-name text_emb_l14 \
      2>&1 | tee "$RD/encode_l14.txt"
  echo "$(date -u +%T) [E1] encode exit=${PIPESTATUS[0]}" >> "$PLOG"

  echo "$(date -u +%T) [E1] train with L/14" >> "$PLOG"
  "$PY" "$M/code/reward/ctr/train/train_ctr_rm_v1.py" --run-name e1_clip_l14 \
      --vision-emb vision_emb_l14.npz --text-emb text_emb_l14.npz \
      --vision-dim 768 --text-dim 768 \
      --epochs 20 --batch 256 --eval-every 25 --lr 0.001 \
      2>&1 | tee "$RD/train_e1.txt"
  echo "$(date -u +%T) [E1] exit=${PIPESTATUS[0]}" >> "$PLOG"

  echo "$(date -u +%T) [E3] train with image stats" >> "$PLOG"
  "$PY" "$M/code/reward/ctr/train/train_ctr_rm_v1.py" --run-name e3_image_stats --image-stats \
      --epochs 20 --batch 256 --eval-every 25 --lr 0.001 \
      2>&1 | tee "$RD/train_e3.txt"
  echo "$(date -u +%T) [E3] exit=${PIPESTATUS[0]}" >> "$PLOG"
else
  echo "$(date -u +%T) diag FAILED -> skip" >> "$PLOG"
fi
