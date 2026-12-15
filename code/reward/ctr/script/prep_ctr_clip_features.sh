#!/bin/bash
# 离线抽取 CLIP 特征：只做特征，不训练。
# 产物直接落到数据目录:
#   tmp/benchmark/20261001_20261030_feed/feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz
#   tmp/benchmark/20261001_20261030_feed/feature/20261104_image_embedding_clip-L14/text_emb_l14.npz
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
C=$M/code/reward/ctr
RUN_ID=$(date -u +%Y%m%dT%H%M%S)
RD=$M/tmp/output/_runtime_logs/arnold_clipfeat_$RUN_ID
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG
echo "=== clip feature build $RUN_ID host=$(hostname) ===" >> "$PLOG"

export HF_HOME=$M/tmp/env/hf_cache
export TRANSFORMERS_CACHE=$M/tmp/env/hf_cache
export NCCL_NET_PLUGIN=none

VENV_PY=$M/.venv/bin/python
if [ ! -x "$VENV_PY" ] || ! timeout 60 "$VENV_PY" -c 'import numpy' >/dev/null 2>&1; then
  rm -rf "$M/.venv"; python3 -m venv --without-pip --system-site-packages "$M/.venv" >> "$PLOG" 2>&1 || true
fi
pick_py() {
  for p in "$VENV_PY" python3; do
    if timeout 180 "$p" -c 'import torch, numpy' >/dev/null 2>&1; then echo "$p"; return 0; fi
  done
  echo python3
}
PY=$(pick_py)
echo "PY=$PY" >> "$PLOG"

bash "$C/script/launch_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1
PORT=${ARNOLD_WORKER_0_PORT%%,*}
[ -n "${PORT:-}" ] && { "$PY" -m http.server "$PORT" >/dev/null 2>&1 & echo "keepalive $PORT" >> "$PLOG"; }

"$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available()
base="/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent"
print("images dir exists", os.path.isdir(f"{base}/tmp/cache/data/images"))
open(os.environ["PLOG"],"a").write("DIAG_OK\n")
PYDIAG

if ! grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "diag FAILED" >> "$PLOG"; exit 0
fi

BIG=$M/tmp/benchmark/20261001_20261030_feed/base_data/feed_pairs_all_v2_with_img_url.csv
OUT=$M/tmp/benchmark/20261001_20261030_feed

echo "$(date -u +%T) [feat] encoding missing awemes" >> "$PLOG"
CTR_CLIP_MODEL=openai/clip-vit-large-patch14 \
  "$PY" "$C/data/prepare_data.py" --pairs-csv "$BIG" --skip-fetch --only-missing --workers 24 \
        --vision-emb-name vision_emb_l14 --text-emb-name text_emb_l14 \
        >> "$RD/encode.txt" 2>&1
echo "$(date -u +%T) [feat] encode exit=$?" >> "$PLOG"

# 特征落盘到数据目录
cp -f "$M/tmp/cache/data/vision_emb_l14.npz" "$OUT/embedding/vision_emb_l14.npz"
cp -f "$M/tmp/cache/data/text_emb_l14.npz" "$OUT/embedding/text_emb_l14.npz"
ls -lh "$OUT/embedding/vision_emb_l14.npz" "$OUT/embedding/text_emb_l14.npz" >> "$PLOG" 2>&1

"$PY" - <<'PYSUM' >> "$PLOG" 2>&1
import numpy as np, os
out="/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/benchmark/20261001_20261030_feed"
for f in ("vision_emb_l14.npz","text_emb_l14.npz"):
    with np.load(os.path.join(out, "embedding", f)) as z:
        print(f, len(z.files))
PYSUM
echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
