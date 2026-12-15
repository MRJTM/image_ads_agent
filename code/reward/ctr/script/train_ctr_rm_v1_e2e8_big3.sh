#!/bin/bash
# E2–E8 批量实验：SigLIP 特征 + 文本布局 + 结构变体 + 组合
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
C=$M/code/reward/ctr
RUN_ID=$(date -u +%Y%m%dT%H%M%S)
RD=$M/tmp/output/_runtime_logs/arnold_big3_$RUN_ID
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG
echo "=== ctr_rm bigdata3 run $RUN_ID host=$(hostname) ===" >> "$PLOG"

export HF_HOME=$M/tmp/env/hf_cache
export TRANSFORMERS_CACHE=$M/tmp/env/hf_cache
export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=16

VENV_PY=$M/.venv/bin/python
if [ ! -x "$VENV_PY" ] || ! timeout 60 "$VENV_PY" -c 'import numpy' >/dev/null 2>&1; then
  echo "venv rebuild" >> "$PLOG"
  rm -rf "$M/.venv"
  python3 -m venv --without-pip --system-site-packages "$M/.venv" >> "$PLOG" 2>&1 || true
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

# SigLIP 依赖（目标目录按当前 python 版本装，只装一次）
SIGDIR=$M/tmp/env/pylibs/siglip_$(python3 -c 'import sys;print(f"py{sys.version_info.major}{sys.version_info.minor}")')
if ! PYTHONPATH=$SIGDIR "$PY" -c "import transformers, sentencepiece; assert hasattr(transformers,'SiglipModel')" >/dev/null 2>&1; then
  echo "installing transformers 4.44 + sentencepiece -> $SIGDIR" >> "$PLOG"
  python3 -m pip install --target "$SIGDIR" "transformers==4.44.2" sentencepiece >> "$RD/pip.log" 2>&1 || echo "PIP_FAILED" >> "$PLOG"
fi
# 关键：--target 会带进 numpy 2.x，和镜像里的 torch 2.4 不兼容（_ARRAY_API），删掉让它回落到系统 numpy 1.x
rm -rf "$SIGDIR"/numpy "$SIGDIR"/numpy-*.dist-info "$SIGDIR"/numpy.libs

"$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, numpy as np, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available()
base="/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/cache/data"
for f in ("vision_emb.npz","vision_emb_l14.npz","text_layout.npz","image_stats.npz"):
    print(f, os.path.exists(os.path.join(base,f)))
open(os.environ["PLOG"],"a").write("DIAG_OK\n")
PYDIAG

if ! grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "diag FAILED" >> "$PLOG"; exit 0
fi

run() {  # run <name> <extra args...>
  local name=$1; shift
  echo "$(date -u +%T) start $name" >> "$PLOG"
  "$PY" "$C/train/train_ctr_rm_v1.py" --run-name "$name" --epochs 20 --batch 256 --eval-every 25 --lr 0.001 "$@" \
      2>&1 | tee "$RD/train_$name.txt"
  echo "$(date -u +%T) done $name exit=${PIPESTATUS[0]}" >> "$PLOG"
}

# 1) SigLIP 特征（GPU 编码，写独立缓存）
echo "$(date -u +%T) [siglip] encode" >> "$PLOG"
PYTHONPATH=$SIGDIR CTR_CLIP_MODEL=google/siglip-base-patch16-224 \
  "$PY" "$C/data/prepare_data.py" --skip-images --skip-fetch --workers 16 \
        --vision-emb-name vision_emb_siglip --text-emb-name text_emb_siglip \
        >> "$RD/encode_siglip.txt" 2>&1
echo "$(date -u +%T) [siglip] encode exit=$?" >> "$PLOG"

BIG=$M/tmp/benchmark/20261001_20261030_feed/base_data/feed_pairs_all_v2_with_img_url.csv
echo "$(date -u +%T) [big] prepare images/features" >> "$PLOG"
CTR_CLIP_MODEL=openai/clip-vit-large-patch14 \
  "$PY" "$C/data/prepare_data.py" --pairs-csv "$BIG" --skip-fetch --only-missing --workers 32 \
        --vision-emb-name vision_emb_l14 --text-emb-name text_emb_l14 \
        >> "$RD/prepare_big.txt" 2>&1
echo "$(date -u +%T) [big] prepare exit=$?" >> "$PLOG"

run big3_v1_pool --pairs-csv "$BIG" --vision-emb vision_emb_l14.npz --text-emb text_emb_l14.npz --vision-dim 768 --text-dim 768 --split-date 20261027 --max-eval 20000
run big3_v1_transformer --pairs-csv "$BIG" --vision-emb vision_emb_l14.npz --text-emb text_emb_l14.npz --vision-dim 768 --text-dim 768 --vision-arch transformer --split-date 20261027 --max-eval 20000
OLD=$M/tmp/benchmark/20261001_20261030_feed/base_data/feed_pairs_sampled_v2.csv
run big3_old_transformer --pairs-csv "$OLD" --vision-emb vision_emb_l14.npz --text-emb text_emb_l14.npz --vision-dim 768 --text-dim 768 --vision-arch transformer --split-date 20261027 --max-eval 20000
echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
