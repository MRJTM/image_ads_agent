#!/bin/bash
# E9：按图片顺序抽取 OCR（每图文本 + 统计 + CLIP 文本向量），然后训练带 OCR 分支的 CTR RM。
# 产物落到数据目录：
#   tmp/benchmark/20261001_20261030_feed/feature/20261106_ocr_rapidocr-1.4.4/ocr_lines.jsonl
#   tmp/benchmark/20261001_20261030_feed/feature/20261106_ocr_rapidocr-1.4.4/ocr_image_stats.npz
#   tmp/benchmark/20261001_20261030_feed/feature/20261106_ocr_rapidocr-1.4.4/ocr_emb_l14.npz
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
C=$M/code/reward/ctr
RUN_ID=$(date -u +%Y%m%dT%H%M%S)
RD=$M/tmp/output/_runtime_logs/arnold_ocr_$RUN_ID
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG
echo "=== ctr_rm ocr run $RUN_ID host=$(hostname) ===" >> "$PLOG"

export HF_HOME=$M/tmp/env/hf_cache
export TRANSFORMERS_CACHE=$M/tmp/env/hf_cache
export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=4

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

# 1) 心跳最先起，避免 GPU 空转被回收
bash "$C/script/launch_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1
PORT=${ARNOLD_WORKER_0_PORT%%,*}
[ -n "${PORT:-}" ] && { "$PY" -m http.server "$PORT" >/dev/null 2>&1 & echo "keepalive $PORT" >> "$PLOG"; }

# 2) OCR 运行时（只装一次；--target 会带进 numpy 2.x，删掉回落到系统 numpy 1.x）
OCRDIR=$M/tmp/env/pylibs/ocr_$(python3 -c 'import sys;print(f"py{sys.version_info.major}{sys.version_info.minor}")')
if ! PYTHONPATH=$OCRDIR "$PY" -c "import rapidocr_onnxruntime" >/dev/null 2>&1; then
  echo "installing rapidocr -> $OCRDIR" >> "$PLOG"
  # opencv-python 依赖 libGL（镜像里没有），必须用 headless 版本；--no-deps 防止它被自动拉进来
  python3 -m pip install --target "$OCRDIR" --no-deps "rapidocr_onnxruntime==1.4.4" >> "$RD/pip.log" 2>&1
  python3 -m pip install --target "$OCRDIR" "onnxruntime==1.19.2" "opencv-python-headless" \
      "Pillow" "pyclipper" "PyYAML" "shapely" "six" "tqdm" >> "$RD/pip.log" 2>&1 || echo "PIP_FAILED" >> "$PLOG"
fi
rm -rf "$OCRDIR"/numpy "$OCRDIR"/numpy-*.dist-info "$OCRDIR"/numpy.libs

# 3) 诊断：GPU、图片、OCR 依赖
PYTHONPATH=$OCRDIR "$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, numpy as np, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available()
base = "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent"
img = os.path.join(base, "tmp/cache/data/images")
n = len(os.listdir(img))
print("images dir", img, "carousels", n)
assert n > 30000
import onnxruntime, rapidocr_onnxruntime
print("onnxruntime", onnxruntime.__version__, onnxruntime.get_available_providers())
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG

if ! grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "diag FAILED" >> "$PLOG"; exit 0
fi

BIG=$M/tmp/benchmark/20261001_20261030_feed/base_data/feed_pairs_all_v2_with_img_url.csv
OUT=$M/tmp/benchmark/20261001_20261030_feed
OCR_OUT=$OUT/ocr
JSONL=$OCR_OUT/ocr_lines.jsonl

# 4) OCR 抽取（CPU 多进程；每 worker 单线程避免抢核）
echo "$(date -u +%T) [ocr] extract start" >> "$PLOG"
PYTHONPATH=$OCRDIR "$PY" "$C/data/prepare_ocr_gpu.py" extract \
    --images-dir "$M/tmp/cache/data/images" \
    --out-jsonl "$JSONL" --pairs-csv "$BIG" \
    --workers 18 --threads 1 >> "$RD/ocr_extract.log" 2>&1
echo "$(date -u +%T) [ocr] extract exit=$?" >> "$PLOG"
tail -3 "$RD/ocr_extract.log" >> "$PLOG" 2>&1

# 5) 特征：每图统计 + CLIP-L/14 文本向量（GPU）
echo "$(date -u +%T) [ocr] features start" >> "$PLOG"
"$PY" "$C/data/prepare_ocr_gpu.py" features \
    --ocr-jsonl "$JSONL" --out-dir "$OCR_OUT" \
    --model openai/clip-vit-large-patch14 --batch 256 \
    --images-dir "$M/tmp/cache/data/images" >> "$RD/ocr_features.log" 2>&1
echo "$(date -u +%T) [ocr] features exit=$?" >> "$PLOG"
tail -4 "$RD/ocr_features.log" >> "$PLOG" 2>&1

if [ ! -f "$OCR_OUT/ocr_emb_l14.npz" ] || [ ! -f "$OCR_OUT/ocr_image_stats.npz" ]; then
  echo "OCR FEATURES MISSING, skip training" >> "$PLOG"; exit 0
fi

"$PY" - <<'PYSUM' >> "$PLOG" 2>&1
import numpy as np, os
out = "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/benchmark/20261001_20261030_feed"
e = np.load(os.path.join(out, "ocr", "ocr_emb_l14.npz"))
s = np.load(os.path.join(out, "ocr", "ocr_image_stats.npz"))
n_img = sum(e[k].shape[0] for k in e.files)
n_text = sum(int((np.abs(e[k]).sum(1) > 0).sum()) for k in e.files)
print(f"ocr carousels={len(e.files)} images={n_img} with_text={n_text} ({n_text/max(1,n_img):.1%})")
print("stats dim", s[list(s.files)[0]].shape)
PYSUM

# 6) 训练：和 big5_v1_pool 完全同 setting，只多 OCR 分支
run() {
  local name=$1; shift
  echo "$(date -u +%T) start $name" >> "$PLOG"
  "$PY" "$C/train/train_ctr_rm_v1.py" --run-name "$name" --epochs 20 --batch 256 --eval-every 25 --lr 0.001 \
      --pairs-csv "$BIG" --vision-emb "$OUT/embedding/vision_emb_l14.npz" --text-emb "$OUT/embedding/text_emb_l14.npz" \
      --vision-dim 768 --text-dim 768 --split-date 20261027 --max-eval 20000 "$@" \
      2>&1 | tee "$RD/train_$name.txt"
  echo "$(date -u +%T) done $name exit=${PIPESTATUS[0]}" >> "$PLOG"
}

run big6_ocr_pool --use-ocr --ocr-arch pool_pos
run big6_ocr_nopos --use-ocr --ocr-arch pool
echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
