#!/bin/bash
# Hard-example mining on top of the best fusion/encoder from the fusion sweep.
#   control   : best fusion/encoder, no hard mining
#   hard_pair : focal weighting on misordered within-carousel pairs
#   hard_neg  : in-batch same-l2 / different-campaign hard negatives
#   hard_both : both
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
C=$M/code/reward/relevance
cd "$M"
BASE=$M/tmp/benchmark/20261001_20261030_feed
FUSION=${FUSION:-attn}
CLIP_NAME=${CLIP_NAME:-openai/clip-vit-large-patch14}
BG=${BG:-16}
GA=${GA:-1}

RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/tmp/output/${RUN_ID}_relevance_clip_hard
OUT=$RD/runs
mkdir -p "$RD" "$OUT"
PLOG=$RD/probe.log
export PLOG
echo "=== relevance CLIP hard mining $RUN_ID fusion=$FUSION clip=$CLIP_NAME bg=$BG ga=$GA ===" >> "$PLOG"

export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=16

bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1
PORT=${ARNOLD_WORKER_0_PORT%%,*}
[ -n "${PORT:-}" ] && { python3 -m http.server "$PORT" >/dev/null 2>&1 & echo "keepalive $PORT" >> "$PLOG"; }

VENV_PY=$M/.venv/bin/python
pick_py() {
  for p in "$VENV_PY" python3; do
    if timeout 180 "$p" -c 'import torch, numpy, transformers' >/dev/null 2>&1; then echo "$p"; return 0; fi
  done
  echo python3
}
PY=$(pick_py)
echo "PY=$PY" >> "$PLOG"

PEFTDIR=$M/tmp/env/pylibs/peft_$(python3 -c 'import sys;print(f"py{sys.version_info.major}{sys.version_info.minor}")')
if ! PYTHONPATH=$PEFTDIR "$PY" -c 'import peft' >/dev/null 2>&1; then
  echo "installing peft -> $PEFTDIR" >> "$PLOG"
  python3 -m pip install --target "$PEFTDIR" --no-deps \
      "peft==0.11.1" "accelerate==0.30.1" "safetensors>=0.4.0" "psutil" "tqdm" \
      "packaging" "PyYAML" \
      >> "$RD/pip.log" 2>&1 || echo "PIP_PEFT_FAILED" >> "$PLOG"
fi
export PYTHONPATH=$PEFTDIR:${PYTHONPATH:-}

"$PY" - <<PYDIAG >> "$PLOG" 2>&1
import os, json, torch, transformers
from transformers import CLIPModel, CLIPProcessor
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("transformers", transformers.__version__)
try:
    import peft; print("peft", peft.__version__)
except Exception as e:
    print("peft import failed:", repr(e))
m = CLIPModel.from_pretrained("$CLIP_NAME", local_files_only=True)
p = CLIPProcessor.from_pretrained("$CLIP_NAME", local_files_only=True)
print("clip ok", "$CLIP_NAME", "projection_dim", m.config.projection_dim)
base = "$BASE/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash"
for f in ("carousel_query_gen_train_res.json", "carousel_query_gen_train_scores.json",
          "carousel_query_gen_res.json", "carousel_query_gen_scores.json",
          "carousel_query_train_ids_url_disjoint_p50.json"):
    p = os.path.join(base, f)
    print(f, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else 0)
img = "$M/tmp/cache/data/images"
print("image dir", os.path.isdir(img), len(os.listdir(img)) if os.path.isdir(img) else 0)
assert torch.cuda.is_available()
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG

if ! grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "diag FAILED" >> "$PLOG"; exit 0
fi

( sleep 1800; pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true ) &

CFG="$M/code/reward/relevance/config/relevance_rm_hard.yaml"
COMMON="--batch-groups $BG --grad-accum $GA --fusion $FUSION --clip-name $CLIP_NAME"

run() {
  local name=$1; shift
  echo "$(date -u +%T) start $name" >> "$PLOG"
  "$PY" -m code.reward.relevance.train.train_relevance_rm --config "$CFG" --run-name "$name" --out-dir "$OUT" $COMMON "$@" \
      2>&1 | tee "$RD/train_$name.txt"
  local rc=${PIPESTATUS[0]}
  echo "$(date -u +%T) done $name exit=$rc" >> "$PLOG"
  return $rc
}

SMOKE="--max-train-groups 80 --max-val-groups 20 --epochs 1 --batch-groups 4 --max-images 2 --num-workers 0"
run smoke_hard $SMOKE \
  || { echo "SMOKE_FAILED smoke_hard" >> "$PLOG"; exit 1; }

run control   --hard-pair-gamma 0.0 --lambda-hard 0.0 || { echo "RUN_FAILED control" >> "$PLOG"; exit 1; }
run hard_pair --lambda-hard 0.0 \
  || { echo "RUN_FAILED hard_pair" >> "$PLOG"; exit 1; }
run hard_neg  --hard-pair-gamma 0.0 \
  || { echo "RUN_FAILED hard_neg" >> "$PLOG"; exit 1; }
run hard_both \
  || { echo "RUN_FAILED hard_both" >> "$PLOG"; exit 1; }

"$PY" -m code.reward.relevance.eval.summarize_fusion --runs-dir "$OUT" --control control \
  --out-json "$OUT/hard_summary.json" 2>&1 | tee "$RD/hard_summary.txt"
echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
