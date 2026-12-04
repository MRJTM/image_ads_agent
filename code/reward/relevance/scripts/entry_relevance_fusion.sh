#!/bin/bash
# Multi-image fusion + encoder comparison for the CLIP relevance model.
# Control: max-cos late interaction (CLIP-L/14). Variants: mean / MLP / query-
# conditioned attention, plus LAION CLIP-ViT-H/14 as an encoder swap.
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
C=$M/code/reward/relevance
BASE=$M/tmp/benchmark/carousel_reward/20261001_20261030_feed
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/outputs/${RUN_ID}_relevance_clip_fusion
OUT=$RD/runs
mkdir -p "$RD" "$OUT"
PLOG=$RD/probe.log
export PLOG
echo "=== relevance CLIP fusion $RUN_ID host=$(hostname) ===" >> "$PLOG"

export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=16

# Must start before heavy imports: platform reclaims pods with idle GPUs.
bash "$M/code/reward/ctr/scripts/start_gpu_heartbeat.sh" 1 "$RD" >> "$PLOG" 2>&1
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

PEFTDIR=$M/tmp/pylibs/peft_$(python3 -c 'import sys;print(f"py{sys.version_info.major}{sys.version_info.minor}")')
if ! PYTHONPATH=$PEFTDIR "$PY" -c 'import peft' >/dev/null 2>&1; then
  echo "installing peft -> $PEFTDIR" >> "$PLOG"
  python3 -m pip install --target "$PEFTDIR" --no-deps \
      "peft==0.11.1" "accelerate==0.30.1" "safetensors>=0.4.0" "psutil" "tqdm" \
      "packaging" "PyYAML" \
      >> "$RD/pip.log" 2>&1 || echo "PIP_PEFT_FAILED" >> "$PLOG"
fi
export PYTHONPATH=$PEFTDIR:${PYTHONPATH:-}

L14=openai/clip-vit-large-patch14
H14=laion/CLIP-ViT-H-14-laion2B-s32B-b79K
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
for name in ("$L14", "$H14"):
    m = CLIPModel.from_pretrained(name, local_files_only=True)
    p = CLIPProcessor.from_pretrained(name, local_files_only=True)
    print("clip ok", name, "projection_dim", m.config.projection_dim)
base = "$BASE/carousel_query"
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

# Training keeps the GPU busy; stop the heartbeat after warm-up.
( sleep 1800; pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true ) &

TRAIN=$BASE/carousel_query/carousel_query_gen_train_res.json
TRAIN_SCORES=$BASE/carousel_query/carousel_query_gen_train_scores.json
VAL=$BASE/carousel_query/carousel_query_gen_res.json
VAL_SCORES=$BASE/carousel_query/carousel_query_gen_scores.json
IDS50=$BASE/carousel_query/carousel_query_train_ids_url_disjoint_p50.json

COMMON="--train-json $TRAIN --train-scores-json $TRAIN_SCORES --val-json $VAL --val-scores-json $VAL_SCORES --train-ids-file $IDS50 --batch-groups 8 --grad-accum 1 --max-images 4 --eval-max-images 8 --num-workers 8 --select-metric pairwise --amp --mode lora --lr 1e-4 --lambda-pair 0.5 --lambda-list 0.2 --epochs 2"

run() {  # run <name> <extra args...>
  local name=$1; shift
  echo "$(date -u +%T) start $name" >> "$PLOG"
  "$PY" "$C/train_clip_finetune.py" --run-name "$name" --out-dir "$OUT" $COMMON "$@" \
      2>&1 | tee "$RD/train_$name.txt"
  local rc=${PIPESTATUS[0]}
  echo "$(date -u +%T) done $name exit=$rc" >> "$PLOG"
  return $rc
}

# Smoke the new code paths / H14 load before spending GPU time.
SMOKE="--max-train-groups 50 --max-val-groups 20 --epochs 1 --batch-groups 2 --max-images 2 --num-workers 0"
for spec in "smoke_l14_max --fusion max" "smoke_l14_mean --fusion mean" \
            "smoke_l14_mlp --fusion mlp" "smoke_l14_attn --fusion attn"; do
  set -- $spec
  run "$1" "${@:2}" $SMOKE || { echo "SMOKE_FAILED $1" >> "$PLOG"; exit 1; }
done
run smoke_h14_max --clip-name "$H14" --fusion max --batch-groups 2 $SMOKE \
  || { echo "SMOKE_FAILED smoke_h14_max" >> "$PLOG"; exit 1; }
run smoke_h14_attn --clip-name "$H14" --fusion attn --batch-groups 2 $SMOKE \
  || { echo "SMOKE_FAILED smoke_h14_attn" >> "$PLOG"; exit 1; }

# Main comparison: 50% URL-disjoint x 2 epochs, full design loss.
run max_l14  --fusion max  --eval-baseline || { echo "RUN_FAILED max_l14" >> "$PLOG"; exit 1; }
run mean_l14 --fusion mean                  || { echo "RUN_FAILED mean_l14" >> "$PLOG"; exit 1; }
run mlp_l14  --fusion mlp                   || { echo "RUN_FAILED mlp_l14" >> "$PLOG"; exit 1; }
run attn_l14 --fusion attn                  || { echo "RUN_FAILED attn_l14" >> "$PLOG"; exit 1; }
run max_h14  --clip-name "$H14" --fusion max  --batch-groups 4 --grad-accum 2 \
  || { echo "RUN_FAILED max_h14" >> "$PLOG"; exit 1; }
run attn_h14 --clip-name "$H14" --fusion attn --batch-groups 4 --grad-accum 2 \
  || { echo "RUN_FAILED attn_h14" >> "$PLOG"; exit 1; }

"$PY" "$C/summarize_fusion.py" --runs-dir "$OUT" --control max_l14 \
  --out-json "$OUT/fusion_summary.json" 2>&1 | tee "$RD/fusion_summary.txt"
echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
