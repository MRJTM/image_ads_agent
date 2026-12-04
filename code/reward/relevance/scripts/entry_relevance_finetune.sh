#!/bin/bash
# CLIP-L/14 relevance fine-tune on arnold: LoRA vs full + loss-weight grid.
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
C=$M/code/reward/relevance
BASE=$M/tmp/benchmark/carousel_reward/20261001_20261030_feed
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/outputs/${RUN_ID}_relevance_clip_v12
OUT=$RD/runs
mkdir -p "$RD" "$OUT"
PLOG=$RD/probe.log
export PLOG
echo "=== relevance CLIP fine-tune $RUN_ID host=$(hostname) ===" >> "$PLOG"

# CLIP-L/14 lives in the shared HF cache at the volume root (not $M/tmp/hf_cache).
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

# peft may be absent from the base image. Install it (and accelerate) into a
# shared target dir without pulling newer torch/transformers/numpy.
PEFTDIR=$M/tmp/pylibs/peft_$(python3 -c 'import sys;print(f"py{sys.version_info.major}{sys.version_info.minor}")')
if ! PYTHONPATH=$PEFTDIR "$PY" -c 'import peft' >/dev/null 2>&1; then
  echo "installing peft -> $PEFTDIR" >> "$PLOG"
  python3 -m pip install --target "$PEFTDIR" --no-deps \
      "peft==0.11.1" "accelerate==0.30.1" "safetensors>=0.4.0" "psutil" "tqdm" \
      "packaging" "PyYAML" \
      >> "$RD/pip.log" 2>&1 || echo "PIP_PEFT_FAILED" >> "$PLOG"
fi
export PYTHONPATH=$PEFTDIR:${PYTHONPATH:-}

"$PY" - <<'PYDIAG' >> "$PLOG" 2>&1
import os, json, torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("transformers", transformers.__version__)
try:
    import peft; print("peft", peft.__version__)
except Exception as e:
    print("peft import failed:", repr(e))
from transformers import CLIPModel, CLIPProcessor
CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)
CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)
print("clip cache ok")
base = "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_query"
for f in ("carousel_query_gen_train.json", "carousel_query_gen_train_scores.json",
          "carousel_query_gen_res.json", "carousel_query_gen_scores.json"):
    p = os.path.join(base, f)
    print(f, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else 0)
    if f.endswith("train.json") and os.path.exists(p):
        print("train carousels", len(json.load(open(p))))
img = "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/cache/data/images"
print("image dir", os.path.isdir(img), len(os.listdir(img)) if os.path.isdir(img) else 0)
ids = os.path.join(base, "carousel_query_train_ids_url_disjoint.json")
print("url-disjoint ids", os.path.exists(ids), len(json.load(open(ids))) if os.path.exists(ids) else 0)
assert torch.cuda.is_available()
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG

if ! grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "diag FAILED" >> "$PLOG"; exit 0
fi

# Training itself keeps the GPU busy; stop the 55%-duty heartbeat after warm-up.
( sleep 1200; pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true ) &

TRAIN=$BASE/carousel_query/carousel_query_gen_train.json
TRAIN_SCORES=$BASE/carousel_query/carousel_query_gen_train_scores.json
VAL=$BASE/carousel_query/carousel_query_gen_res.json
VAL_SCORES=$BASE/carousel_query/carousel_query_gen_scores.json
# Fair split: drop train carousels whose external_url also appears in val.
IDS=$BASE/carousel_query/carousel_query_train_ids_url_disjoint.json
COMMON="--train-json $TRAIN --train-scores-json $TRAIN_SCORES --val-json $VAL --val-scores-json $VAL_SCORES --train-ids-file $IDS"
COMMON="$COMMON --batch-groups 8 --grad-accum 1 --max-images 4 --eval-max-images 8 --num-workers 8 --select-metric pairwise --amp"

run() {  # run <name> <extra args...>
  local name=$1; shift
  echo "$(date -u +%T) start $name" >> "$PLOG"
  "$PY" "$C/train_clip_finetune.py" --run-name "$name" --out-dir "$OUT" $COMMON "$@" \
      2>&1 | tee "$RD/train_$name.txt"
  echo "$(date -u +%T) done $name exit=${PIPESTATUS[0]}" >> "$PLOG"
}

SUBSET="--max-train-groups 8000 --epochs 1"
PEFT_OK=0
PYTHONPATH=$PEFTDIR "$PY" -c 'import peft' >/dev/null 2>&1 && PEFT_OK=1
echo "PEFT_OK=$PEFT_OK" >> "$PLOG"
if [ "$PEFT_OK" = 1 ]; then
  # 1) LoRA with the design loss; also evaluates the frozen model on the same calib/val split.
  run lora_default  --mode lora --lr 1e-4 --lambda-pair 0.5 --lambda-list 0.2 --eval-baseline $SUBSET
  # 2) regression only
  run lora_reg      --mode lora --lr 1e-4 --lambda-pair 0.0 --lambda-list 0.0 $SUBSET
  # 3) regression + pairwise
  run lora_pair     --mode lora --lr 1e-4 --lambda-pair 0.5 --lambda-list 0.0 $SUBSET
  # 4) regression + listwise
  run lora_list     --mode lora --lr 1e-4 --lambda-pair 0.0 --lambda-list 0.2 $SUBSET
else
  echo "peft unavailable; skipping LoRA runs" >> "$PLOG"
fi
# 5) full fine-tune with the design loss. Two LRs: full FT is sensitive to LR,
#    and a LoRA-vs-full comparison is only meaningful at a sane full-FT LR.
FULL_EXTRA=""
[ "$PEFT_OK" = 0 ] && FULL_EXTRA="--eval-baseline"
run full_lr1e5    --mode full --lr 1e-5 --lambda-pair 0.5 --lambda-list 0.2 $FULL_EXTRA $SUBSET
run full_lr2e5    --mode full --lr 2e-5 --lambda-pair 0.5 --lambda-list 0.2 $SUBSET

# Pick the best tuning run by val pairwise accuracy (tie-break: 4-class acc).
"$PY" - "$OUT" "$RD/best_args.sh" <<'PYSEL' >> "$PLOG" 2>&1
import json, os, sys
out, dest = sys.argv[1], sys.argv[2]
cands = []
for name in os.listdir(out):
    d = os.path.join(out, name)
    mp, ap = os.path.join(d, "metrics.json"), os.path.join(d, "args.json")
    if not (os.path.exists(mp) and os.path.exists(ap)):
        continue
    m, a = json.load(open(mp)), json.load(open(ap))
    cands.append((m["pairwise"]["overall_accuracy"], m["accuracy"], name, a))
print("candidates:", [(c[2], round(c[0], 4), round(c[1], 4)) for c in cands])
if not cands:
    print("NO_CANDIDATES")
    sys.exit(1)
best = max(cands, key=lambda x: (x[0], x[1]))
_, _, name, a = best
with open(dest, "w") as f:
    f.write(f"MODE={a['mode']}\n")
    f.write(f"LR={a['lr']}\n")
    f.write(f"LP={a['lambda_pair']}\n")
    f.write(f"LL={a['lambda_list']}\n")
    f.write(f"BEST_NAME={name}\n")
print("BEST", name, "pair", best[0], "acc", best[1])
PYSEL

if [ -f "$RD/best_args.sh" ]; then
  source "$RD/best_args.sh"
  echo "selected $BEST_NAME mode=$MODE lr=$LR lp=$LP ll=$LL" >> "$PLOG"
  run best_full --mode "$MODE" --lr "$LR" --lambda-pair "$LP" --lambda-list "$LL" \
      --max-train-groups 0 --epochs 2
else
  echo "selection failed; skip full-data run" >> "$PLOG"
fi

echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
