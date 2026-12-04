#!/bin/bash
# Relevance CLIP fine-tune: Base (100% URL-disjoint, 2 epochs) + data-scale curve
# (25% / 50% / 100% nested subsets, same config, 2 epochs each).
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
C=$M/code/reward/relevance
BASE=$M/tmp/benchmark/carousel_reward/20261001_20261030_feed
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/outputs/${RUN_ID}_relevance_clip_scale
OUT=$RD/runs
mkdir -p "$RD" "$OUT"
PLOG=$RD/probe.log
export PLOG
echo "=== relevance CLIP data-scale $RUN_ID host=$(hostname) ===" >> "$PLOG"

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
for f in ("carousel_query_gen_train.json", "carousel_query_gen_train_res.json",
          "carousel_query_gen_train_scores.json", "carousel_query_gen_res.json",
          "carousel_query_gen_scores.json",
          "carousel_query_train_ids_url_disjoint.json",
          "carousel_query_train_ids_url_disjoint_p25.json",
          "carousel_query_train_ids_url_disjoint_p50.json"):
    p = os.path.join(base, f)
    print(f, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else 0)
    if (f.endswith(".json") and "ids" in f) or f == "carousel_query_gen_train_res.json":
        try:
            print("  count", len(json.load(open(p))))
        except Exception as e:
            print("  load failed", repr(e))
img = "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/cache/data/images"
print("image dir", os.path.isdir(img), len(os.listdir(img)) if os.path.isdir(img) else 0)
assert torch.cuda.is_available()
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG

if ! grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null; then
  echo "diag FAILED" >> "$PLOG"; exit 0
fi

# Training itself keeps the GPU busy; stop the 55%-duty heartbeat after warm-up.
( sleep 1200; pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true ) &

TRAIN=$BASE/carousel_query/carousel_query_gen_train_res.json
TRAIN_SCORES=$BASE/carousel_query/carousel_query_gen_train_scores.json
VAL=$BASE/carousel_query/carousel_query_gen_res.json
VAL_SCORES=$BASE/carousel_query/carousel_query_gen_scores.json
IDS=$BASE/carousel_query/carousel_query_train_ids_url_disjoint.json
IDS25=$BASE/carousel_query/carousel_query_train_ids_url_disjoint_p25.json
IDS50=$BASE/carousel_query/carousel_query_train_ids_url_disjoint_p50.json
COMMON="--train-json $TRAIN --train-scores-json $TRAIN_SCORES --val-json $VAL --val-scores-json $VAL_SCORES --batch-groups 8 --grad-accum 1 --max-images 4 --eval-max-images 8 --num-workers 8 --select-metric pairwise --amp"

run() {  # run <name> <ids-file> <extra args...>
  local name=$1 ids=$2; shift 2
  echo "$(date -u +%T) start $name ids=$ids" >> "$PLOG"
  "$PY" "$C/train_clip_finetune.py" --run-name "$name" --out-dir "$OUT" $COMMON \
      --train-ids-file "$ids" "$@" 2>&1 | tee "$RD/train_$name.txt"
  echo "$(date -u +%T) done $name exit=${PIPESTATUS[0]}" >> "$PLOG"
}

# The first run also evaluates the frozen model on the same val split, so every
# scale point has a paired baseline_predictions.csv for bootstrap comparison.
run scale_25  "$IDS25" --mode lora --lr 1e-4 --lambda-pair 0.5 --lambda-list 0.2 --epochs 2 --eval-baseline
run scale_50  "$IDS50" --mode lora --lr 1e-4 --lambda-pair 0.5 --lambda-list 0.2 --epochs 2
run base_100  "$IDS"   --mode lora --lr 1e-4 --lambda-pair 0.5 --lambda-list 0.2 --epochs 2

# Summarize the curve + paired bootstrap deltas vs the frozen baseline.
"$PY" - "$OUT" "$C" <<'PYSUM' >> "$PLOG" 2>&1
import json, os, subprocess, sys
out, code = sys.argv[1], sys.argv[2]
rows = []
for name in ("scale_25", "scale_50", "base_100"):
    mp = os.path.join(out, name, "metrics.json")
    if not os.path.exists(mp):
        rows.append({"run": name, "status": "missing"})
        continue
    m = json.load(open(mp))
    rows.append({
        "run": name,
        "tau": round(m.get("tau", 0.0), 4),
        "accuracy_cv": round(m["accuracy_cv"], 4),
        "accuracy": round(m["accuracy"], 4),
        "macro_f1_cv": round(m["macro_f1_cv"], 4),
        "pairwise": round(m["pairwise"]["overall_accuracy"], 4),
        "per_class_recall_cv": {k: round(v["recall"], 4) for k, v in m["per_class_cv"].items()},
        "by_gap": m["pairwise"]["by_gap"],
    })
summary = {"runs": rows, "comparisons": []}
base_csv = os.path.join(out, "scale_25", "baseline_predictions.csv")
for name in ("scale_25", "scale_50", "base_100"):
    cand = os.path.join(out, name, "predictions.csv")
    if not (os.path.exists(base_csv) and os.path.exists(cand)):
        continue
    dest = os.path.join(out, f"bootstrap_{name}_vs_frozen.json")
    try:
        txt = subprocess.check_output([
            sys.executable, os.path.join(code, "bootstrap_compare.py"),
            "--baseline-csv", base_csv, "--candidate-csv", cand, "--out-json", dest,
        ], text=True)
        summary["comparisons"].append(json.loads(txt))
    except Exception as e:
        summary["comparisons"].append({"run": name, "error": repr(e)})
with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PYSUM

echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
