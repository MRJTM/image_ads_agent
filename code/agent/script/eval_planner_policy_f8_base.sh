#!/bin/bash
# Base-only FLUX 8-step quality eval on the fixed 12 cases.  Same seed/G/imgs
# and same cases as grpo_eval_20261123/base (FLUX_STEPS=16); only flux steps
# differ.  All output goes to tmp/output/rl/grpo_eval_f8_20261123/.
set -x
set -o pipefail
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
OUT=$M/tmp/output/rl/grpo_eval_f8_20261123
PLOG=$OUT/probe.log
mkdir -p "$OUT"
: > "$PLOG"
echo "run=f8 host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$PLOG"

export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NCCL_NET_PLUGIN=none
export QWEN_VL_DIR=/mnt/local/localcache00/qwen3vl8b
export KLEIN_DIR=/mnt/local/localcache00/klein
export KLEIN_STAGE_DIR=/mnt/local/localcache00/klein
NV_DRIVER_DIR=/mnt/local/localcache00/nvlib535
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"
export PATH="$M/.venv/bin:$PATH"

# Klein is absent on this worker's local NVMe; stage it (qwen already local).
# entry_grpo_debug skips the whole elif (incl. klein) when QWEN_VL_DIR equals
# its stage dir, so instead we seed qwen's .staged_ok with the source sig:
# qwen then cache-skips inside the elif and klein gets copied.
STAGE_ROOT=/mnt/local/localcache00
if [ ! -f "$KLEIN_DIR/.staged_ok" ]; then
  echo "STAGE_NEEDED klein=$KLEIN_DIR" >> "$PLOG"
  QWEN_SRC=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*/ 2>/dev/null | head -1)
  QWEN_SRC=${QWEN_SRC%/}
  if [ -n "$QWEN_SRC" ] && [ -d /mnt/local/localcache00/qwen3vl8b ]; then
    QWEN_SIG=$( cd "$QWEN_SRC" && find -L . -type f -printf '%P %s\n' 2>/dev/null | sort | md5sum | cut -d' ' -f1 )
    echo "$QWEN_SIG" > /mnt/local/localcache00/qwen3vl8b/.staged_ok
    echo "QWEN_MARKER_SEEDED sig=$QWEN_SIG" >> "$PLOG"
  fi
  pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
  QWEN_VL_DIR= STAGE_ROOT="$STAGE_ROOT" STAGE_ONLY=1 HEARTBEAT=on \
    RUN_NAME=grpo_eval_f8_20261123/stage NV_DRIVER_DIR="$NV_DRIVER_DIR" \
    HF_HOME="$HF_HOME" \
    bash "$M/code/agent/script/train_planner_policy_debug.sh" >> "$OUT/stage.log" 2>&1
  grep -hE "STAGE_(DONE|FAIL|SKIP)|STAGE_ONLY_DONE" \
    "$M/tmp/output/rl/grpo_eval_f8_20261123/stage/probe.log" >> "$PLOG" 2>&1 || true
  [ -f "$KLEIN_DIR/.staged_ok" ] || { echo "STAGE_FAILED klein" >> "$PLOG"; \
    pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true; exit 4; }
fi
# Free the staging heartbeat's VRAM before the eval loads its own.
pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true

PY=$M/.venv/bin/python
echo "PY=$PY" >> "$PLOG"
"$PY" --version >> "$PLOG" 2>&1 || { echo "PY_MISSING $PY" >> "$PLOG"; exit 2; }
cd "$M" || exit 9
"$PY" -c 'import sys, types, importlib.machinery; m=types.ModuleType("boto3"); m.__spec__=importlib.machinery.ModuleSpec("boto3", None); sys.modules.setdefault("boto3", m); import accelerate, torch, transformers, peft; print("DIAG", sys.version.split()[0], torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), transformers.__version__, peft.__version__)' >> "$PLOG" 2>&1 \
  || { echo "DIAG_FAILED_IMPORT" >> "$PLOG"; exit 3; }
echo "DIAG_OK" >> "$PLOG"
echo "QWEN_VL_DIR=$QWEN_VL_DIR KLEIN_DIR=$KLEIN_DIR" >> "$PLOG"

EVAL_ARGS=(--cases-file tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json
           --cases 12 --group-size 4 --imgs-per-plan 2 --seed 20261123
           --gpu-plan "0:policy,1-7:flux" --temperature 1.0 --top-p 0.95
           --policy-batch 4 --grad-ckpt 0 --flux-model flux-3-klein
           --flux-steps 8 --reward-mode carousel --heartbeat auto
           --ctr-device cuda:0)

T0=$(date +%s)
echo "EVAL_BASE_F8_START $(date -u +%H:%M:%S)" >> "$PLOG"
"$PY" code/agent/inference/eval_adapter.py "${EVAL_ARGS[@]}" --out "$OUT/base" \
  > "$OUT/base.log" 2>&1
RC=$?
echo "EVAL_BASE_F8_END rc=$RC $(date -u +%H:%M:%S) seconds=$(( $(date +%s) - T0 ))" >> "$PLOG"
pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
if [ -f "$OUT/base/eval.json" ]; then echo "ALL_DONE" >> "$PLOG"; else echo "RUN_FAILED rc=$RC" >> "$PLOG"; fi
exit "$RC"