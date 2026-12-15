#!/bin/bash
# Arnold entrypoint: paired CTR eval of base Qwen3-VL-8B policy vs the GRPO
# LoRA adapter from tmp/output/rl/grpo_rl_epoch2_20261123 (step_049).
#
# 1. stage qwen + klein weights to node-local NVMe (train_planner_policy_debug.sh does
#    the parallel ranged copy; STAGE_ONLY=1 stops right after staging)
# 2. eval base    -> tmp/output/rl/$RUN_NAME/base/eval.json
# 3. eval adapter -> tmp/output/rl/$RUN_NAME/adapter/eval.json
# 4. paired report -> tmp/output/rl/$RUN_NAME/eval_report.json
#
# Both runs use the same 12 cases (sorted by carousel_id), same seed, G=4,
# imgs_per_plan=2.  Images persist under <group>/images/cases/<cid>/.
set -x
set -o pipefail
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_NAME=${RUN_NAME:-"grpo_eval_$(date -u +%Y%m%dT%H%M%S)"}
OUT="$M/tmp/output/rl/$RUN_NAME"
mkdir -p "$OUT"
PLOG="$OUT/probe.log"
: > "$PLOG"
echo "run=$RUN_NAME host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$PLOG"

EVAL_CASES=${EVAL_CASES:-12}
GROUP_SIZE=${GROUP_SIZE:-4}
IMGS_PER_PLAN=${IMGS_PER_PLAN:-2}
SEED=${SEED:-20261123}
ADAPTER_DIR=${ADAPTER_DIR:-"$M/tmp/output/rl/grpo_rl_epoch2_20261123/steps/step_049/adapter_step000"}
CASES_FILE=${CASES_FILE:-tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json}
GPU_PLAN=${GPU_PLAN:-"0:policy,1:flux"}
STAGE_ROOT=${STAGE_ROOT:-/tmp}
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NCCL_NET_PLUGIN=none

# Container libcuda.so.1 can be a 0-byte placeholder (same fix as the train entry).
NV_DRIVER_DIR=${NV_DRIVER_DIR:-/mnt/local/localcache00/nvlib535}
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"

# ---------------------------------------------------------------------------
# Interpreter: .venv/bin/python is a dangling symlink in the GPU container;
# fall back to the image's py3.11 with the venv cp311 site-packages on PYTHONPATH.
# ---------------------------------------------------------------------------
export PY=${PY:-$M/.venv/bin/python}
export PYTHON_BIN="$PY"
if [ ! -x "$PY" ]; then
  VENV_SP="$M/.venv/lib/python3.11/site-packages"
  for cand in /usr/local/bin/python3.11 /usr/bin/python3.11 \
              "$(command -v python3.11 || true)" "$(command -v python3 || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)' 2>/dev/null; then
      PY="$cand"; export PY="$PY"
      export PYTHONPATH="$VENV_SP:$M/code/agent/script/pyenv:${PYTHONPATH:-}"
      for d in "$VENV_SP"/nvidia/*/lib; do
        [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
      done
      echo "PY_FALLBACK $PY + $VENV_SP" >> "$PLOG"
      break
    fi
  done
fi
echo "PY=$PY" >> "$PLOG"
"$PY" --version >> "$PLOG" 2>&1 || echo "PY_MISSING $PY" >> "$PLOG"

# ---------------------------------------------------------------------------
# Stage weights once (qwen first, klein in background).  STAGE_ONLY starts the
# low-SM heartbeat and exits as soon as the copies verify; the copy itself uses
# 24 parallel streams because bytenas FUSE is ~3.5MB/s per stream.
# ---------------------------------------------------------------------------
export PATH="$M/.venv/bin:$PATH"
STAGE_ONLY=1 RUN_NAME="$RUN_NAME/stage" STAGE_ROOT="$STAGE_ROOT" \
  HEARTBEAT=${HEARTBEAT:-on} bash "$M/code/agent/script/train_planner_policy_debug.sh" \
  >> "$OUT/stage.log" 2>&1
RC_STAGE=$?
grep -hE "STAGE_(DONE|FAIL|SKIP)|STAGE_ONLY_DONE|DIAG_OK" "$OUT/stage.log" \
  >> "$PLOG" 2>&1 || true
echo "stage_rc=$RC_STAGE" >> "$PLOG"

# Staged trees (verified by .staged_ok) take precedence; otherwise point the
# workers at the shared bytenas copy rather than a partial local tree.
QWEN_STAGE="$STAGE_ROOT/qwen3vl8b"
KLEIN_STAGE="$STAGE_ROOT/klein"
if [ -f "$QWEN_STAGE/.staged_ok" ]; then
  export QWEN_VL_DIR="$QWEN_STAGE"
else
  export QWEN_VL_DIR=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*/ 2>/dev/null | head -1)
  export QWEN_VL_DIR=${QWEN_VL_DIR%/}
fi
if [ -f "$KLEIN_STAGE/.staged_ok" ]; then
  export KLEIN_DIR="$KLEIN_STAGE" KLEIN_STAGE_DIR="$KLEIN_STAGE"
else
  export KLEIN_DIR="$M/tmp/models/black-forest-labs/flux-3-image-klein"
  unset KLEIN_STAGE_DIR
fi
echo "QWEN_VL_DIR=$QWEN_VL_DIR" >> "$PLOG"
echo "KLEIN_DIR=$KLEIN_DIR" >> "$PLOG"

cd "$M" || exit 9
"$PY" -c 'import sys, types, importlib.machinery; m=types.ModuleType("boto3"); m.__spec__=importlib.machinery.ModuleSpec("boto3", None); sys.modules.setdefault("boto3", m); import accelerate, torch, transformers, peft; print("DIAG", sys.version.split()[0], torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), transformers.__version__, peft.__version__)' >> "$PLOG" 2>&1 \
  || { echo "DIAG_FAILED_IMPORT" >> "$PLOG"; exit 3; }
echo "DIAG_OK" >> "$PLOG"

EVAL_ARGS=(--cases-file "$CASES_FILE" --cases "$EVAL_CASES"
           --group-size "$GROUP_SIZE" --imgs-per-plan "$IMGS_PER_PLAN"
           --seed "$SEED" --gpu-plan "$GPU_PLAN"
           --temperature "${TEMPERATURE:-1.0}" --top-p "${TOP_P:-0.95}"
           --policy-batch "${POLICY_BATCH:-4}"
           --grad-ckpt "${POLICY_GRAD_CKPT:-0}"
           --flux-model "${FLUX_MODEL:-flux-3-klein}"
           --flux-steps "${FLUX_STEPS:-16}"
           --reward-mode "${REWARD_MODE:-carousel}"
           --heartbeat "${HEARTBEAT:-auto}"
           --ctr-device "${SCORE_CLIP_DEVICE:-cuda:0}")

RC=0
T0=$(date +%s)
echo "EVAL_BASE_START $(date -u +%H:%M:%S)" >> "$PLOG"
"$PY" code/agent/inference/eval_adapter.py "${EVAL_ARGS[@]}" --out "$OUT/base" \
  > "$OUT/base.log" 2>&1
RC_BASE=$?
echo "EVAL_BASE_END rc=$RC_BASE $(date -u +%H:%M:%S)" >> "$PLOG"
[ "$RC_BASE" -ne 0 ] && RC=$RC_BASE

pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true

echo "EVAL_ADAPTER_START $(date -u +%H:%M:%S) adapter=$ADAPTER_DIR" >> "$PLOG"
"$PY" code/agent/inference/eval_adapter.py "${EVAL_ARGS[@]}" --adapter "$ADAPTER_DIR" \
  --out "$OUT/adapter" > "$OUT/adapter.log" 2>&1
RC_ADAPTER=$?
echo "EVAL_ADAPTER_END rc=$RC_ADAPTER $(date -u +%H:%M:%S)" >> "$PLOG"
[ "$RC_ADAPTER" -ne 0 ] && RC=$RC_ADAPTER

pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
echo "TOTAL_EVAL_SECONDS=$(( $(date +%s) - T0 ))" >> "$PLOG"

if [ -f "$OUT/base/eval.json" ] && [ -f "$OUT/adapter/eval.json" ]; then
  "$PY" code/agent/inference/eval_adapter.py \
    --report-from "$OUT/base/eval.json" "$OUT/adapter/eval.json" \
    --out "$OUT" > "$OUT/report.log" 2>&1
  RC_REPORT=$?
  cat "$OUT/report.log" >> "$PLOG" 2>&1
  echo "EVAL_REPORT rc=$RC_REPORT" >> "$PLOG"
  [ "$RC_REPORT" -ne 0 ] && RC=$RC_REPORT
else
  echo "EVAL_REPORT skipped (missing eval.json)" >> "$PLOG"
  RC=1
fi

if [ "$RC" -eq 0 ]; then echo "ALL_DONE" >> "$PLOG"; else echo "RUN_FAILED rc=$RC" >> "$PLOG"; fi
pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
exit "$RC"