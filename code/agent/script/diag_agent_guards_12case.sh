#!/bin/bash
# Autoresearch guard (Task B): same config, fixed 12 cases, 1 GRPO step.
# Verifies quality did not regress: CTR >= baseline-0.10, parse_rate==1.0,
# dup_rate<0.05.  Env knobs mirror eval_planner_policy_step.sh.  Prints GUARD_* lines.
# Usage: bash diag_agent_guards_12case.sh <tag> [extra run_debug args...]
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
TAG=${1:?usage: diag_agent_guards_12case.sh <tag> [extra args...]}; shift || true
OUTROOT="$M/tmp/output/autoresearch"
OUT="$OUTROOT/$TAG"
mkdir -p "$OUT"
rm -f "$OUT/step_metrics.jsonl" "$OUT/samples.jsonl" "$OUT/sm_steps.jsonl" \
      "$OUT/guard.txt" "$OUT/GUARD_DONE" "$OUT/GUARD_FAILED"

GPU_PLAN=${GPU_PLAN:-0:policy,1-6:flux}
VLLM_GPU=${VLLM_GPU:-0}
FLUX_REPLICAS=${FLUX_REPLICAS:-auto}
VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.40}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-16}
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:---enable-lora --max-loras 2 --max-lora-rank 16}
CASE_BATCH=${CASE_BATCH:-1}
POLICY_BATCH=${POLICY_BATCH:-8}
GRAD_CKPT=${GRAD_CKPT:-1}
SEED=${SEED:-20261124}
export GPU_PLAN VLLM_MAX_NUM_SEQS VLLM_EXTRA_ARGS
export VLLM_ENFORCE_EAGER=${VLLM_ENFORCE_EAGER:-1}

export PATH="$M/.venv/bin:$PATH"
PY=${PY:-$M/.venv/bin/python}
export NV_DRIVER_DIR=${NV_DRIVER_DIR:-/mnt/local/localcache00/nvlib535}
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_NET_PLUGIN=none
export QWEN_VL_DIR=${QWEN_VL_DIR:-/mnt/local/localcache00/qwen3vl8b}
export KLEIN_DIR=${KLEIN_DIR:-/mnt/local/localcache00/klein}
export KLEIN_STAGE_DIR=${KLEIN_STAGE_DIR:-/mnt/local/localcache00/klein}
export VLLM_PY=${VLLM_PY:-/mnt/local/localcache00/venv_vllm2/bin/python}
export VLLM_MODEL=${VLLM_MODEL:-/mnt/local/localcache00/qwen3vl8b}

pkill -9 -f "VLLM::EngineCore" >/dev/null 2>&1 || true
pkill -9 -f "flux_worker.py" >/dev/null 2>&1 || true
sleep 2

cd "$M" || true
"$PY" code/agent/train/train_planner_policy_step.py --mode train \
  --limit-cases 12 --group-size 16 --max-steps 1 \
  --flux-steps 8 --seed "$SEED" --imgs-per-plan 2 \
  --rollout-backend vllm --vllm-gpu "$VLLM_GPU" --vllm-gpu-util "$VLLM_GPU_UTIL" \
  --gpu-plan "$GPU_PLAN" --flux-replicas "$FLUX_REPLICAS" \
  --case-batch "$CASE_BATCH" --policy-batch "$POLICY_BATCH" --grad-ckpt "$GRAD_CKPT" \
  --vllm-extra-args "$VLLM_EXTRA_ARGS" \
  --run-name "$TAG" --out-root "$OUTROOT" \
  --heartbeat off --sm-trace off "$@" \
  > "$OUT/guard_run.log" 2>&1
RC=$?
"$PY" "$M/code/agent/script/parse_guard.py" "$OUT/step_metrics.jsonl" \
  "$OUT/samples.jsonl" "${BASELINE_CTR:-2.14}" > "$OUT/guard.txt" 2>>"$OUT/guard_run.log"
PRC=$?
cat "$OUT/guard.txt"
if [ "$RC" -eq 0 ] && [ "$PRC" -eq 0 ]; then
  echo "GUARD_DONE" > "$OUT/GUARD_DONE"
else
  echo "rc=$RC parse_rc=$PRC" > "$OUT/GUARD_FAILED"
fi
exit 0