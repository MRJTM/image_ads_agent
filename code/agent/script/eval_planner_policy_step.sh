#!/bin/bash
# Autoresearch evaluator (Task B): run ONE fixed GRPO config and emit the
# steady-state per-step wall time.  Contract (locked):
#   --limit-cases 1 --group-size 16 --flutter-steps 8 --max-steps N
#   drop the first (JIT) step, take the MEDIAN of the remaining steps.
# Usage:  bash eval_planner_policy_step.sh <tag> [extra run_debug args...]
# Knobs (env): GPU_PLAN VLLM_GPU FLUX_REPLICAS VLLM_GPU_UTIL VLLM_MAX_NUM_SEQS
#              VLLM_EXTRA_ARGS CASE_BATCH POLICY_BATCH GRAD_CKPT SEED MAX_STEPS
#              VLLM_ENFORCE_EAGER (needs the launch_vllm_guarded.sh toggle)
# Writes to $M/tmp/output/autoresearch/<tag>/ ; prints METRIC_* lines + DONE marker.
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
TAG=${1:?usage: eval_planner_policy_step.sh <tag> [extra args...]}; shift || true
OUTROOT="$M/tmp/output/autoresearch"
OUT="$OUTROOT/$TAG"
mkdir -p "$OUT"
rm -f "$OUT/step_metrics.jsonl" "$OUT/samples.jsonl" "$OUT/sm_steps.jsonl" \
      "$OUT/metrics.txt" "$OUT/DONE" "$OUT/FAILED"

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
MAX_STEPS=${MAX_STEPS:-4}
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

# Clean stale engines so the guarded launcher's preflight sees free cards.
pkill -9 -f "VLLM::EngineCore" >/dev/null 2>&1 || true
pkill -9 -f "flux_worker.py" >/dev/null 2>&1 || true
pkill -9 -f "code/agent/train/train_planner_policy_step.py" >/dev/null 2>&1 || true
pkill -9 -f "code/agent/train/train_planner_policy.py" >/dev/null 2>&1 || true
for i in 1 2 3 4 5 6 7 8 9 10; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
  [ "$used" -lt 2000 ] && break
  sleep 3
done

echo "=== EVAL $TAG $(date -u +%FT%TZ) ===" >> "$OUT/eval.log"
echo "gpu_plan=$GPU_PLAN vllm_gpu=$VLLM_GPU flux_replicas=$FLUX_REPLICAS util=$VLLM_GPU_UTIL max_num_seqs=$VLLM_MAX_NUM_SEQS case_batch=$CASE_BATCH policy_batch=$POLICY_BATCH grad_ckpt=$GRAD_CKPT seed=$SEED steps=$MAX_STEPS" >> "$OUT/eval.log"
echo "extra_args=$VLLM_EXTRA_ARGS enforce_eager=${VLLM_ENFORCE_EAGER:-1}" >> "$OUT/eval.log"

t0=$(date +%s)
cd "$M" || true
"$PY" code/agent/train/train_planner_policy_step.py --mode train \
  --limit-cases 1 --group-size 16 --max-steps "$MAX_STEPS" \
  --flux-steps 8 --seed "$SEED" --imgs-per-plan 2 \
  --rollout-backend vllm --vllm-gpu "$VLLM_GPU" --vllm-gpu-util "$VLLM_GPU_UTIL" \
  --gpu-plan "$GPU_PLAN" --flux-replicas "$FLUX_REPLICAS" \
  --case-batch "$CASE_BATCH" --policy-batch "$POLICY_BATCH" --grad-ckpt "$GRAD_CKPT" \
  --vllm-extra-args "$VLLM_EXTRA_ARGS" \
  --run-name "$TAG" --out-root "$OUTROOT" \
  --heartbeat off --sm-trace on "$@" \
  > "$OUT/run.log" 2>&1
RC=$?
t1=$(date +%s)
echo "run_rc=$RC wall=$((t1-t0))s" >> "$OUT/eval.log"

if [ -s "$OUT/step_metrics.jsonl" ]; then
  "$PY" "$M/code/agent/script/parse_metrics.py" "$OUT/step_metrics.jsonl" \
    > "$OUT/metrics.txt" 2>>"$OUT/eval.log"
  PRC=$?
else
  echo "METRIC_PARSE_ERROR no step_metrics.jsonl (run_rc=$RC)" > "$OUT/metrics.txt"
  PRC=3
fi
cat "$OUT/metrics.txt"
if [ "$RC" -eq 0 ] && [ "$PRC" -eq 0 ]; then
  echo "DONE" > "$OUT/DONE"
else
  echo "rc=$RC parse_rc=$PRC" > "$OUT/FAILED"
fi
exit 0