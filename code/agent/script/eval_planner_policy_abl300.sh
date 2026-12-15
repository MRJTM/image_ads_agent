#!/usr/bin/env bash
# Wrapper to run abl300_vllm_eval.py on worker 1207873 with automatic 8-GPU
# heartbeat restoration on exit.
# Usage:
#   OUT=$M/tmp/output/<summary>/eval TARGETS="base=,A_best=...,A_last=..." \
#     setsid nohup bash code/agent/script/eval_planner_policy_abl300.sh > $M/tmp/output/_runtime_logs/eval.log 2>&1 < /dev/null &
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd "$M" || exit 9
: "${OUT:?OUT required}"
: "${TARGETS:?TARGETS required}"
G=${G:-16}
CASES=${CASES:-$M/tmp/benchmark/20261001_20261030_feed/train_val_test/20261201_rl_cases/val_holdout_cases.json}
LOGD=${LOGD:-$M/tmp/output/_runtime_logs/imgctr_abl300}
mkdir -p "$OUT" "$LOGD/hb" "$LOGD/vllm_eval"

source "$M/tmp/run_imgctr_abl300/pyenv.sh"

restore_full_hb() {
  local rc=$?
  echo "EVAL_EXIT rc=$rc $(date -u)"
  pkill -f "hb_keepgpu_[m]arker" >/dev/null 2>&1 || true
  sleep 2
  HB_SIZE=16384 HB_SLEEP=0.06 bash "$M/code/image_gen/script/launch_keep_gpu_busy.sh" 8 "$LOGD/hb" || true
  sleep 5
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
  exit "$rc"
}
trap restore_full_hb EXIT

export PYTHONUNBUFFERED=1 NCCL_NET_PLUGIN=none TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export VLLM_STRICT=1
export IMG_GATE=1 IMG_GATE_PLAN_CJK_MIN=0.5 IMG_REL_GATE=1 IMG_REL_GATE_ON_ERROR=fail IMG_REQUIRE_ALL=1
export SCORE_CLIP_DEVICE=cuda:0

if [ -f /mnt/local/localcache00/qwen3vl8b/.staged_ok ]; then
  export QWEN_VL_DIR=/mnt/local/localcache00/qwen3vl8b
  export VLLM_MODEL=/mnt/local/localcache00/qwen3vl8b
fi
if [ -f /mnt/local/localcache00/klein/.staged_ok ]; then
  export KLEIN_DIR=/mnt/local/localcache00/klein
  export KLEIN_STAGE_DIR=/mnt/local/localcache00/klein
fi
if [ -x /mnt/local/localcache00/venv_vllm2_pod/bin/python ] && [ -f /mnt/local/localcache00/venv_vllm2_pod/.stage_ok ]; then
  export VLLM_PY=/mnt/local/localcache00/venv_vllm2_pod/bin/python
else
  export VLLM_PY=/mnt/bn/genai-global-apply-ml/zhijie/envs/venv_vllm2_pod/bin/python
fi

# Free GPU memory from heartbeat before starting vLLM + 6 FLUX + CTR/rel
pkill -f "hb_keepgpu_[m]arker" >/dev/null 2>&1 || true
sleep 3

"$PY" "$M/code/agent/eval/abl300_vllm_eval.py" \
  --targets "$TARGETS" \
  --cases "$CASES" \
  --group-size "$G" \
  --out "$OUT" \
  --log-dir "$LOGD/vllm_eval"
RC=$?
echo "EVAL_MAIN_RC=$RC $(date -u)"
exit "$RC"
