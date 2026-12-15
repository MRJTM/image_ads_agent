#!/bin/bash
# P1b acceptance run: vLLM (0.11.1, hot-loaded LoRA, on-policy) vs HF.
#
#   BACKEND=vllm bash code/agent/script/train_planner_policy_vllm_2step.sh
#   BACKEND=hf   bash code/agent/script/train_planner_policy_vllm_2step.sh   # regression
#
# GPU7 is reserved: policy+vLLM+CTR share GPU0, FLUX gets GPU1..6.  The
# keepalive padder is stopped first (it distorts SM numbers) and restarted
# with --work 30 on exit so the platform does not reclaim the worker.
set -o pipefail
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
BACKEND=${BACKEND:-vllm}
STEPS=${STEPS:-3}
SEED=${SEED:-20261124}
GP=${GROUP_SIZE:-16}
LIMIT=${LIMIT:-1}
FLUX_STEPS=${FLUX_STEPS:-8}
RUN_NAME=${RUN_NAME:-"vllm_p1b_${BACKEND}_20261124"}
OUT="$M/tmp/output/rl/$RUN_NAME"
PLOG="$OUT/probe.log"
mkdir -p "$OUT"
: > "$PLOG"
echo "run=$RUN_NAME backend=$BACKEND host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$PLOG"

export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NCCL_NET_PLUGIN=none
export QWEN_VL_DIR=/mnt/local/localcache00/qwen3vl8b
export KLEIN_DIR=/mnt/local/localcache00/klein
export KLEIN_STAGE_DIR=/mnt/local/localcache00/klein
export VLLM_PY=/mnt/local/localcache00/venv_vllm2/bin/python
export VLLM_MODEL=/mnt/local/localcache00/qwen3vl8b
NV_DRIVER_DIR=/mnt/local/localcache00/nvlib535
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"
export PATH="$M/.venv/bin:$PATH"

PY=$M/.venv/bin/python
cd "$M" || exit 9

cleanup() {
  local rc=$?
  echo "RC=$rc at $(date -u +%H:%M:%SZ)" >> "$PLOG"
  pgrep -f 'hb_keepgpu_marker' >/dev/null 2>&1 || \
    setsid nohup "$PY" "$M/code/agent/script/keepalive.py" \
      --gpus 0,1,2,3,4,5,6 --target 55 --floor 45 --work 30 \
      --log "$M/tmp/output/rl/_keepalive.log" >/dev/null 2>&1 < /dev/null &
  exit $rc
}
trap cleanup EXIT

# --- stop heartbeat; clear a stale engine on the port ---------------------
for p in $(pgrep -f keepa'live[.]py'); do kill "$p" 2>/dev/null; done
sleep 2
echo "keepalive left: $(pgrep -fc keepa'live[.]py' || true)" >> "$PLOG"
pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null
pkill -9 -f "VLLM::EngineCore" 2>/dev/null
sleep 2

nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> "$PLOG"
"$PY" --version >> "$PLOG" 2>&1 || { echo "PY_MISSING $PY" >> "$PLOG"; exit 2; }
"$PY" -c 'import sys, types, importlib.machinery; m=types.ModuleType("boto3"); m.__spec__=importlib.machinery.ModuleSpec("boto3", None); sys.modules.setdefault("boto3", m); import accelerate, torch, transformers, peft; print("DIAG", sys.version.split()[0], torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())' >> "$PLOG" 2>&1 \
  || { echo "DIAG_FAILED_IMPORT" >> "$PLOG"; exit 3; }
[ "$BACKEND" = "vllm" ] && { "$VLLM_PY" -c 'import vllm, torch; print("VLLM_DIAG", vllm.__version__, torch.__version__)' >> "$PLOG" 2>&1 || { echo "VLLM_IMPORT_FAILED" >> "$PLOG"; exit 3; }; }
echo "DIAG_OK" >> "$PLOG"

EXTRA=()
if [ "$BACKEND" = "vllm" ]; then
  EXTRA=(--rollout-backend vllm --vllm-port 8127 --vllm-venv "$VLLM_PY"
         --vllm-gpu 0 --vllm-model "$VLLM_MODEL" --vllm-gpu-util 0.40
         --vllm-ready-timeout 300 --vllm-max-seconds 7200)
else
  EXTRA=(--rollout-backend hf)
fi

"$PY" code/agent/train/train_planner_policy_step.py --mode train \
  --limit-cases "$LIMIT" --group-size "$GP" --imgs-per-plan 2 \
  --max-steps "$STEPS" --overlap 1 --seed "$SEED" --save-every 1 \
  --policy-batch 8 --case-batch 1 --policy-logprob-batch 1 --policy-logprob-chunk 0 \
  --ctr-device cuda:0 --policy-device cuda:0 --gpu-plan 0:policy,1-6:flux \
  --flux-replicas auto --flux-model flux-3-klein --flux-steps "$FLUX_STEPS" \
  --reward-mode carousel --heartbeat off --sm-trace on \
  --node-rank 0 --num-nodes 1 \
  "${EXTRA[@]}" \
  --run-name "$RUN_NAME" \
  --out-root "$M/tmp/output/rl" >> "$OUT/run.log" 2>&1
RC=$?
echo "ALL_DONE rc=$RC" >> "$PLOG"
exit $RC