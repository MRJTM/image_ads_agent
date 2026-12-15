#!/usr/bin/env bash
# Run imgctr_ckpt_eval.py for base and a LoRA adapter in parallel on one 8-GPU
# worker.  Eval only (no training).  Usage on the worker:
#   OUT=$M/tmp/output/<ts>_imgctr_step640_vs_base_eval ADAPTER=<dir> \
#   setsid nohup bash code/agent/script/eval_planner_policy_imgctr_ckpt.sh > $M/tmp/output/_runtime_logs/x.log 2>&1 < /dev/null &
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd "$M" || exit 9
: "${OUT:?OUT required}"
ADAPTER=${ADAPTER:-$M/tmp/output/rl/imgctr_8gpu_v2_20261130/overlap1_steps3000/adapter_step640}
ADAPTER_TAG=${ADAPTER_TAG:-step640}
LIMIT=${LIMIT:-100}
G=${G:-4}
mkdir -p "$OUT" "${LOGD:-$M/tmp/output/_runtime_logs/imgctr_ckpt_eval}"
LOGD=${LOGD:-$M/tmp/output/_runtime_logs/imgctr_ckpt_eval}
N_GPU=$(nvidia-smi -L 2>/dev/null | wc -l)
N_GPU=${N_GPU:-8}

# 0) python env up front so keep_gpu_busy.sh's bare `python3` also gets py311+torch
NV_DRIVER_DIR=${NV_DRIVER_DIR:-/mnt/local/localcache00/nvlib535}
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"
export PY=${PY:-$M/.venv/bin/python}
if [ ! -x "$PY" ] || ! "$PY" -c 'import torch,transformers,peft' 2>/dev/null; then
  VENV_SP="$M/.venv/lib/python3.11/site-packages"
  for cand in /mnt/bn/genai-global-apply-ml/zhijie/envs/py311_pod/bin/python /usr/local/bin/python3.11 /usr/bin/python3.11 /home/tiger/.local/bin/python3.11; do
    [ -x "$cand" ] || continue
    PY=$cand
    export PYTHONPATH="$VENV_SP:$M/code/agent/script/pyenv:${PYTHONPATH:-}"
    for d in "$VENV_SP"/nvidia/*/lib; do [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
    break
  done
fi
HB_BIN=/mnt/local/localcache00/hbbin
mkdir -p "$HB_BIN"
cat > "$HB_BIN/python3" <<EOF
#!/usr/bin/env bash
exec "$PY" "\$@"
EOF
chmod +x "$HB_BIN/python3"
export PATH="$HB_BIN:$PATH"

HB_PY="$M/code/reward/ctr/script/gpu_heartbeat.py"
start_gpu_hb() {
  for gid in "$@"; do
    if ! pgrep -f "hb_keepgpu_marker_eval_gpu${gid}\b" >/dev/null 2>&1; then
      CUDA_VISIBLE_DEVICES="$gid" HB_SIZE="${HB_SIZE:-16384}" HB_SLEEP="${HB_SLEEP:-0.06}" \
        nohup "$PY" "$HB_PY" "$LOGD/gpu_heartbeat_gpu${gid}.log" "hb_keepgpu_marker_eval_gpu${gid}" \
        >/dev/null 2>&1 &
    fi
  done
}
stop_all_hb() {
  pkill -f "hb_keepgpu_[m]arker" || true
}
restore_full_hb() {
  stop_all_hb
  sleep 2
  HB_SIZE="${HB_SIZE:-16384}" HB_SLEEP="${HB_SLEEP:-0.06}" \
    bash "$M/code/image_gen/script/launch_keep_gpu_busy.sh" "$N_GPU" "$LOGD" || true
}
trap restore_full_hb EXIT

# 1) heartbeat while staging/loading
if ! pgrep -f "hb_keepgpu_[m]arker" >/dev/null 2>&1; then
  HB_SIZE="${HB_SIZE:-16384}" HB_SLEEP="${HB_SLEEP:-0.06}" \
    bash "$M/code/image_gen/script/launch_keep_gpu_busy.sh" "$N_GPU" "$LOGD" || true
fi

# 2) stage qwen + klein to node-local disk (reuses the training entry, stage-only;
#    its probe/startup files go to tmp/, not tmp/output/)
if [ "${SKIP_STAGE:-0}" != "1" ]; then
  STAGE_ONLY=1 HEARTBEAT=off RUN_NAME=../../tmp/imgctr_ckpt_eval_stage \
    bash "$M/code/agent/script/train_planner_policy_debug.sh" > "$LOGD/stage.log" 2>&1
fi
STAGE_ROOT=/mnt/local/localcache00; [ -d $STAGE_ROOT ] || STAGE_ROOT=/tmp
if [ -f "$STAGE_ROOT/qwen3vl8b/.staged_ok" ]; then export QWEN_VL_DIR=$STAGE_ROOT/qwen3vl8b; fi
if [ -f "$STAGE_ROOT/klein/.staged_ok" ]; then
  export KLEIN_DIR=$STAGE_ROOT/klein KLEIN_STAGE_DIR=$STAGE_ROOT/klein
else
  export KLEIN_DIR=$M/tmp/models/black-forest-labs/flux-3-image-klein
fi
echo "QWEN_VL_DIR=${QWEN_VL_DIR:-auto} KLEIN_DIR=$KLEIN_DIR PY=$PY"

# 3) runtime env + diagnostics
export PYTHONUNBUFFERED=1 NCCL_NET_PLUGIN=none TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
"$PY" -c 'import torch,transformers,peft;print("DIAG",torch.__version__,torch.cuda.device_count(),transformers.__version__,peft.__version__)' || { echo DIAG_FAILED; exit 3; }
echo DIAG_OK
md5sum code/agent/inference/rollout.py code/agent/model/planner_policy.py code/agent/trainer/planner_policy_trainer.py code/agent/trainer/scheduler.py code/reward/score_carousel.py code/agent/inference/planner.py > "$OUT/code_md5.txt"

# 4) drop heartbeat, run both evals; each half immediately re-arms its own GPUs on exit
stop_all_hb
sleep 3
(
  "$PY" code/agent/eval/imgctr_ckpt_eval.py --tag base --policy-device cuda:0 \
    --flux-devices 2,3,4 --limit "$LIMIT" --group-size "$G" --out "$OUT" \
    > "$LOGD/base.log" 2>&1
  rc=$?
  start_gpu_hb 0 2 3 4
  exit $rc
) &
P1=$!
(
  "$PY" code/agent/eval/imgctr_ckpt_eval.py --tag "$ADAPTER_TAG" --adapter "$ADAPTER" \
    --policy-device cuda:1 --flux-devices 5,6,7 --limit "$LIMIT" --group-size "$G" \
    --out "$OUT" > "$LOGD/$ADAPTER_TAG.log" 2>&1
  rc=$?
  start_gpu_hb 1 5 6 7
  exit $rc
) &
P2=$!
wait $P1; RC1=$?
wait $P2; RC2=$?
echo "EVAL_RC base=$RC1 $ADAPTER_TAG=$RC2"

# 4b) re-score the in-training val images (step 900000+S) with raw CTR + relevance
# Keep GPUs 1-7 busy with heartbeat while GPU 0 runs rescore.
pkill -f "hb_keepgpu_marker_eval_gpu[0]$" || true
start_gpu_hb 1 2 3 4 5 6 7
sleep 2
"$PY" code/agent/eval/rescore_val_images.py \
  --run "$M/tmp/output/rl/imgctr_8gpu_v2_20261130/overlap1_steps3000" \
  --out "$OUT/offline" --device cuda:0 > "$LOGD/val_rescore.log" 2>&1
RESCORE_RC=$?
echo "RESCORE_RC=$RESCORE_RC"
start_gpu_hb 0

"$PY" code/agent/eval/summarize_ckpt_eval.py --out "$OUT" --tags "base,$ADAPTER_TAG" > "$LOGD/summary.log" 2>&1
SUMMARY_RC=$?
echo "SUMMARY_RC=$SUMMARY_RC"

# 5) idle again: standard 8-GPU heartbeat back on so the worker is not reclaimed
trap - EXIT
restore_full_hb
sleep 5
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv
echo ALL_DONE
