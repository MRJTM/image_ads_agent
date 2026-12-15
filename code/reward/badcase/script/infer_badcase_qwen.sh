#!/bin/bash
# Arnold/Merlin entrypoint for badcase Qwen inference.
# Env overrides:
#   QWEN_MODEL  (default Qwen3-VL-8B-Instruct on NAS)
#   IMAGE_EDGE  (default 1280)
#   MAX_NEW     (default 700)
#   LIMIT       (default 0 = all pending)
#   GEN_MODELS  (default run_eval's full list)
#   OUT_DIR     (default .../badcase_eval/qwen1280)
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/tmp/output/${RUN_ID}_badcase_qwen
mkdir -p "$RD"
PLOG=$RD/run.log
exec > >(tee -a "$PLOG") 2>&1
echo "=== badcase qwen $RUN_ID host=$(hostname) ==="
nvidia-smi

# Platform keepalive port.
PORT=${ARNOLD_WORKER_0_PORT%%,*}
if [ -n "${PORT:-}" ]; then
  python3 -m http.server "$PORT" >/dev/null 2>&1 &
  echo "keepalive $PORT"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=$RD/triton_cache
export TRITON_HOME=$RD/triton_home
mkdir -p "$TRITON_CACHE_DIR" "$TRITON_HOME"

PY=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python
EXTRA=$M/tmp/badcase_env/site-packages
if [ -d /tmp/bcenv/site-packages/transformers ]; then
  export PYTHONPATH=/tmp/bcenv/site-packages:$EXTRA${PYTHONPATH:+:$PYTHONPATH}
else
  export PYTHONPATH=$EXTRA${PYTHONPATH:+:$PYTHONPATH}
fi

# Keep a small SM heartbeat during model load / idle gaps so the platform does
# not reclaim the GPU trial.  HB_SIZE is deliberately small to avoid competing
# with the 8B model during generation.
if [ "${HEARTBEAT:-1}" = "1" ]; then
  PYTHON_BIN=$PY HB_SIZE=4096 HB_SLEEP=0.5 \
    bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 1 "$RD" || true
fi

QWEN_MODEL=${QWEN_MODEL:-/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3-VL-8B-Instruct}
OUT_DIR=${OUT_DIR:-$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval/qwen1280}
mkdir -p "$OUT_DIR"

# Optional node-local copy: NAS single-stream reads are slow on some workers.
# Parallel cp one file per process reaches hundreds of MB/s.
COPY_TARGET=${COPY_TARGET:-/tmp/qwen8b}
if [ "${COPY_MODEL:-0}" = "1" ] && [ ! -f "$COPY_TARGET/.done" ]; then
  echo "copying model to $COPY_TARGET ..."
  rm -rf "$COPY_TARGET"
  mkdir -p "$COPY_TARGET"
  ( cd "$QWEN_MODEL" && for f in *; do
      if [ -f "$f" ]; then cp -a "$f" "$COPY_TARGET/" & fi
    done; wait; touch "$COPY_TARGET/.done" )
  QWEN_MODEL=$COPY_TARGET
  echo "model copy done"
fi

cd "$M"
NGPU=${BAD_CASE_NGPU:-1}
COMMON_ARGS=(
  --backend qwen
  --qwen-model "$QWEN_MODEL"
  --max-new-tokens "${MAX_NEW:-700}"
  --image-max-edge "${IMAGE_EDGE:-1280}"
  --limit "${LIMIT:-0}"
)
[ -n "${GEN_MODELS:-}" ] && COMMON_ARGS+=(--gen-models "$GEN_MODELS")
[ -n "${CASE_IDS:-}" ] && COMMON_ARGS+=(--case-ids "$CASE_IDS")

NPROC=${BAD_CASE_NPROC:-1}
if [ "$NPROC" -gt 1 ] && [ "$NGPU" -eq 1 ]; then
  pids=()
  for i in $(seq 0 $((NPROC - 1))); do
    echo "launch process $i/$NPROC on GPU 0"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u -m code.reward.badcase.inference.run_eval \
      "${COMMON_ARGS[@]}" \
      --shard-index "$i" --shard-count "$NPROC" \
      --out-dir "$OUT_DIR/shard$i" \
      "$@" &
    pids+=($!)
  done
  rc=0
  for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
  echo "BADCase_QWEN_PROCS_DONE rc=$rc"
  exit "$rc"
fi

if [ "$NGPU" -gt 1 ]; then
  pids=()
  for i in $(seq 0 $((NGPU - 1))); do
    echo "launch shard $i/$NGPU on GPU $i"
    CUDA_VISIBLE_DEVICES=$i "$PY" -u -m code.reward.badcase.inference.run_eval \
      "${COMMON_ARGS[@]}" \
      --shard-index "$i" --shard-count "$NGPU" \
      --out-dir "$OUT_DIR/shard$i" \
      "$@" &
    pids+=($!)
  done
  rc=0
  for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
  echo "BADCase_QWEN_SHARDS_DONE rc=$rc"
  exit "$rc"
fi

"$PY" -u -m code.reward.badcase.inference.run_eval \
  "${COMMON_ARGS[@]}" \
  --out-dir "$OUT_DIR" \
  "$@"
echo "BADCase_QWEN_DONE rc=$?"
