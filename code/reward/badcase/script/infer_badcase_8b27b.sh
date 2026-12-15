#!/bin/bash
# Entrypoint: one 2-GPU worker runs BOTH Qwen badcase judges.
#   GPU0: Qwen3-VL-8B  -> continue/fill badcase_eval/qwen1280 (2 procs, ~17GB each)
#   GPU1: Qwen3.8-27B  -> smoke first (JSON sanity), then the 4-model subset -> badcase_eval/qwen27b
#
# Env overrides:
#   SMOKE_N       (default 3)     case count for the 27B JSON sanity check
#   MAX_NEW_8B    (default 700)
#   MAX_NEW_27B   (default 1024)
#   SKIP_8B / SKIP_27B  (1 = skip that branch)
#   RUN_27B_FULL  (default 1)     run the full subset after the smoke passes
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
BAD=$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval
RUN_ID=$(date -u +%Y%m%d_%H%M%S)
RD=$M/tmp/output/${RUN_ID}_badcase_8b27b
mkdir -p "$RD"
LOG=$RD/run.log
exec > >(tee -a "$LOG") 2>&1
echo "=== badcase 8B+27B $RUN_ID host=$(hostname) ==="
date -u
nvidia-smi
df -h /tmp || true

PORT=${ARNOLD_WORKER_0_PORT%%,*}
if [ -n "${PORT:-}" ]; then
  python3 -m http.server "$PORT" >/dev/null 2>&1 &
  echo "keepalive $PORT"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ENTRY=$M/code/reward/badcase/script/infer_badcase_qwen.sh
SMOKE_N=${SMOKE_N:-3}
MAX_NEW_8B=${MAX_NEW_8B:-700}
MAX_NEW_27B=${MAX_NEW_27B:-1024}
IDS_27B=$(cat "$M/code/reward/badcase/script/case_ids/qwen27b_case_ids.txt" 2>/dev/null)

# Node-local model copies are a big win (NAS single-stream reads are slow).
TMP_FREE_GB=$(df -BG --output=avail /tmp 2>/dev/null | tail -1 | tr -dc '0-9')
COPY8=0; COPY27=0
[ "${TMP_FREE_GB:-0}" -ge 100 ] && { COPY8=1; COPY27=1; }
echo "tmp_free_gb=$TMP_FREE_GB copy8=$COPY8 copy27=$COPY27"

pids=()
if [ "${SKIP_8B:-0}" != "1" ]; then
  echo "=== [GPU0] Qwen3-VL-8B: resume all 6 gen models -> $BAD/qwen1280 ==="
  ( CUDA_VISIBLE_DEVICES=0 BAD_CASE_NPROC=${NPROC_8B:-2} \
      COPY_MODEL=$COPY8 COPY_TARGET=/tmp/qwen8b \
      OUT_DIR=$BAD/qwen1280 \
      QWEN_MODEL=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3-VL-8B-Instruct \
      bash "$ENTRY" --max-new-tokens "$MAX_NEW_8B" --image-max-edge 1280 ) &
  pids+=($!)
fi

if [ "${SKIP_27B:-0}" != "1" ]; then
  (
    export CUDA_VISIBLE_DEVICES=1
    ARGS27=(--gen-models original,gpt_image_2_6_sunburst,nano_banana_2_1,qwen_image_2_1 --out-name qwen27b --thinking off)
    [ -n "$IDS_27B" ] && ARGS27+=(--case-ids "$IDS_27B")

    echo "=== [GPU1] Qwen3.8-27B smoke: $SMOKE_N case(s), thinking=off max_new=$MAX_NEW_27B ==="
    COPY_MODEL=$COPY27 COPY_TARGET=/tmp/qwen38 OUT_DIR=$BAD \
      QWEN_MODEL=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3.8-27B \
      bash "$ENTRY" "${ARGS27[@]}" --limit "$SMOKE_N" --max-new-tokens "$MAX_NEW_27B"
    rc=$?
    echo "SMOKE_27B rc=$rc"

    # A judge that cannot emit JSON is worse than no judge: verify before burning hours.
    ok28=$(tail -n "$((SMOKE_N + 2))" "$BAD/qwen27b.jsonl" 2>/dev/null | grep -c '"score": [0-9]')
    echo "SMOKE_27B scored_lines=$ok28"
    if [ "${ok28:-0}" -lt 1 ] && [ $rc -eq 0 ]; then
      echo "SMOKE_27B retry with max_new=$((MAX_NEW_27B * 2))"
      COPY_MODEL=0 OUT_DIR=$BAD \
        QWEN_MODEL=/tmp/qwen38 \
        bash "$ENTRY" "${ARGS27[@]}" --limit "$SMOKE_N" --force --max-new-tokens "$((MAX_NEW_27B * 2))"
      rc=$?
      ok28=$(tail -n "$((SMOKE_N + 2))" "$BAD/qwen27b.jsonl" 2>/dev/null | grep -c '"score": [0-9]')
      echo "SMOKE_27B retry scored_lines=$ok28 rc=$rc"
    fi

    if [ "${ok28:-0}" -lt 1 ]; then
      echo "ABORT_27B_JSON_BROKEN" | tee "$RD/ABORT_27B_JSON_BROKEN"
      exit 3
    fi
    if [ "${RUN_27B_FULL:-1}" = "1" ]; then
      echo "=== [GPU1] Qwen3.8-27B full subset (resume) ==="
      COPY_MODEL=0 OUT_DIR=$BAD \
        QWEN_MODEL=/tmp/qwen38 \
        bash "$ENTRY" "${ARGS27[@]}" --max-new-tokens "$MAX_NEW_27B"
      echo "FULL_27B rc=$?"
    fi
  ) &
  pids+=($!)
fi

rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "=== BADCASE_8B27B_DONE rc=$rc run=$RD ==="
pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true
exit "$rc"
