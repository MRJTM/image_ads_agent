#!/bin/bash
# Qwen3.8-27B judge over ALL images, two phases, 2 GPUs (one shard per GPU).
#
# Phase A: flux_2_dev x 100 cases  -> badcase_eval/flux2_qwen27b*.jsonl  (~55 min)
# Phase B: the other 7 gen models x 100 cases -> badcase_eval/qwen27b_full*.jsonl (~11 h)
# Resume-friendly: run_eval skips (carousel_id, gen_model) keys already in its jsonl.
#
# Hard-won config:
#  * QWEN_FAST_PATH=0  -> torch reference kernels. The FLA 0.2.2 gated-delta-rule
#    kernel emitted degenerate text ("watch watch watch") and broke every judge call.
#  * tmp/badcase_env must NOT be on PYTHONPATH (it ships fla).
#  * LD_LIBRARY_PATH must start with /mnt/local/localcache00/nvlib535: the pod's
#    libcuda.so.1 / libnvidia-ml.so.1 are 0-byte placeholders otherwise.
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs"
PY=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python
MODEL=${QWEN_MODEL:-/mnt/local/localcache00/qwen38}
OUT=${OUT_DIR:-$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval}

export QWEN_FAST_PATH=0
export LD_LIBRARY_PATH=/mnt/local/localcache00/nvlib535:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/mnt/local/localcache00/triton_cache
export TRITON_HOME=/mnt/local/localcache00/triton_home
mkdir -p "$TRITON_CACHE_DIR" "$TRITON_HOME"
cd "$M" || exit 1

run_phase() {
  local tag="$1" models="$2" outname="$3"
  echo "PHASE_START $tag $models $(date -u +%FT%TZ)"
  pids=()
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i "$PY" -u -m code.reward.badcase.inference.run_eval \
      --backend qwen --qwen-model "$MODEL" \
      --gen-models "$models" --out-name "$outname" \
      --shard-index "$i" --shard-count 2 \
      --max-new-tokens 1024 --image-max-edge 1280 --thinking off \
      --out-dir "$OUT" > "$M/tmp/output/_runtime_logs/27b_all_${tag}_shard$i.log" 2>&1 &
    pids+=($!)
    echo "  $tag shard$i pid=$!"
  done
  for p in "${pids[@]}"; do wait "$p" || echo "  shard rc=$?"; done
  echo "PHASE_DONE $tag $(date -u +%FT%TZ)"
}

run_phase flux flux_2_dev flux2_qwen27b
run_phase rest original,gpt_image_2_6_sunburst,nano_banana_2_1,qwen_image_2_1,minimax_h3_image,qwen_image_edit_2511,flux_3_klein qwen27b_full
echo "ALL_PHASES_DONE $(date -u +%FT%TZ)"
