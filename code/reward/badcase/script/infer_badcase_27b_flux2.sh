#!/bin/bash
# Judge FLUX.2-dev outputs with Qwen3.8-27B on the 10-case subset, 2 GPUs (one shard each).
#
# The 27B 4-model subset deliberately excluded flux_2_dev, so this fills that cell of
# the judge table. 10 cases x 1 model = 10 items, ~100-125 s/item per replica.
#
# Notes baked in:
#  * QWEN_FAST_PATH=0 -> torch reference kernels; the FLA 0.2.2 gated-delta-rule kernel
#    produced degenerate output ("watch watch watch") and is what broke judging before.
#  * No tmp/badcase_env on PYTHONPATH for the same reason (that tree ships fla).
#  * libcuda/libnvidia-ml in this pod are 0-byte placeholders -> nvlib535 must come first.
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs"
PY=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python
MODEL=${QWEN_MODEL:-/mnt/local/localcache00/qwen38}
IDS=$(cat "$M/code/reward/badcase/script/case_ids/qwen27b_case_ids.txt" 2>/dev/null)
OUT=${OUT_DIR:-$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval}
STAMP=$(date -u +%Y%m%dT%H%M%S)

export QWEN_FAST_PATH=0
export LD_LIBRARY_PATH=/mnt/local/localcache00/nvlib535:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/mnt/local/localcache00/triton_cache
export TRITON_HOME=/mnt/local/localcache00/triton_home
mkdir -p "$TRITON_CACHE_DIR" "$TRITON_HOME"

cd "$M" || exit 1
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i "$PY" -u -m code.reward.badcase.inference.run_eval \
    --backend qwen --qwen-model "$MODEL" \
    --gen-models flux_2_dev --case-ids "$IDS" \
    --out-name flux2_qwen27b --shard-index "$i" --shard-count 2 \
    --max-new-tokens 1024 --image-max-edge 1280 --thinking off \
    --out-dir "$OUT" \
    > "$M/tmp/output/_runtime_logs/27b_flux2_shard$i.log" 2>&1 &
  echo "launched shard $i pid=$!"
done
wait
echo "BOTH_SHARDS_DONE $(date -u +%FT%TZ)"
