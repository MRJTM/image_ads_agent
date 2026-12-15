#!/bin/bash
# Fill the Qwen3-VL-8B judging gaps: 2 procs, one per GPU, resuming the existing
# badcase_eval/qwen1280/shard{0,1}/qwen.jsonl (keys already scored are skipped).
#
# 8B is ~17 GB bf16 -> two replicas fit on ONE card, but we spread one per GPU so
# each shard gets full SM. Model lives on node-local disk when available (FUSE
# imports cost 5-15 min per fresh pod).
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs"
PY=${BADCASE_PY:-/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python}
SRC=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3-VL-8B-Instruct
LOCAL_MODEL=/mnt/local/localcache00/qwen8b
B=$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval

export LD_LIBRARY_PATH=/mnt/local/localcache00/nvlib535:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/mnt/local/localcache00/triton_cache
export TRITON_HOME=/mnt/local/localcache00/triton_home
mkdir -p "$TRITON_CACHE_DIR" "$TRITON_HOME"

# Stage model locally if not there yet (parallel, ~1 min for 17G).
if [ "$(du -sm "$LOCAL_MODEL" 2>/dev/null | cut -f1 || echo 0)" -lt 15000 ]; then
  bash "$M/code/image_gen/script/prep_stage_dir_parallel.sh" "$SRC" "$LOCAL_MODEL" 16
fi
MODEL="$LOCAL_MODEL"

cd "$M" || exit 1
for i in 0 1; do
  mkdir -p "$B/qwen1280/shard$i"
  CUDA_VISIBLE_DEVICES=$i "$PY" -u -m code.reward.badcase.inference.run_eval \
    --backend qwen --qwen-model "$MODEL" \
    --shard-index "$i" --shard-count 2 \
    --image-max-edge 1280 --max-new-tokens 700 \
    --out-dir "$B/qwen1280/shard$i" \
    > "$M/tmp/output/_runtime_logs/8b_fill_shard$i.log" 2>&1 &
  echo "launched 8B shard $i pid=$!"
done
wait
echo "8B_FILL_DONE $(date -u +%FT%TZ)"
