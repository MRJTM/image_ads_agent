#!/bin/bash
# Start / restart the Qwen3-VL-8B gap-fill on this pod: 2 procs, one per GPU,
# resuming badcase_eval/qwen1280/shard{0,1}/qwen.jsonl.
#
# Patterns live in this file (not on the caller's command line) so `pkill -f` cannot
# match the `mlx worker login` shell that invoked us.
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs"
PY=${BADCASE_PY:-/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python}
SRC=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3-VL-8B-Instruct
LOCAL=/mnt/local/localcache00/qwen8b
B=$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval

SELF=$$
for p in $(pgrep -f 'infer_badcase_8b_fill'); do [ "$p" = "$SELF" ] && continue; kill "$p" 2>/dev/null || true; done
for p in $(pgrep -f 'qwen-model /mnt/local/localcache00/qwen8b'); do [ "$p" = "$SELF" ] && continue; kill "$p" 2>/dev/null || true; done
sleep 2

MSZ=$(du -sm "$LOCAL" 2>/dev/null | cut -f1); MSZ=${MSZ:-0}
if [ "$MSZ" -lt 15000 ]; then
  bash "$M/code/image_gen/script/prep_stage_dir_parallel.sh" "$SRC" "$LOCAL" 16 \
    > "$M/tmp/output/stage_qwen8b_$(hostname | tail -c 6).log" 2>&1
fi

export LD_LIBRARY_PATH=/mnt/local/localcache00/nvlib535:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/mnt/local/localcache00/triton_cache
export TRITON_HOME=/mnt/local/localcache00/triton_home
mkdir -p "$TRITON_CACHE_DIR" "$TRITON_HOME"

bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 2 "$M/tmp/output" >/dev/null 2>&1 || true

cd "$M" || exit 1
for i in 0 1; do
  mkdir -p "$B/qwen1280/shard$i"
  setsid nohup env CUDA_VISIBLE_DEVICES=$i "$PY" -u -m code.reward.badcase.inference.run_eval \
    --backend qwen --qwen-model "$LOCAL" \
    --shard-index "$i" --shard-count 2 \
    --image-max-edge ${IMAGE_EDGE:-1280} --max-new-tokens ${MAX_NEW:-1400} \
    --out-dir "$B/qwen1280/shard$i" \
    > "$M/tmp/output/_runtime_logs/8b_fill_shard$i.log" 2>&1 < /dev/null &
  echo "launched 8B shard $i pid=$!"
done
sleep 5
echo "procs=$(pgrep -fc 'qwen-model /mnt/local/localcache00/qwen8b')"
