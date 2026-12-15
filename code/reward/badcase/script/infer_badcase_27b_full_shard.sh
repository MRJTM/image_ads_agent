#!/bin/bash
# Run ONE shard of the Qwen3.8-27B full-coverage pass (phase B: the 7 non-flux models).
# Invoked per pod by the dev-box orchestrator so 2 pods x 2 GPUs = 4 replicas.
#
# Usage: bash infer_badcase_27b_full_shard.sh <shard_index> <shard_count> [local_gpu]
#   shard_index/count partition the (case, gen_model) space; run_eval resumes by
#   skipping keys already present in the shared qwen27b_full.jsonl.
set -u
IDX=${1:?shard index}
CNT=${2:?shard count}
GPU=${3:-$((IDX % 2))}
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
PY=${BADCASE_PY:-/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python}
MODEL=${QWEN_MODEL:-/mnt/local/localcache00/qwen38}
OUT=${OUT_DIR:-$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval}
MODELS=${GEN_MODELS:-original,gpt_image_2_6_sunburst,nano_banana_2_1,qwen_image_2_1,minimax_h3_image,qwen_image_edit_2511,flux_3_klein}

export QWEN_FAST_PATH=0                       # torch reference kernels; fla 0.2.2 degenerates on 27B
export LD_LIBRARY_PATH=/mnt/local/localcache00/nvlib535:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/mnt/local/localcache00/triton_cache
export TRITON_HOME=/mnt/local/localcache00/triton_home
mkdir -p "$TRITON_CACHE_DIR" "$TRITON_HOME"

cd "$M" || exit 1
exec env CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m code.reward.badcase.inference.run_eval \
  --backend qwen --qwen-model "$MODEL" \
  --gen-models "$MODELS" --out-name qwen27b_full \
  --shard-index "$IDX" --shard-count "$CNT" \
  --max-new-tokens 1024 --image-max-edge 1280 --thinking off \
  --out-dir "$OUT"
