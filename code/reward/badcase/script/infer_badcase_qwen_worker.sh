#!/bin/bash
# Run Qwen3.8-27B badcase inference on a workspace GPU worker (e.g. worker 1174954).
#
#   mlx worker login 1174954 -- bash -lc \
#     'bash /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/code/reward/badcase/script/infer_badcase_qwen_worker.sh --limit 1'
#
# The script prefers a local copy of site-packages (fast imports); if it is
# absent it falls back to the shared NAS venv.
set -euo pipefail

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
PY=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python

if [ -d /tmp/bcenv/site-packages ]; then
  export PYTHONPATH=/tmp/bcenv/site-packages${PYTHONPATH:+:$PYTHONPATH}
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# fla/Triton compiles kernels on first use; keep the cache on local disk so
# subsequent processes (and restarts) reuse it.
export TRITON_CACHE_DIR=/tmp/triton_cache
export TRITON_HOME=/tmp/triton_home

cd "$M"
exec "$PY" -u -m code.reward.badcase.inference.run_eval --backend qwen "$@"
