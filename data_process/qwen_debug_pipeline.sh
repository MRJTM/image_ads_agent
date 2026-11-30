#!/bin/bash
# 在调试 worker 上跑完整链路：预热模型 → 起 vLLM(TP=1) → smoke → 两个对比样本的生成。
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
D=$M/data/carousel_reward/20261001_20261030_feed
PY=$M/.venv/bin/python
LOG=$M/tmp/logs/qwen_pipeline.log
OUT=$M/tmp/qwen_compare
mkdir -p "$OUT" "$M/tmp/logs"
echo "=== pipeline start $(date -u +%T) host=$(hostname) ===" >> "$LOG"

"$PY" -c "import torch; print('torch', torch.__version__, 'avail', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())" >> "$LOG" 2>&1

# 1) 先把 18 个分片并行读进 page cache（冷读只有几 MB/s，预热后加载会快很多）
echo "prewarm start $(date -u +%T)" >> "$LOG"
( cd "$M/models/Qwen/Qwen3.8-27B" && ls *.safetensors | xargs -P 16 -I{} cat {} > /dev/null ) >> "$LOG" 2>&1
echo "prewarm done $(date -u +%T)" >> "$LOG"

# 2) 起服务
TP=1 MAXLEN=16384 VLLM_PORT=18000 bash "$M/data_process/start_qwen_server.sh" >> "$LOG" 2>&1
RC=$?
echo "server start rc=$RC $(date -u +%T)" >> "$LOG"
[ $RC -ne 0 ] && { echo "SERVER_FAILED" >> "$LOG"; exit 1; }

# 3) smoke 5 个
VLLM_BASE=http://127.0.0.1:18000/v1 bash "$M/data_process/smoke_qwen.sh" >> "$LOG" 2>&1
echo "smoke done $(date -u +%T)" >> "$LOG"

gen() {  # gen <ids> <out-name>
  local ids=$1 name=$2
  "$PY" "$M/data_process/gen_carousel_queries.py" \
      --carousels-json "$D/carousel_info/carousels.json" \
      --url-parse-json "$D/url_parse/url_parse_res.json" \
      --search-ref-json "$M/data/carousel_reward/20261003_20261017_search_3d/search_carousel_post_hoc_show50.json" \
      --out-json "$OUT/qwen38_$name.json" \
      --scores-json "$OUT/qwen38_${name}_scores.json" \
      --cache-dir "$OUT/cache" \
      --ids-file "$ids" \
      --provider local --base-url http://127.0.0.1:18000/v1 --model qwen3.8-27b \
      --workers 4 --force >> "$LOG" 2>&1
  echo "gen $name rc=$? $(date -u +%T)" >> "$LOG"
}

gen "$OUT/ids_deepseek100.json" vs_deepseek100
gen "$OUT/ids_gemini60.json" vs_gemini60

echo "=== pipeline done $(date -u +%T) ===" >> "$LOG"
