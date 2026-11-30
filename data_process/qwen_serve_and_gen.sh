#!/bin/bash
# 起 vLLM(TP=1) → smoke → 两个对比样本生成（不重复预热，模型已在 page cache）。
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
D=$M/data/carousel_reward/20261001_20261030_feed
PY=$M/.venv/bin/python
LOG=$M/tmp/logs/qwen_serve_gen.log
OUT=$M/tmp/qwen_compare
mkdir -p "$OUT" "$M/tmp/logs"
echo "=== serve+gen start $(date -u +%T) ===" >> "$LOG"

TP=1 MAXLEN=16384 VLLM_PORT=18000 bash "$M/data_process/start_qwen_server.sh" >> "$LOG" 2>&1
RC=$?
echo "server rc=$RC $(date -u +%T)" >> "$LOG"
[ $RC -ne 0 ] && { echo SERVER_FAILED >> "$LOG"; exit 1; }

VLLM_BASE=http://127.0.0.1:18000/v1 bash "$M/data_process/smoke_qwen.sh" >> "$LOG" 2>&1
echo "smoke done $(date -u +%T)" >> "$LOG"

gen() {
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
echo "=== serve+gen done $(date -u +%T) ===" >> "$LOG"
