#!/bin/bash
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
D=$M/data/carousel_reward/20261001_20261030_feed
PY=$M/.venv/bin/python
LOG=$M/tmp/logs/qwen_v2_run.log
OUT=$M/tmp/qwen_compare
echo "=== v2 run start $(date -u +%T) ===" >> "$LOG"
TP=1 MAXLEN=16384 VLLM_PORT=18000 bash "$M/data_process/start_qwen_server.sh" >> "$LOG" 2>&1
RC=$?; echo "server rc=$RC $(date -u +%T)" >> "$LOG"
[ $RC -ne 0 ] && { echo SERVER_FAILED >> "$LOG"; exit 1; }
"$PY" "$M/data_process/gen_carousel_queries.py" \
    --carousels-json "$D/carousel_info/carousels.json" \
    --url-parse-json "$D/url_parse/url_parse_res.json" \
    --search-ref-json "$M/data/carousel_reward/20261003_20261017_search_3d/search_carousel_post_hoc_show50.json" \
    --out-json "$OUT/qwen38_v2_deepseek100.json" \
    --scores-json "$OUT/qwen38_v2_deepseek100_scores.json" \
    --cache-dir "$OUT/cache_v2" \
    --ids-file "$OUT/ids_deepseek100.json" \
    --provider local --base-url http://127.0.0.1:18000/v1 --model qwen3.8-27b \
    --prompt-variant v2 --workers 4 --force >> "$LOG" 2>&1
echo "gen v2 rc=$? $(date -u +%T)" >> "$LOG"
echo "=== v2 run done $(date -u +%T) ===" >> "$LOG"
