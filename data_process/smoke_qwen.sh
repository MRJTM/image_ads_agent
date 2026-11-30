#!/bin/bash
# 在已起好 vLLM 的机器上跑 5 个 carousel 的 smoke，验证 prompt/JSON/质量。
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
D=$M/data/carousel_reward/20261001_20261030_feed
PY=$M/.venv/bin/python
OUTDIR=$M/tmp/qwen_smoke
mkdir -p "$OUTDIR"

$PY "$M/data_process/gen_carousel_queries.py" \
    --carousels-json "$D/carousel_info/carousels.json" \
    --url-parse-json "$D/url_parse/url_parse_res.json" \
    --search-ref-json "$M/data/carousel_reward/20261003_20261017_search_3d/search_carousel_post_hoc_show50.json" \
    --out-json "$OUTDIR/out.json" \
    --scores-json "$OUTDIR/scores.json" \
    --cache-dir "$OUTDIR/cache" \
    --ids-file "$OUTDIR/ids5.json" \
    --provider local --base-url ${VLLM_BASE:-http://127.0.0.1:18000/v1} --model qwen3.8-27b \
    --workers 2 --force 2>&1 | tail -20
