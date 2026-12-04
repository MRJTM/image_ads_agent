#!/bin/bash
# Feed window pipeline: Hive pull -> pairs -> URIs/URLs -> carousel json -> ctr20 -> strict (image-valid only) -> labels/folds -> summary.
# (The 20261101 pilot ran before the strict gate existed: its pairs_strict_ctr20 is ungated.)
# usage: bash code/data_process/feed_pull/run_pipeline.sh <data_dir_rel> <start> <end> [exclude_start exclude_end]
#   e.g. bash code/data_process/feed_pull/run_pipeline.sh tmp/benchmark/carousel_reward/20261101_20261101_feed_pilot 20261101 20261101
# env: HIVE_PRE_SQL (owner-sanctioned statements prepended to every Hive query; empty by default)
#      SPLIT (OOT cut yyyymmdd for labels; default last date - 13 days), SKIP_PULL=1, STEPS="pull pairs urls carousel ctr20 labels summary"
# Every step appends {"step","rc","secs"} to <data_dir>/pipeline_steps.jsonl; logs in tmp/logs/feed_pull/.
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd "$M"
D=$1; S=$2; E=$3; XS=${4:-}; XE=${5:-}
P=code/data_process/feed_pull
PY="nice -n 19 python3"
mkdir -p "$D" tmp/logs/feed_pull
TAG=$(basename "$D")
STEPS=${STEPS:-"pull pairs urls carousel ctr20 strict labels summary"}
step() {  # step <name> <cmd...>
  local name=$1; shift
  case " $STEPS " in *" $name "*) ;; *) echo "[skip] $name"; return 0;; esac
  local t0=$(date +%s)
  echo "[step] $name: $*"
  "$@" >> "tmp/logs/feed_pull/${TAG}_${name}.log" 2>&1
  local rc=$?
  local t1=$(date +%s)
  echo "{\"step\": \"$name\", \"rc\": $rc, \"secs\": $((t1 - t0)), \"at\": \"$(date '+%F %T')\"}" >> "$D/pipeline_steps.jsonl"
  echo "[step] $name rc=$rc $((t1 - t0))s"
  [ $rc -eq 0 ] || { echo "STOP at $name (see tmp/logs/feed_pull/${TAG}_${name}.log)"; exit $rc; }
}
X=""; [ -n "$XS" ] && X="--exclude-start $XS --exclude-end $XE"
step pull     $PY $P/pull_units.py --out-dir "$D" --start "$S" --end "$E" $X
step pairs    $PY $P/build_pairs.py --data-dir "$D" --no-strict
step urls     $PY $P/fetch_urls.py --data-dir "$D" --rpc-workers "${RPC_WORKERS:-8}" --http-workers "${HTTP_WORKERS:-8}"
step carousel $PY code/data_process/build_carousel_json.py --pairs-csv "$D/feed_pairs_all_v2_with_img_url.csv" --out "$D/carousel_info/carousels.json"
step ctr20    $PY $P/build_pairs.py --data-dir "$D" --ctr20-from-img-csv
step strict   $PY $P/build_pairs.py --data-dir "$D" --strict-valid-only
SP=""; [ -n "${SPLIT:-}" ] && SP="--split $SPLIT"
step labels   $PY $P/make_labels_folds.py --data-dir "$D" $SP
step summary  $PY $P/summarize.py --data-dir "$D"
echo ALL_DONE
