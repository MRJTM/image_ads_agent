#!/bin/bash
# Restart the 27B judging run on this pod without killing the caller.
#
# The earlier ssh 255 storms were self-inflicted: `pkill -f infer_badcase_27b_full_2gpu`
# run through `mlx worker login -- bash -lc "..."` matches the login shell's OWN
# command line (it contains that string) and kills the session before it returns.
# Keeping the patterns inside this file fixes that: the caller's cmdline only has
# "infer_badcase_27b_restart.sh", so nothing matches it.
#
# Usage: bash infer_badcase_27b_restart.sh "<shardA shardB>" [shard_count]
set -u
SH=${1:-"0 1"}
CNT=${2:-4}
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
VENV_LOCAL=/mnt/local/localcache00/venv_badcase

SELF=$$
for p in $(pgrep -f 'infer_badcase_27b_full_2gpu'); do
  [ "$p" = "$SELF" ] && continue
  kill "$p" 2>/dev/null || true
done
for p in $(pgrep -f 'prep_stage_venv_parallel'); do
  [ "$p" = "$SELF" ] && continue
  kill "$p" 2>/dev/null || true
done
pkill -f 'out-name qwen27b_full' 2>/dev/null || true
sleep 2
rm -rf "$VENV_LOCAL"

cd "$M" || exit 1
SKIP_VENV=1 SHARDS="$SH" SHARD_COUNT="$CNT" \
  setsid nohup bash "$M/code/reward/badcase/script/infer_badcase_27b_full_2gpu.sh" \
  > "$M/tmp/output/27b_entry_$(hostname | tail -c 6).log" 2>&1 < /dev/null &
sleep 5
echo "restarted shards=$SH; entry_pid=$(pgrep -f 'badcase/script/infer_badcase_27b_full_2gpu.sh' | head -1)"
