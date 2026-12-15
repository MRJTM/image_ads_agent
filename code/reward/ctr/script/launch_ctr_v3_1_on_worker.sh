#!/bin/bash
# Relaunch CTR RM v3.1 on a fresh GPU worker from the devbox (only mlx calls happen here; all compute on the worker).
#   bash code/reward/ctr/script/launch_ctr_v3_1_on_worker.sh <worker_id> [bootstrap|hb|full|parity|all] (default all)
#   NEW=<data dir> overrides the new window for train_ctr_rm_v3_1_full.sh (default tmp/benchmark/20260809_20261129_feed).
# Each step is a setsid'd script on the worker (no pkill/pgrep patterns in the login command line: they would match
# the login shell itself). Progress: tmp/output/_runtime_logs/ctr_rm_v3/{bootstrap.log, v31_full/full.log, parity_watch.log}.
set -u
W=${1:?worker id}; WHAT=${2:-all}
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent; S=$M/code/reward/ctr/script; L=$M/tmp/output/_runtime_logs/ctr_rm_v3
mkdir -p $L/v31_full
source $M/tmp/code_dev/20261204_仓库整理/env/mlxenv.sh 2>/dev/null || true
rl() { timeout 90 mlx worker login "$W" -- bash -lc "$1" >/dev/null 2>&1; }
if [ "$WHAT" = bootstrap ] || [ "$WHAT" = all ]; then
  rm -f $L/bootstrap.log
  rl "setsid nohup bash $S/prep_ctr_worker_bootstrap.sh > $L/bootstrap.log 2>&1 < /dev/null & sleep 1"
  for i in $(seq 1 60); do grep -q "BOOTSTRAP_OK\|FATAL\|rc=[1-9]" $L/bootstrap.log 2>/dev/null && break; sleep 5; done
  tail -n 3 $L/bootstrap.log
  grep -q BOOTSTRAP_OK $L/bootstrap.log || { echo "bootstrap failed"; exit 1; }
fi
if [ "$WHAT" = hb ] || [ "$WHAT" = all ]; then   # 8-card keep-alive right after bootstrap (pod python3 or venv wrapper)
  rl "setsid nohup bash $M/tmp/ctr_rm_v3/hb_start.sh > /dev/null 2>&1 < /dev/null & sleep 1"
  sleep 30; tail -n 3 $L/hb_start.log
fi
if [ "$WHAT" = full ] || [ "$WHAT" = all ]; then
  rl "NEW=${NEW:-} setsid nohup bash -c 'export NEW=\${NEW:-$M/tmp/benchmark/20260809_20261129_feed}; exec bash $S/train_ctr_rm_v3_1_full.sh' > $L/v31_full.out 2>&1 < /dev/null & sleep 2"
  sleep 5; tail -n 2 $L/v31_full/full.log
fi
if [ "$WHAT" = parity ] || [ "$WHAT" = all ]; then
  rl "setsid nohup bash $S/diag_ctr_gpu_parity_watch.sh > /dev/null 2>&1 < /dev/null & sleep 1"
  sleep 3; tail -n 1 $L/parity_watch.log
fi
