#!/bin/bash
# GPU 心跳 wrapper（幂等）。用法: bash launch_gpu_heartbeat.sh <卡数> <日志目录>
# 目的：arnold 平台对"声明了 GPU 但利用率长期 0%"的 trial 会回收；
#      训练起跑前的 import / 加载阶段必须有 SM 占用垫住。
set -u
N=${1:-1}
LOGDIR=${2:-/tmp}
mkdir -p "$LOGDIR"
LOG="$LOGDIR/gpu_heartbeat.log"

if pgrep -f "gpu_heartbeat.py" >/dev/null 2>&1; then
  echo "[hb] already running"
  exit 0
fi

HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON_BIN:-python3}
nohup "$PY" "$HERE/gpu_heartbeat.py" "$LOG" >/dev/null 2>&1 &
echo "[hb] started pid=$! n_gpu=$N log=$LOG"
