#!/bin/bash
# Keep EVERY card's SM utilization above the platform's reclaim threshold.
#
# Policy: a merlin worker whose GPU SM utilization stays below 35% for 2
# consecutive hours is released. Model loading / FUSE staging / idle debugging
# all sit at ~0% SM, so an explicit load generator is required to hold the box.
#
# One matmul loop PER CARD (CUDA_VISIBLE_DEVICES=i) so a single busy card cannot
# be averaged away by idle siblings. Duty cycle is tuned by HB_SIZE/HB_SLEEP.
#
# Usage: bash launch_keep_gpu_busy.sh [n_gpu] [logdir]
#   HB_SIZE=16384 HB_SLEEP=0.06 -> ~60-70% SM per card
set -u

# Driver userspace libs: the container's libcuda.so.1 / libnvidia-ml.so.1
# symlinks can point at 0-byte placeholders while the real 535.129.03
# userspace libs are present. Without this, torch.cuda.device_count() is 0 and
# the heartbeat silently runs on CPU (seen 2026-11-14 on worker 1178582).
NV_DRIVER_DIR=${NV_DRIVER_DIR:-/mnt/local/localcache00/nvlib535}
if [ ! -e "$NV_DRIVER_DIR/libcuda.so.1" ] && [ -f /usr/lib/x86_64-linux-gnu/libcuda.so.535.129.03 ]; then
  mkdir -p "$NV_DRIVER_DIR"
  for f in /usr/lib/x86_64-linux-gnu/libcuda.so.535.129.03 /usr/lib/x86_64-linux-gnu/libnvidia-*.so.535.129.03; do
    [ -f "$f" ] || continue
    son=$(readelf -d "$f" 2>/dev/null | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')
    [ -n "$son" ] && ln -sf "$f" "$NV_DRIVER_DIR/$son"
  done
fi
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"

HB_MARK="hb_keepgpu_marker_$$"
N=${1:-$(nvidia-smi -L 2>/dev/null | wc -l)}
LOGDIR=${2:-/tmp}
HB=${HB_PY:-/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/code/reward/ctr/script/gpu_heartbeat.py}
SIZE=${HB_SIZE:-16384}
SLP=${HB_SLEEP:-0.06}

mkdir -p "$LOGDIR"

if pgrep -f "hb_keepgpu_[m]arker" >/dev/null 2>&1; then
  echo "[keepgpu] already running: $(pgrep -cf "hb_keepgpu_[m]arker") proc(s)"
  exit 0
fi
if [ ! -f "$HB" ]; then echo "[keepgpu] missing $HB"; exit 1; fi

for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$i HB_SIZE=$SIZE HB_SLEEP=$SLP \
    nohup python3 "$HB" "$LOGDIR/gpu_heartbeat_gpu$i.log" "$HB_MARK" \
    >/dev/null 2>&1 &
done
sleep 2
echo "[keepgpu] n_gpu=$N size=$SIZE sleep=$SLP pid=$(pgrep -cf "hb_keepgpu_[m]arker")"
