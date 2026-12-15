#!/bin/bash
# arnold 正式任务入口 v5：27B 打分（先把 27B 权重从 FUSE 并行 stage 到 pod 本地盘，再两组并行打分）
# v4 失败原因：badcase 判官把权重路径写死 /mnt/local/localcache00/qwen38（workspace worker 路径），
#             arnold pod 上不存在 → 每条 case 1.8s 快速返回 score=null。
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs/agent_job"
SRC27=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3.8-27B
RUN_ID="run_$(date -u +%Y%m%dT%H%M%S)"
PLOG="$M/tmp/output/_runtime_logs/agent_job/$RUN_ID"
mkdir -p "$PLOG" "$M/tmp/output"
export PLOG
LOCAL=${ARNOLD_WORKSPACE_LOCAL_DISK_PATH:-/tmp}
DST27=$LOCAL/qwen38

{
  echo "host=$(hostname) run=$RUN_ID mode=score_only_local27b"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  df -h "$LOCAL" | tail -1
} > "$PLOG/probe.log" 2>&1

bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 2 "$PLOG" > "$PLOG/hb.log" 2>&1 || true
echo "heartbeat_pids=$(pgrep -cf gpu_heartbeat)" >> "$PLOG/probe.log"
if [ -n "${ARNOLD_WORKER_0_PORT:-}" ]; then
  P0="${ARNOLD_WORKER_0_PORT%%,*}"
  (cd "$PLOG" && nohup python3 -m http.server "$P0" > "$PLOG/port.log" 2>&1 &) || true
fi

export NCCL_NET_PLUGIN=none
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$M" || exit 9

# 1) 并行 stage 27B 权重到本地盘（FUSE 单流只有 ~8MB/s，18 分片并行）
if [ ! -f "$DST27/config.json" ]; then
  mkdir -p "$DST27"
  echo "STAGE_START $(date -u +%FT%TZ)" >> "$PLOG/probe.log"
  ( cd "$SRC27" && find . -maxdepth 1 -type f -print0 | xargs -0 -P 18 -I{} cp -a {} "$DST27"/ ) >> "$PLOG/stage.log" 2>&1
  echo "STAGE_DONE $(date -u +%FT%TZ) size=$(du -sh "$DST27" | cut -f1)" >> "$PLOG/probe.log"
fi
[ -f "$DST27/config.json" ] || { echo "STAGE_FAILED" >> "$PLOG/probe.log"; exit 3; }

UR=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python
env -u PYTHONPATH "$UR" -c 'import torch; print("DIAG torch", torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())' >> "$PLOG/probe.log" 2>&1 \
  || { echo "DIAG_FAILED_torch" >> "$PLOG/probe.log"; exit 3; }
echo "DIAG_OK QWEN27B_MODEL=$DST27" >> "$PLOG/probe.log"

score_one() {  # $1=run $2=gpu
  local R=$1 G=$2
  echo "[$(date '+%H:%M:%S')] scoring $R on gpu$G" >> "$M/tmp/output/_runtime_logs/score_all.log"
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$G" SCORE_CLIP_DEVICE=cpu SCORE_QWEN_DEVICE=cuda:0 \
    QWEN27B_MODEL="$DST27" PYTHON_BIN="$UR" \
    bash "$M/code/agent/script/launch_agent_worker.sh" --score-only --force --run "$R" >> "$M/tmp/output/_runtime_logs/score_$R.log" 2>&1
  echo "[$(date '+%H:%M:%S')] scored $R on gpu$G exit=$?" >> "$M/tmp/output/_runtime_logs/score_all.log"
}

score_one argon_20261120_flux3 0 &
P1=$!
score_one argon_20261120_h3 1 &
P2=$!
wait $P1 $P2
echo "ALL_DONE" >> "$PLOG/probe.log"