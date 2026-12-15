#!/bin/bash
# arnold 正式任务入口 v4：只做 27B 打分（两组并行，各占一张 H100，CLIP 走 CPU）
# v2/v3 的教训：出图阶段 export 的 PYTHONPATH（staged torch/t4）会污染 unifiedreward
# 解释器，导致 "Failed to load PyTorch C extensions" —— 打分必须 env -u PYTHONPATH。
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs/agent_job"
RUN_ID="run_$(date -u +%Y%m%dT%H%M%S)"
PLOG="$M/tmp/output/_runtime_logs/agent_job/$RUN_ID"
mkdir -p "$PLOG" "$M/tmp/output"
export PLOG

{
  echo "host=$(hostname) run=$RUN_ID mode=score_only"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
} > "$PLOG/probe.log" 2>&1

# GPU 心跳（两张卡都要压住，否则低利用率被回收）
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

UR=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python
echo "UR=$UR" >> "$PLOG/probe.log"
# 关键：清掉可能继承来的 PYTHONPATH
env -u PYTHONPATH "$UR" -c 'import torch; print("DIAG torch", torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())' >> "$PLOG/probe.log" 2>&1 \
  || { echo "DIAG_FAILED_torch" >> "$PLOG/probe.log"; exit 3; }
echo "DIAG_OK" >> "$PLOG/probe.log"

score_one() {  # $1=run  $2=gpu index
  local R=$1 G=$2
  echo "[$(date '+%H:%M:%S')] scoring $R on gpu$G" >> "$M/tmp/output/_runtime_logs/score_all.log"
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$G" SCORE_CLIP_DEVICE=cpu SCORE_QWEN_DEVICE=cuda:0 \
    PYTHON_BIN="$UR" \
    bash "$M/code/agent/script/launch_agent_worker.sh" --score-only --run "$R" >> "$M/tmp/output/_runtime_logs/score_$R.log" 2>&1
  echo "[$(date '+%H:%M:%S')] scored $R on gpu$G exit=$?" >> "$M/tmp/output/_runtime_logs/score_all.log"
}

score_one argon_20261120_flux3 0 &
P1=$!
score_one argon_20261120_h3 1 &
P2=$!
wait $P1 $P2
echo "ALL_DONE" >> "$PLOG/probe.log"