#!/bin/bash
# 在 worker 上起 vLLM（OpenAI 兼容），默认 1 卡 TP=1；8 卡时 TP=8。
# 用法：TP=8 bash data_process/start_qwen_server.sh
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
PY=$M/.venv/bin/python
MODEL=$M/models/Qwen/Qwen3.8-27B
TP=${TP:-1}
PORT=${VLLM_PORT:-18000}
MAXLEN=${MAXLEN:-16384}
LOG=$M/tmp/logs/qwen_server_tp${TP}.log
mkdir -p "$M/tmp/logs"
export VLLM_ENGINE_READY_TIMEOUT_S=3600

pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 1
setsid nohup "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name qwen3.8-27b \
    --tensor-parallel-size "$TP" --max-model-len "$MAXLEN" \
    --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image": 5}'  \
    --enable-prefix-caching --trust-remote-code --gdn-prefill-backend triton \
    --port "$PORT" > "$LOG" 2>&1 &

for i in $(seq 1 120); do
  if curl -s --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q qwen3.8; then
    echo "SERVER_READY port=$PORT tp=$TP after ${i}0s"
    exit 0
  fi
  [ $((i % 12)) -eq 0 ] && echo "waiting ${i}0s"
  sleep 10
done
echo "SERVER_TIMEOUT"; tail -30 "$LOG"; exit 1
