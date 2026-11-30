#!/bin/bash
# Qwen3.5-122B-A10B 本地部署 + query 生成（8×H100）。
# 流程：心跳 → 装 vLLM → 起 OpenAI 兼容服务 → 等就绪 → 在对比样本上跑 query 生成。
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
D=$M/data/carousel_reward/20261001_20261030_feed
C=$M/code/reward/ctr
RUN_ID=$(date -u +%Y%m%dT%H%M%S)
RD=$M/tmp/logs/arnold_qwen_$RUN_ID
mkdir -p "$RD"
PLOG=$RD/probe.log
export PLOG
echo "=== qwen query gen $RUN_ID host=$(hostname) ===" >> "$PLOG"

export HF_HOME=$M/tmp/hf_cache
export TRANSFORMERS_CACHE=$M/tmp/hf_cache
export NCCL_NET_PLUGIN=none
export OMP_NUM_THREADS=8

MODEL=$M/models/Qwen/Qwen3.8-27B
SAMPLE_GEM=$D/carousel_query/compare_ids_qwen_vs_gemini.json
SAMPLE_DS=$D/carousel_query/compare_ids_qwen_vs_deepseek.json
QCACHE=$D/carousel_query/qwen_compare_cache

# 1) 心跳（8 卡）+ 端口保活
bash "$C/scripts/start_gpu_heartbeat.sh" 8 "$RD" >> "$PLOG" 2>&1
PORT=${ARNOLD_WORKER_0_PORT%%,*}
[ -n "${PORT:-}" ] && { python3 -m http.server "$PORT" >/dev/null 2>&1 & echo "keepalive $PORT" >> "$PLOG"; }

# 2) 诊断
python3 - <<'PYDIAG' >> "$PLOG" 2>&1
import os, glob, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count() >= 8
m = "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/models/Qwen/Qwen3.8-27B"
shards = glob.glob(os.path.join(m, "*.safetensors"))
print("model dir", m, "shards", len(shards), "size GB", round(sum(os.path.getsize(f) for f in shards)/1e9, 1))
assert len(shards) >= 15, "model not fully downloaded"
open(os.environ["PLOG"], "a").write("DIAG_OK\n")
PYDIAG
grep -q '^DIAG_OK$' "$PLOG" 2>/dev/null || { echo "diag FAILED" >> "$PLOG"; exit 0; }

# 3) 安装 vLLM（只装一次；0.18 起支持 qwen3_5，配 cu128 的 torch 2.10 以适配 12.4 驱动）
VLLMDIR=$M/tmp/pylibs/vllm018_py311
if [ ! -f "$VLLMDIR/vllm/__init__.py" ]; then
  # vLLM 0.18 支持 qwen3_5，且 pin torch 2.10.0；torch 2.10 有 cu128 轮子（CUDA 12.x，可跑 12.4 驱动）
  echo "installing vllm 0.18 + torch 2.10 cu128 -> $VLLMDIR" >> "$PLOG"
  python3 -m pip install --no-compile --target "$VLLMDIR" \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      "vllm==0.18.0" "torch==2.10.0+cu128" "torchaudio==2.10.0+cu128" \
      >> "$RD/pip.log" 2>&1 || echo "PIP_FAILED" >> "$PLOG"
fi

# 4) 起服务（内部端口 18000；平台端口已用于 keepalive）
# 预检 + 兜底：retry → 重装 torch → 装到 pod 本地
preflight() {
  PYTHONPATH=$1 timeout 600 python3 -c "import torch; print('vllm-env torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available()); assert torch.cuda.is_available()" >> "$PLOG" 2>&1
}
OK=0
for t in 1 2 3; do
  if preflight "$VLLMDIR"; then OK=1; break; fi
  echo "preflight retry $t failed" >> "$PLOG"; sleep 30
done
if [ "$OK" != "1" ]; then
  echo "reinstalling torch 2.10 cu128 -> $VLLMDIR" >> "$PLOG"
  python3 -m pip install --no-compile --target "$VLLMDIR" --force-reinstall --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cu128 "torch==2.10.0+cu128" >> "$RD/pip_torch.log" 2>&1
  preflight "$VLLMDIR" && OK=1
fi
echo "preflight OK=$OK VLLMDIR=$VLLMDIR" >> "$PLOG"
[ "$OK" = "1" ] || { echo "TORCH BROKEN" >> "$PLOG"; exit 0; }

VLLM_PORT=18000
PYTHONPATH=$VLLMDIR setsid nohup python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name qwen3.8-27b \
    --tensor-parallel-size 8 --max-model-len 32768 \
    --gpu-memory-utilization 0.90 --limit-mm-per-prompt image=5 \
    --enable-prefix-caching --trust-remote-code \
    --port $VLLM_PORT > "$RD/vllm.log" 2>&1 &
echo "$(date -u +%T) vllm starting pid=$!" >> "$PLOG"

READY=0
for i in $(seq 1 180); do
  if curl -s --max-time 5 "http://127.0.0.1:$VLLM_PORT/v1/models" | grep -q qwen3.8; then READY=1; break; fi
  [ $((i % 30)) -eq 0 ] && echo "waiting vllm ${i}0s" >> "$PLOG"
  sleep 10
done
echo "$(date -u +%T) vllm ready=$READY after ${i}0s" >> "$PLOG"
tail -5 "$RD/vllm.log" >> "$PLOG" 2>&1
[ "$READY" = "1" ] || { echo "VLLM NOT READY" >> "$PLOG"; exit 0; }

# 5) 生成（同一套 prompt/证据，只换模型）：gemini 300 对照 + deepseek 400 对照
gen() {  # gen <ids-file> <out-name>
  local ids=$1 name=$2
  echo "$(date -u +%T) gen $name start" >> "$PLOG"
  python3 "$M/data_process/gen_carousel_queries.py" \
      --carousels-json "$D/carousel_info/carousels.json" \
      --url-parse-json "$D/url_parse/url_parse_res.json" \
      --search-ref-json "$M/data/carousel_reward/20261003_20261017_search_3d/search_carousel_post_hoc_show50.json" \
      --out-json "$D/carousel_query/carousel_query_gen_qwen38_$name.json" \
      --scores-json "$D/carousel_query/carousel_query_gen_qwen38_${name}_scores.json" \
      --cache-dir "$QCACHE" --ids-file "$ids" \
      --provider local --base-url "http://127.0.0.1:$VLLM_PORT/v1" --model qwen3.8-27b \
      --workers 16 --force > "$RD/gen_$name.log" 2>&1
  echo "$(date -u +%T) gen $name exit=$?" >> "$PLOG"
  tail -3 "$RD/gen_$name.log" >> "$PLOG" 2>&1
}
gen "$SAMPLE_GEM" vs_gemini300
gen "$SAMPLE_DS" vs_deepseek400

echo "$(date -u +%T) ALL_DONE" >> "$PLOG"
