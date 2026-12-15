#!/bin/bash
# 受控启动 vLLM：单卡、限显存、限模型长度、硬超时 + 守护进程。
#
# 背景：上一台 8 卡 worker 在 vLLM 实验后整机挂掉（怀疑主机内存/显存被吃穿）。
# 这台服务器是共享的，挂机会影响别人，所以 vLLM 必须像危险品一样启动：
#   1) 只占一张卡，且这张卡上没有 flux / policy
#   2) --gpu-memory-utilization 0.25、--max-model-len 8192、--enforce-eager
#      （eager 模式跳过 CUDA Graph 捕获，避免启动瞬间的大块显存申请）
#   3) 守护进程每 2s 采样：进程 RSS > MAX_RSS_GB、或该卡显存 > MAX_GPU_GB → 立即 kill
#   4) 整体硬超时（默认 900s），到点必杀，绝不留后台进程
#
# 用法：
#   bash launch_vllm_guarded.sh <GPU_ID> <MODEL_DIR> [PORT] [MAX_SECONDS]
# 例：
#   bash launch_vllm_guarded.sh 7 /mnt/local/localcache00/qwen3vl8b 8123 900
set -u

# 统一把「缓存 / 临时 / pip / HF」导向云盘，避免打满开发机系统盘（/ 仅 125G）。
# 历史上 vLLM 环境装到一半把机器弄挂，就是 pip/TMPDIR 落在系统盘导致的。
if [ -f /mlx_devbox/users/caozhijie.07/bot/shared/cloud_disk_env.sh ]; then
  # shellcheck disable=SC1091
  . /mlx_devbox/users/caozhijie.07/bot/shared/cloud_disk_env.sh
fi
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
# vLLM wants a real fs for scratch and torch FileStore; FUSE (bytenas) is
# slow and unsupported for some paths.  Prefer node-local NVMe, fall back to
# /tmp on pods without the local cache mount.
if [ -d /mnt/local/localcache00 ]; then
  export TMPDIR=/mnt/local/localcache00/tmppip
else
  export TMPDIR=${TMPDIR:-/tmp}
fi
mkdir -p "$TMPDIR" 2>/dev/null || export TMPDIR=/tmp
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/mnt/bn/genai-global-apply-ml/zhijie/cache/pip}

GPU=${1:?gpu id}
MODEL=${2:?model dir}
PORT=${3:-8123}
MAXSEC=${4:-900}
MAX_RSS_GB=${MAX_RSS_GB:-120}
MAX_GPU_GB=${MAX_GPU_GB:-60}
GPU_UTIL=${GPU_UTIL:-0.55}
# Shared mode: the GRPO policy already owns this card (policy + vLLM on GPU0
# leaves every other card for FLUX), so the memory ceiling is relative to the
# footprint at launch instead of an absolute number.
ALLOW_SHARED=${ALLOW_SHARED:-0}
MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-8192}
# C9: 16 == G, so CASE_BATCH=2 cases queued behind each other inside the
# engine ("Running: 16 reqs" forever).  40 >= CASE_BATCH*G + slack.
MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-40}
# F2 (local data parallel): the caller may run with CUDA_VISIBLE_DEVICES=2,3
# and hand us the *local* index 1.  Map it to the physical card before it is
# used for nvidia-smi and for the engine's own CUDA_VISIBLE_DEVICES, otherwise
# every local rank would start its engine on physical GPU1.
PHYS_GPU="$GPU"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -r -a _CVD <<< "$CUDA_VISIBLE_DEVICES"
  if [[ "$GPU" =~ ^[0-9]+$ ]] && [ "$GPU" -lt "${#_CVD[@]}" ]; then
    PHYS_GPU="${_CVD[$GPU]}"
  fi
fi
# F2: VLLM_GLOBAL_SWEEP=0 (set by the 4-rank launcher) restricts every kill to
# this guard's own process group.  The legacy `pkill -f VLLM::EngineCore`
# would take down the engines of the other local ranks.
GLOBAL_SWEEP=${VLLM_GLOBAL_SWEEP:-1}
# vLLM reads VLLM_PORT as the base of its *internal* ports; the API port is
# passed explicitly, so drop it to keep 4 engines on one pod from probing
# each other's port ranges.
unset VLLM_PORT
# CRITICAL: the parent entry exports a PYTHONPATH that includes the repo .venv
# (its torch/vllm are built for a different torch ABI).  Leaving it set makes
# `import vllm` load .venv/vllm/_C.abi3.so -> "undefined symbol: _ZN3c10..."
# and the engine dies at startup.  The engine must see only its own venv.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONNOUSERSITE=1
LOGDIR=${LOGDIR:-/tmp/vllm_guard}
mkdir -p "$LOGDIR"
LOG="$LOGDIR/vllm_gpu${GPU}_$(date +%H%M%S).log"

VLLM_PGID=""
cleanup() {
  [ -n "${VLLM_PGID:-}" ] || return 0
  kill -9 -"$VLLM_PGID" 2>/dev/null || true
  [ "$GLOBAL_SWEEP" = "1" ] && pkill -9 -f "VLLM::EngineCore" 2>/dev/null
  return 0
}
trap cleanup EXIT TERM INT HUP

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

# ---------- 预检 ----------
log "preflight: gpu=$GPU phys_gpu=$PHYS_GPU model=$MODEL port=$PORT maxsec=${MAXSEC}s rss_cap=${MAX_RSS_GB}G gpu_cap=${MAX_GPU_GB}G"

mem_total=$(free -g | awk 'NR==2{print $2}')
mem_used=$(free -g | awk 'NR==2{print $3}')
mem_free=$(free -g | awk 'NR==2{print $4}')
# "available" (col 7) counts reclaimable page cache; "free" does not, and 4
# ranks reading the same staged weights fill the page cache, not the heap.
mem_avail=$(free -g | awk 'NR==2{print ($7 != "" ? $7 : $4)}')
MIN_AVAIL_GB=${VLLM_MIN_AVAIL_GB:-200}
log "host mem total=${mem_total}G used=${mem_used}G free=${mem_free}G available=${mem_avail}G"
if [ "${mem_avail:-0}" -lt "$MIN_AVAIL_GB" ]; then log "ABORT: host available mem < ${MIN_AVAIL_GB}G"; exit 2; fi

tmp_used=$(df -BG "${TMPDIR:-/tmp}" | awk 'NR==2{print $3}')
tmp_avail=$(df -BG "${TMPDIR:-/tmp}" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
log "tmp avail=${tmp_avail}G used=${tmp_used} (${TMPDIR:-/tmp})"
# TMPDIR/HF_HOME are redirected to the cloud disk above, so a small root FS is
# not a reason to abort; 20G covers vLLM's runtime scratch.
if [ "${tmp_avail:-0}" -lt 20 ]; then log "ABORT: tmp avail < 20G"; exit 2; fi

gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$PHYS_GPU" | tr -d ' ')
gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$PHYS_GPU" | tr -d ' ')
GPU_BASE_MB=${gpu_mem:-0}
log "gpu${GPU} before: mem=${gpu_mem}MiB util=${gpu_util}% shared=${ALLOW_SHARED}"
if [ "${gpu_mem:-0}" -gt 4000 ] && [ "$ALLOW_SHARED" != "1" ]; then
  log "ABORT: gpu${GPU} already has ${gpu_mem}MiB in use (另一进程在跑，换一张卡)"; exit 3
fi

# ---------- 启动 ----------
export CUDA_VISIBLE_DEVICES="$PHYS_GPU"
export VLLM_USE_V1=1
cd "$(dirname "$0")/../.." 2>/dev/null || true

# vLLM 0.11.1 + transformers 4.57.6: the only P2-validated combination for
# Qwen3-VL LoRA hot-swap (0.11.0 OOMs on adapter load).  The cloud-disk copy is
# used by default because GPU pods have no /mnt/local/localcache00.
PY=${VLLM_PY:-/mnt/bn/genai-global-apply-ml/zhijie/envs/venv_vllm2/bin/python}
[ -x "$PY" ] || { log "ABORT: missing $PY"; exit 4; }

# F6: the default MUST match vllm_backend.py (eager off = CUDA graphs on).  The
# shell used to default to eager=1 while python defaulted to 0, so an unset
# variable silently ran ~4x slower decode.  VllmGuard always exports an
# explicit 0/1 now; this default only matters for manual launches.
case "$(echo "${VLLM_ENFORCE_EAGER:-0}" | tr '[:upper:]' '[:lower:]' | tr -d ' ')" in
  ""|0|false|no|off) EAGER=0 ;;
  *) EAGER=1 ;;
esac
EAGER_FLAG=""
[ "$EAGER" = "1" ] && EAGER_FLAG="--enforce-eager"
log "launching vllm with $PY (eager=$EAGER enforce_eager=$EAGER max_num_seqs=$MAX_NUM_SEQS gpu_util=$GPU_UTIL)"
setsid "$PY" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name qwen3vl8b \
  --port "$PORT" --host 127.0.0.1 \
  --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  $EAGER_FLAG --disable-log-requests \
  --trust-remote-code ${VLLM_EXTRA_ARGS:-} >>"$LOG" 2>&1 &
VLLM_PGID=$!
sleep 1
log "vllm started pgid=$VLLM_PGID proc=$(ps -o pid=,ppid=,pgid=,stat=,cmd= -p "$VLLM_PGID" 2>&1 | head -1 | cut -c1-160)"

# ---------- 守护 ----------
start=$(date +%s)
while kill -0 "$VLLM_PGID" 2>/dev/null; do
  now=$(date +%s); elapsed=$((now - start))
  rss_gb=$(ps -o rss= -g "$VLLM_PGID" 2>/dev/null | awk '{s+=$1} END {printf "%d", s/1048576}')
  rss_gb=${rss_gb:-0}
  gmem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$PHYS_GPU" | tr -d ' ')
  if [ "$rss_gb" -gt "$MAX_RSS_GB" ]; then
    log "KILL: rss ${rss_gb}G > ${MAX_RSS_GB}G"; kill -9 -"$VLLM_PGID" 2>/dev/null; break
  fi
  if [ "${gmem:-0}" -gt "$((GPU_BASE_MB + MAX_GPU_GB * 1024))" ]; then
    log "KILL: gpu mem ${gmem}MiB > base ${GPU_BASE_MB} + ${MAX_GPU_GB}G"
    kill -9 -"$VLLM_PGID" 2>/dev/null; break
  fi
  if [ "$elapsed" -gt "$MAXSEC" ]; then
    log "KILL: timeout ${MAXSEC}s"; kill -9 -"$VLLM_PGID" 2>/dev/null; break
  fi
  [ $((elapsed % 30)) -eq 0 ] && log "alive ${elapsed}s rss=${rss_gb}G gpu_mem=${gmem}MiB"
  sleep 2
done

# If the API-server parent died on its own, the VLLM::EngineCore child (same
# pgid) is reparented to init and keeps the GPU memory. Reap the whole group.
wait "$VLLM_PGID" 2>/dev/null
CHILD_RC=$?
kill -9 -"$VLLM_PGID" 2>/dev/null
[ "$GLOBAL_SWEEP" = "1" ] && pkill -9 -f "VLLM::EngineCore" 2>/dev/null
sleep 2

log "vllm exited/terminated (child_rc=$CHILD_RC); final gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$PHYS_GPU" | tr -d ' ')MiB"
log "log tail:"; tail -25 "$LOG"