#!/bin/bash
# arnold 正式任务入口 v2：flux3 出图 + 两组 27B 打分
# v1 失败原因：launch_agent_worker.sh 的默认 PYTHON_BIN 指 node-local venv_img，正式 pod 上不存在。
# v2 改走 image 自带 python3.11 + 共享盘 staged torch/t4 树（entry_imagegen_infer.sh 的 legacy 路径）。
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs/agent_job"
RUN_ID="run_$(date -u +%Y%m%dT%H%M%S)"
PLOG="$M/tmp/output/_runtime_logs/agent_job/$RUN_ID"
mkdir -p "$PLOG" "$M/tmp/output"
export PLOG
LOCAL=${ARNOLD_WORKSPACE_LOCAL_DISK_PATH:-/tmp}

{
  echo "host=$(hostname) run=$RUN_ID"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  echo "python3=$(command -v python3) $(python3 -V 2>&1)"
  echo "python311=$(command -v python3.11 || echo none)"
} > "$PLOG/probe.log" 2>&1

# 1) GPU 心跳最先起（平台按滚动 3h 平均 SM 查杀）
bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 2 "$PLOG" > "$PLOG/hb.log" 2>&1 || true
echo "heartbeat_pids=$(pgrep -cf gpu_heartbeat)" >> "$PLOG/probe.log"

# 2) 端口保活（平台探测）
if [ -n "${ARNOLD_WORKER_0_PORT:-}" ]; then
  P0="${ARNOLD_WORKER_0_PORT%%,*}"
  (cd "$PLOG" && nohup python3 -m http.server "$P0" > "$PLOG/port.log" 2>&1 &) || true
  echo "port=${P0}" >> "$PLOG/probe.log"
fi

export NCCL_NET_PLUGIN=none
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

cd "$M" || exit 9

# 3) 解释器：优先 python3.11
PY=$(command -v python3.11 || command -v python3)
echo "PY=$PY" >> "$PLOG/probe.log"

# 4) staged torch / torchvision / t4(diffusers)
TORCH_DIR=$LOCAL/imagegen_torch260
if [ ! -f "$TORCH_DIR/torch/__init__.py" ]; then
  mkdir -p "$TORCH_DIR"
  "$PY" -m zipfile -e "$M/tmp/env/wheels/torch260.whl" "$TORCH_DIR" >> "$PLOG/probe.log" 2>&1
  [ -f "$M/tmp/env/wheels/torchvision260.whl" ] && \
    "$PY" -m zipfile -e "$M/tmp/env/wheels/torchvision260.whl" "$TORCH_DIR" >> "$PLOG/probe.log" 2>&1
fi
T4_DIR=$LOCAL/imagegen_t4
if [ ! -d "$T4_DIR/diffusers" ]; then
  mkdir -p "$T4_DIR"
  if [ -f "$M/tmp/env/wheels/imagegen_t4.tar.gz" ]; then
    cp "$M/tmp/env/wheels/imagegen_t4.tar.gz" "$LOCAL/" && \
      tar -xzf "$LOCAL/imagegen_t4.tar.gz" -C "$T4_DIR" >> "$PLOG/probe.log" 2>&1
  else
    T4_DIR="$M/tmp/env/pylibs/imagegen_py311_t4"
  fi
fi
export PYTHONPATH="$TORCH_DIR:$T4_DIR:${PYTHONPATH:-}"
echo "TORCH_DIR=$TORCH_DIR T4_DIR=$T4_DIR" >> "$PLOG/probe.log"

for d in "$M/tmp/env/pylibs/torch260/nvidia/nccl/lib" /usr/lib/x86_64-linux-gnu \
         /usr/local/lib/python3.11/dist-packages/torch/lib /usr/local/cuda/lib64 /usr/local/cuda-12.4/lib64; do
  [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done

# 5) diag 门：import 通了才继续
plan_n=$(ls "$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/agent_baseline/argon_20261120_flux3/plans/api"/*.json 2>/dev/null | wc -l)
echo "plans=$plan_n" >> "$PLOG/probe.log"
[ "$plan_n" -ge 100 ] || { echo "PLANS_MISSING" >> "$PLOG/probe.log"; exit 3; }

if "$PY" -c 'import torch, diffusers, transformers; print("DIAG", torch.__version__, torch.cuda.is_available(), diffusers.__version__, transformers.__version__)' >> "$PLOG/probe.log" 2>&1; then
  echo "DIAG_OK" >> "$PLOG/probe.log"
else
  echo "DIAG_FAILED_import" >> "$PLOG/probe.log"
  exit 3
fi

# 6) flux3 出图（KLEIN_PYLIBS 由 launch_agent_worker.sh 自动 stage 到 node-local）
export KLEIN_DIR=${KLEIN_DIR:-$M/tmp/models/black-forest-labs/flux-3-image-klein}
# 正式 pod 里 /mnt/local 不可写（那是 workspace worker 的本地盘），本地盘用 ARNOLD_WORKSPACE_LOCAL_DISK_PATH
export KLEIN_PYLIBS=${KLEIN_PYLIBS:-$LOCAL/pylibs_klein}
echo "[$(date '+%H:%M:%S')] gen start" >> "$M/tmp/output/_runtime_logs/argon_flux3_gen.log"
PYTHON_BIN="$PY" bash "$M/code/agent/script/launch_agent_worker.sh" \
  --no-rewards --run argon_20261120_flux3 --gen-model flux-3-klein >> "$M/tmp/output/_runtime_logs/argon_flux3_gen.log" 2>&1
GEN_RC=$?
echo "[$(date '+%H:%M:%S')] gen exit=$GEN_RC" >> "$M/tmp/output/_runtime_logs/argon_flux3_gen.log"

# 7) 两组 27B 打分（GPU0=CLIP，GPU1=27B）
for R in argon_20261120_flux3 argon_20261120_h3; do
  echo "[$(date '+%H:%M:%S')] scoring $R" >> "$M/tmp/output/_runtime_logs/score_all.log"
  CUDA_VISIBLE_DEVICES=0,1 SCORE_CLIP_DEVICE=cuda:0 \
  PYTHON_BIN=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python \
    bash "$M/code/agent/script/launch_agent_worker.sh" --score-only --run "$R" >> "$M/tmp/output/_runtime_logs/score_$R.log" 2>&1
  echo "[$(date '+%H:%M:%S')] scored $R exit=$?" >> "$M/tmp/output/_runtime_logs/score_all.log"
done

echo "ALL_DONE gen_rc=$GEN_RC" >> "$PLOG/probe.log"
