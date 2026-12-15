#!/bin/bash
# 在 2xH100 worker 上跑 GRPO 三档验证：环境 → 服务 → 1 步 GRPO
# 用法（在 worker 内）： bash /mnt/bn/.../image_ads_agent/code/agent/script/diag_agent_gpu_verify.sh
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
LOG=/tmp/gpu_verify.log
say(){ echo "=== [$1] $(date '+%H:%M:%S') ==="; }

exec > >(tee -a "$LOG") 2>&1
cd "$M" || exit 9

say "0 硬件"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
nproc; free -g | head -2; df -h /tmp | tail -1

# 1) 环境（CUDA 可见性 + processor 多图；envs/venv_rl 仅存在于 GPU pod，本地 devbox 回退 .venv）
say "1 环境自检"
PY=code/agent/script/envs/venv_rl/bin/python
[ -x "$PY" ] || PY=.venv/bin/python
if [ -f code/agent/script/envs/check_env.py ]; then
  "$PY" code/agent/script/envs/check_env.py 2>&1 | tail -15
else
  echo "[SKIP] code/agent/script/envs/check_env.py not found (pod-only snapshot)"
fi

# 2) 服务：flux 出 2 张图 + CTR 打分（GPU1 出图，CTR 走 CPU）
say "2 服务冒烟（gen+ctr）"
GEN_DEVICE=cuda:1 SCORE_CLIP_DEVICE=cpu timeout 1800 "$PY" code/agent/script/smoke_test.py 2>&1 | tail -25

# 3) 1 步 GRPO
say "3 单步 GRPO"
timeout 3600 "$PY" code/agent/train/train_planner_policy_step.py --limit-cases 1 --group-size 2 --imgs-per-plan 1 --max-steps 1 2>&1 | tail -40

say "4 完成"
echo "gpu_verify done"