#!/bin/bash
# plan-CTR GRPO on ONE 8-GPU pod as 4 data-parallel ranks x 2 cards
# (fullreview 2026-11-29, F2 option A).
#
#   rank r : CUDA_VISIBLE_DEVICES = <policy_r>,<vllm_r>   (pairs from GPU_PLAN)
#            policy + plan-RM on local cuda:0, vLLM engine on local cuda:1
#            VLLM_PORT = VLLM_PORT_BASE + 10*r, RL_NODE_ID=localr<r>
#            case shard  index % 4 == r, LoRA FedAvg every SYNC_EVERY steps
#            through node-local disk (RL_SYNC_ROOT under STAGE_ROOT)
#
# This wrapper only sets defaults and execs train_planner_policy_debug.sh; with
# LOCAL_DP unset/1 that entry keeps its single-rank behaviour unchanged.
#
# NOTE: NUM_NODES stays 1 at the *pod* level (NUM_NODES>1 in the entry means
# "several pods").  The 4 ranks get --num-nodes $LOCAL_DP on their own
# command line, which is what multinode.py's rank discovery uses.
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent

export LOCAL_DP=${LOCAL_DP:-4}
if [ "${NUM_NODES:-1}" != "1" ]; then
  echo "[4dp] NUM_NODES=${NUM_NODES} ignored: this launcher is single-pod (LOCAL_DP=$LOCAL_DP ranks)" >&2
fi
export NUM_NODES=1
export GPU_PLAN=${GPU_PLAN:-0:policy,1:vllm,2:policy,3:vllm,4:policy,5:vllm,6:policy,7:vllm}
export VLLM_PORT_BASE=${VLLM_PORT_BASE:-${VLLM_PORT:-8127}}
export VLLM_PORT_STRIDE=${VLLM_PORT_STRIDE:-10}
export VLLM_GLOBAL_SWEEP=0           # never pkill another rank's engine
export SYNC_EVERY=${SYNC_EVERY:-20}  # FedAvg round every 20 steps (A, risk 3)
export SYNC_TIMEOUT=${SYNC_TIMEOUT:-1200}
export AUTO_RESUME=${AUTO_RESUME:-1} # C4: continue from the common checkpoint
export LOCAL_DP_STAGGER=${LOCAL_DP_STAGGER:-20}
# 4 engines import torch/vllm off bytenas at once (1 engine took 1262 s).
export VLLM_READY_TIMEOUT=${VLLM_READY_TIMEOUT:-3600}
export RL_START_BARRIER_TIMEOUT=${RL_START_BARRIER_TIMEOUT:-3600}
export RL_REQUIRE_VLLM=${RL_REQUIRE_VLLM:-1}   # F6: no silent HF fallback
export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-40}
# Each rank's sampler sees all 8 cards; no keepalive pad is needed or wanted.
export PLAN_RM_PAD_IDLE=0
unset VLLM_GPU                       # assigned per rank from GPU_PLAN

exec bash "$M/code/agent/script/train_planner_policy_debug.sh" "$@"
