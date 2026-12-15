#!/bin/bash
# CTR RM v5 正式训练 —— 一个 job = 一个输入臂 × 3 seeds（42/43/44），9200 步 / 每 200 步评测 / harness B=2000。
# 环境变量里给 ARM（img / plan / both）与 RUN_TS。
#
# 产物：$M/tmp/output/${RUN_TS}_ctr_v5_formal_${ARM}/<arm>/seed{42,43,44}/...
# 重跑/续跑：同一 RUN_TS 再提交一次即可（已有 done.json 的 seed 自动跳过；要重训加 --redo 到命令行）。
set -x
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
ARM=${ARM:?ARM 必须是 img / plan / both}
RUN_TS=${RUN_TS:-$(date +%Y%m%d_%H%M%S)}
RUN="$M/tmp/output/${RUN_TS}_ctr_v5_formal_${ARM}"
PLOG="$RUN/probe.log"
mkdir -p "$RUN/logs"
exec > >(tee -a "$PLOG") 2>&1

echo "=== ctr v5 formal arm=$ARM $(date -u +%FT%TZ) host=$(hostname) HAS_TT_DATA=${HAS_TT_DATA:-unset} RUN=$RUN ==="
if [ "${HAS_TT_DATA:-}" != "False" ]; then
  echo "FATAL: HAS_TT_DATA must be False (got '${HAS_TT_DATA:-unset}')"
  exit 3
fi
case "$ARM" in img|plan|both) ;; *) echo "FATAL: ARM=$ARM 不合法"; exit 3;; esac

# 证据：容器 + 共享盘 + GPU（formal 判活只看共享盘文件）
nvidia-smi -L
date -u

# 容器内解释器：py311_pod（3.11.18）+ 共享盘 .venv 的 site-packages（torch 2.6.0+cu124）
PY=/mnt/bn/genai-global-apply-ml/zhijie/envs/py311_pod/bin/python
export PYTHONPATH="$M/.venv/lib/python3.11/site-packages:${PYTHONPATH:-}"
for d in "$M"/.venv/lib/python3.11/site-packages/nvidia/*/lib; do
  [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false
cd "$M" || exit 9

"$PY" - <<'EOF'
import sys, torch
print("DIAG python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "ndev", torch.cuda.device_count())
assert torch.cuda.is_available(), "DIAG_FAILED: CUDA 不可用"
p = torch.cuda.get_device_properties(0)
print("DIAG device", p.name, f"{p.major}.{p.minor}", round(p.total_memory / 2**30, 1), "GB")
print("DIAG_OK")
EOF
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: diag rc=$rc"; exit 4; fi

# 显存采样 + 心跳兜底：训练只用 cuda:0；若给了第二张卡（NGPU=2）在 cuda:1 挂心跳防低利用率回收
VRAM="$RUN/vram.csv"
( while true; do
    echo "$(date +%s),MEM,$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | tr -d ' ')"
    sleep 2
  done ) >> "$VRAM" &
MON=$!
HB_PIDS=""
trap 'kill $MON $HB_PIDS 2>/dev/null' EXIT
if [ "${NGPU:-1}" -gt 1 ]; then
  for gi in $(seq 1 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$gi HB_SIZE=16384 HB_SLEEP=0.06 \
      nohup "$PY" "$M/code/reward/ctr/script/gpu_heartbeat.py" "$RUN/logs/hb_gpu$gi.log" >/dev/null 2>&1 &
    HB_PIDS="$HB_PIDS $!"
  done
  echo "heartbeat pids=$HB_PIDS"
fi

echo "--- train $ARM start $(date -u +%FT%TZ)"
"$PY" -m code.reward.ctr.train.train_ctr_rm_v5 --config "code/reward/ctr/config/ctr_rm_v5_${ARM}_formal.yaml" \
    train --out "$RUN" --device cuda \
    2>&1 | tee "$RUN/logs/train_${ARM}.log"
rc=${PIPESTATUS[0]}
echo "--- train $ARM rc=$rc end $(date -u +%FT%TZ)"

printf '{"status":"%s","arm":"%s","rc":%d,"finished_at":"%s"}\n' \
  "$([ $rc -eq 0 ] && echo done || echo failed)" "$ARM" "$rc" "$(date -u +%FT%TZ)" > "$RUN/done.json"
if [ $rc -ne 0 ]; then echo "FATAL: train $ARM rc=$rc"; exit 12; fi
echo "ALL_DONE $(date -u +%FT%TZ)"
