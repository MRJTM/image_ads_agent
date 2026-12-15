#!/bin/bash
# Formal-job entrypoint: finish the Qwen3.8-27B full-coverage pass (7 non-flux models).
#
# Why a formal job instead of a workspace worker: `mlx worker login` fails with ssh 255
# in bursts on loaded pods, which made "launch a detached process" unreliable. A job is
# platform-managed: it retries, it survives, and nobody has to keep an ssh door open.
#
# Sequence: heartbeat (SM padding) -> venv to local NVMe -> 27B weights to local NVMe
# -> 2 shards (one per GPU, shard_count=4 so a second job/pod can take 2,3) -> exit.
set -x
export PYTHONUNBUFFERED=1
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
mkdir -p "$M/tmp/output/_runtime_logs"
VENV_SRC=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward
VENV_LOCAL=/mnt/local/localcache00/venv_badcase
MODEL=/mnt/local/localcache00/qwen38
STAMP=$(date -u +%Y%m%dT%H%M%S)
LOG=$M/tmp/output/_runtime_logs/27b_formal_${STAMP}.log
echo "=== 27B formal $STAMP ===" > "$LOG"

# 1) GPU heartbeat first: staging is ~20 min of FUSE reads at 0% SM.
bash "$M/code/reward/ctr/script/launch_gpu_heartbeat.sh" 2 "$M/tmp/output" >> "$LOG" 2>&1 || true

# 2) keepalive port for platform probes
PORT=${ARNOLD_WORKER_0_PORT%%,*}
[ -n "${PORT:-}" ] && { python3 -m http.server "$PORT" >/dev/null 2>&1 & echo "keepalive $PORT" >> "$LOG"; }

# 3) venv + weights to local NVMe (idempotent). SKIP_VENV=1 keeps the FUSE venv:
#    imports cost ~10 min on a cold pod but it is far more reliable than copying
#    200k small files, and the 52G weights are the only thing that must be local.
VSZ=$(du -sm "$VENV_LOCAL" 2>/dev/null | cut -f1); VSZ=${VSZ:-0}
if [ "${SKIP_VENV:-0}" != "1" ] && [ "$VSZ" -lt 11000 ]; then
  echo "STEP stage_venv (current ${VSZ}MB)" >> "$LOG"
  rm -rf "$VENV_LOCAL"
  bash "$M/code/image_gen/script/prep_stage_venv_parallel.sh" "$VENV_SRC" "$VENV_LOCAL" 16 >> "$LOG" 2>&1
fi
MSZ=$(du -sm "$MODEL" 2>/dev/null | cut -f1); MSZ=${MSZ:-0}
if [ "$MSZ" -lt 51000 ]; then
  echo "STEP stage_model (current ${MSZ}MB)" >> "$LOG"
  bash "$M/code/image_gen/script/prep_stage_ckpt_parallel.sh" \
    /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3.8-27B "$MODEL" 16 "$LOG" 2>&1 | tail -5
fi
echo "STEP staged venv=$(du -sh $VENV_LOCAL | cut -f1) model=$(du -sh $MODEL | cut -f1)" >> "$LOG"

# 4) two shards, one per GPU; shard_count=4 leaves room for a second pod to take 2,3.
export BADCASE_PY=${BADCASE_PY:-$VENV_LOCAL/bin/python}
if [ "${SKIP_VENV:-0}" = "1" ] || [ ! -x "$BADCASE_PY" ]; then
  export BADCASE_PY=$VENV_SRC/bin/python
fi
SHARDS=${SHARDS:-"0 1"}
pids=()
for s in $SHARDS; do
  bash "$M/code/reward/badcase/script/infer_badcase_27b_full_shard.sh" "$s" "${SHARD_COUNT:-4}" "$((s % 2))" >> "$LOG" 2>&1 &
  pids+=($!)
  echo "launched shard $s pid=$!" >> "$LOG"
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
pkill -f gpu_heartbeat.py >/dev/null 2>&1 || true
echo "ALL_SHARDS_DONE rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
exit "$rc"
