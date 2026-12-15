#!/bin/bash
# Arnold entrypoint: NxH100 GRPO debug loop (policy+CTR GPU0, FLUX replicas
# GPU1..N-1, one process per card; see --gpu-plan / FLUX_REPLICAS).
#
# Stages the 41G klein + 17G Qwen weights onto node-local NVMe with parallel
# ranged copies (bytenas FUSE is ~10MB/s per stream, ~180MB/s at 16 streams),
# then runs the acceptance phases back to back:
#
#   PHASES="0:1 1:1 1:2"  ->  --overlap 0 --max-steps 1   (legacy serial)
#                             --overlap 1 --max-steps 1   (pipelined)
#                             --overlap 1 --max-steps 2   (leak check)
#
# Env:
#   MODE=acceptance|train|sample|rollout   default train
#   PHASES / LIMIT_CASES / GROUP_SIZE / IMGS_PER_PLAN / SEED
#   QWEN_VL_DIR / FLUX_MODEL / CTR_DEVICE / POLICY_DEVICE / GEN_DEVICE
#   STAGE_ROOT=/mnt/local/localcache00  STREAMS=24  CHUNKS=4
#   KLEIN_STAGE / QWEN_STAGE  (override destination dirs)
#   HEARTBEAT=on|off  (heartbeat holds the node during staging/loading; it is
#                      killed before the timed phases so SM numbers are honest)
set -x
set -o pipefail
export PYTHONUNBUFFERED=1

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RUN_NAME=${RUN_NAME:-"run_$(date -u +%Y%m%dT%H%M%S)"}
OUT="$M/tmp/output/rl/$RUN_NAME"
mkdir -p "$OUT"
HOST_TAG=$(hostname)
# One probe log per node: every rank shares $OUT, and a shared file truncated
# by whichever pod started last hid the other ranks' staging results (v1).
export PLOG="$OUT/probe_${HOST_TAG}.log"
: > "$PLOG"
ln -sfn "probe_${HOST_TAG}.log" "$OUT/probe.log" 2>/dev/null || true
echo "run=$RUN_NAME host=$HOST_TAG" >> "$PLOG"

# Runtime lr override (opt-in since round4): a tuned value in a one-float file
# wins over the baked-in LR without resubmitting -- but ONLY when
# LR_OVERRIDE_FILE is set explicitly.  The old default (the shared
# tmp/output/rl/lr_override.txt) silently turned the 12-01 smoke's LR=1e-5 into a
# stale 3e-5.  Missing, empty or malformed file leaves LR untouched.  The
# effective LR and its source go to the probe log and (RL_LR_SOURCE) into
# run_debug's settings.json.
export RL_LR_SOURCE="env"
[ -z "${LR:-}" ] && RL_LR_SOURCE="default"
LR_OVERRIDE_FILE=${LR_OVERRIDE_FILE:-}
if [ -n "$LR_OVERRIDE_FILE" ] && [ -s "$LR_OVERRIDE_FILE" ]; then
  LR_OV=$(head -n1 "$LR_OVERRIDE_FILE" | tr -d '[:space:]')
  if [[ "$LR_OV" =~ ^[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$ ]]; then
    echo "LR_OVERRIDE=${LR_OV} from ${LR_OVERRIDE_FILE} (was LR=${LR:-<unset>})" >> "$PLOG"
    LR="$LR_OV"
    RL_LR_SOURCE="override_file"
    export RL_LR_OVERRIDE_FILE_USED="$LR_OVERRIDE_FILE"
  else
    echo "LR_OVERRIDE_IGNORED invalid='${LR_OV}' from ${LR_OVERRIDE_FILE}" >> "$PLOG"
  fi
elif [ -n "$LR_OVERRIDE_FILE" ]; then
  echo "LR_OVERRIDE_IGNORED empty/missing file ${LR_OVERRIDE_FILE}" >> "$PLOG"
fi
echo "LR_EFFECTIVE=${LR:-<default>} source=${RL_LR_SOURCE} decay=${RL_LR_DECAY:-none} decay_steps=${RL_LR_DECAY_STEPS:-0(=max_steps)} warmup=${RL_LR_WARMUP_STEPS:-0}" >> "$PLOG"

# Container libcuda.so.1 can be a 0-byte placeholder; point at the real 535
# userspace libs so torch sees the cards (same fix as launch_agent_worker.sh).
NV_DRIVER_DIR=${NV_DRIVER_DIR:-/mnt/local/localcache00/nvlib535}
[ -e "$NV_DRIVER_DIR/libcuda.so.1" ] && export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader >> "$PLOG" 2>&1

# Heartbeat first: the platform reclaims a trial after ~2h of low SM, and both
# staging and model loading are idle. run_debug.py reuses/stops it.
export HB_SIZE=${HB_SIZE:-16384}
export HB_SLEEP=${HB_SLEEP:-0.35}
HEARTBEAT=${HEARTBEAT:-on}
# run_debug only accepts auto|on|off; normalize the 0/1 form used in shell.
case "$HEARTBEAT" in
  0|off|false|no) HEARTBEAT=off ;;
  1|on|true|yes|"") HEARTBEAT=on ;;
esac
export PATH="$M/.venv/bin:$PATH"
export PY=${PY:-$M/.venv/bin/python}
# The devbox venv's python is a symlink into /home/tiger/.local/share/uv/...,
# which does not exist in the GPU container (dangling link).  Fall back to the
# image's py3.11 and put the venv's cp311 site-packages on PYTHONPATH: same
# ABI, so torch/transformers/peft load unchanged.
if [ ! -x "$PY" ]; then
  VENV_SP="$M/.venv/lib/python3.11/site-packages"
  for cand in /usr/local/bin/python3.11 /usr/bin/python3.11 \
              "$(command -v python3.11 || true)" "$(command -v python3 || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)' 2>/dev/null; then
      PY="$cand"
      # code/agent/script/pyenv/sitecustomize.py drops the image's dist-packages at
      # interpreter startup (its soxr/boto3/OpenSSL C extensions are built
      # against different NumPy/OpenSSL than the venv's).  site runs it after
      # .pth processing, so venv .pth side effects survive.
      # Only prepend pyenv/ when present (GPU pod fallback; devbox uses .venv directly).
      if [ -f "$M/code/agent/script/pyenv/sitecustomize.py" ]; then
        export PYTHONPATH="$VENV_SP:$M/code/agent/script/pyenv:${PYTHONPATH:-}"
      else
        export PYTHONPATH="$VENV_SP:${PYTHONPATH:-}"
      fi
      for d in "$VENV_SP"/nvidia/*/lib; do
        [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
      done
      echo "PY_FALLBACK $PY + $VENV_SP" >> "$PLOG"
      break
    fi
  done
fi
N_GPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$HEARTBEAT" = "on" ]; then
  bash "$M/code/image_gen/script/launch_keep_gpu_busy.sh" "${N_GPU:-1}" "$OUT" >> "$PLOG" 2>&1 || true
  echo "heartbeat_pids=$(pgrep -cf 'hb_keepgpu_marker')" >> "$PLOG"
else
  echo "heartbeat disabled (SM measurement mode)" >> "$PLOG"
fi

# ---------------------------------------------------------------------------
# Weight staging: parallel ranged copy from bytenas to node-local NVMe.
# One FUSE stream does ~10MB/s; tinyfiles copies are useless for a 11G shard,
# so big files are split into CHUNKS byte ranges copied by mostly-idle streams.
# ---------------------------------------------------------------------------
STAGE_ROOT=${STAGE_ROOT:-/mnt/local/localcache00}
# The train pod may not have the workspace's NVMe path; fall back to whatever
# node-local dir exists (shared /mnt/bn would defeat the whole point).
if [ ! -d "$STAGE_ROOT" ]; then
  for cand in /mnt/local/localcache00 /tmp; do
    if [ -d "$cand" ]; then STAGE_ROOT=$cand; break; fi
  done
fi
STREAMS=${STREAMS:-16}   # ~184MB/s aggregate; more just thrashes FUSE
CHUNKS=${CHUNKS:-4}
BIG_MIB=${BIG_MIB:-256}
STAGE_PASSES=${STAGE_PASSES:-3}          # copy passes per attempt (per-file retry)
KLEIN_SRC=${KLEIN_SRC:-"$M/tmp/models/black-forest-labs/flux-3-image-klein"}
KLEIN_STAGE=${KLEIN_STAGE:-$STAGE_ROOT/klein}
QWEN_STAGE=${QWEN_STAGE:-$STAGE_ROOT/qwen3vl8b}
{
  echo "STAGE_ROOT_PICKED=$STAGE_ROOT"
  ls -ld /mnt/local/localcache00 /mnt/local /tmp 2>&1
  df -Ph /mnt/local/localcache00 /tmp 2>&1 | tail -3
} >> "$PLOG" 2>&1

# --- vLLM venv staging: cloud FUSE -> node-local NVMe -------------------------
# Importing torch+vllm straight off bytenas takes > 300s (measured: engine killed
# by the readiness timeout), while the local copy imports in ~20s. Stage it the
# same way as the weights: parallel streams over top-level entries + each
# site-packages child, then a real `import torch, vllm` as the acceptance check.
VLLM_VENV_SRC=${VLLM_VENV_SRC:-/mnt/bn/genai-global-apply-ml/zhijie/envs/venv_vllm2}
VLLM_VENV_STAGE=${VLLM_VENV_STAGE:-$STAGE_ROOT/venv_vllm2}
# Local staging is OFF by default: an 11G copy off bytenas takes ~30 min and
# competes with FLUX reads on the same FUSE mount.  Importing torch/vllm from
# bytenas costs ~4 min instead, so we just raise VLLM_READY_TIMEOUT (900 s) and
# start from the cloud path.  Set VLLM_VENV_STAGE_LOCAL=1 to stage anyway.
case "${VLLM_PY:-}${VLLM_VENV_STAGE_LOCAL:+:stage}" in
  /mnt/bn/*:stage)
    if [ ! -x "$VLLM_VENV_STAGE/bin/python" ] || [ -f "$VLLM_VENV_STAGE/.staging_incomplete" ]; then
      {
        echo "VLLM_VENV_STAGE_START src=$VLLM_VENV_SRC dst=$VLLM_VENV_STAGE"
        mkdir -p "$VLLM_VENV_STAGE"
        touch "$VLLM_VENV_STAGE/.staging_incomplete"
        VP="$STAGE_ROOT/.vpaths.$$"
        ( cd "$VLLM_VENV_SRC" 2>/dev/null && {
            ls -A | grep -v '^lib$'
            ls -A lib/python3.11/site-packages 2>/dev/null | sed 's|^|lib/python3.11/site-packages/|'
          } > "$VP" )
        v0=$(date +%s)
        ( cd "$VLLM_VENV_SRC" && xargs -a "$VP" -P 24 -I{} rsync -aR --no-compress "{}" "$VLLM_VENV_STAGE/" ) 2>&1 | tail -3
        v1=$(date +%s)
        echo "VLLM_VENV_STAGE_COPY seconds=$((v1-v0)) entries=$(wc -l < "$VP")"
        rm -f "$VP"
        if "$VLLM_VENV_STAGE/bin/python" -c "import torch, vllm; print('VLLM_STAGE_IMPORT_OK', torch.__version__, vllm.__version__)" 2>&1 | tail -2; then
          rm -f "$VLLM_VENV_STAGE/.staging_incomplete"
        else
          echo "VLLM_VENV_STAGE_IMPORT_FAIL (keep cloud path)"
        fi
      } >> "$PLOG" 2>&1
    fi
    if [ -x "$VLLM_VENV_STAGE/bin/python" ] && [ ! -f "$VLLM_VENV_STAGE/.staging_incomplete" ]; then
      VLLM_PY="$VLLM_VENV_STAGE/bin/python"
    fi
    ;;
esac
{ echo "VLLM_PY_EFFECTIVE=${VLLM_PY:-<unset>}"; } >> "$PLOG" 2>&1

# Staging markers (`.staged_ok` / `.staged_fail`) live inside the destination
# tree, so every signature/manifest below skips them: otherwise one failed
# attempt poisons the tree and no retry can ever match the source signature.
STAGE_MARK_GLOB=".staged_*"

src_sig() {  # name+size multiset, symlinks followed, markers ignored
  ( cd "$1" && find -L . -type f ! -name "$STAGE_MARK_GLOB" \
      -printf '%P %s\n' 2>/dev/null ) | sort | md5sum | cut -d' ' -f1
}

size_list() {  # rel<TAB>size, markers ignored
  ( cd "$1" && find -L . -type f ! -name "$STAGE_MARK_GLOB" \
      -printf '%P\t%s\n' 2>/dev/null ) | sort
}

# Source files whose copy is missing or has the wrong size -> $3 (rel paths).
bad_sizes() {  # $1 src $2 dst $3 out
  local s=$STAGE_ROOT/.sizes_src.$$.$RANDOM d=$STAGE_ROOT/.sizes_dst.$$.$RANDOM
  size_list "$1" > "$s"
  size_list "$2" > "$d"
  awk -F'\t' 'NR==FNR {have[$1]=$2; next}
              { if (!($1 in have) || have[$1] != $2) print $1 }' "$d" "$s" > "$3"
  rm -f "$s" "$d"
}

# Regular files under dst that are not in src would break the signature match.
prune_extras() {  # $1 src $2 dst
  local s=$STAGE_ROOT/.sizes_src.$$.$RANDOM d=$STAGE_ROOT/.sizes_dst.$$.$RANDOM rel
  size_list "$1" > "$s"
  size_list "$2" > "$d"
  while IFS= read -r rel; do
    [ -n "$rel" ] && rm -f "$2/$rel"
  done < <( awk -F'\t' 'NR==FNR {have[$1]=1; next}
                       { if (!($1 in have)) print $1 }' "$s" "$d" )
  rm -f "$s" "$d"
}

build_jobs() {  # $1 src $2 dst $3 rel-list $4 jobs-file
  : > "$4"
  local rel size total chunk off len
  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    size=$(stat -Lc %s "$1/$rel" 2>/dev/null || echo 0)
    total=$(( (size + 1048575) / 1048576 ))
    [ "$total" -lt 1 ] && total=1
    if [ "$size" -ge $((BIG_MIB * 1048576)) ]; then
      chunk=$(( (total + CHUNKS - 1) / CHUNKS ))
      off=0
      : > "$2/$rel"
      while [ "$off" -lt "$total" ]; do
        len=$chunk
        [ $((off + len)) -gt "$total" ] && len=$((total - off))
        printf '%s\0%s\0%s\0%s\0%s\0' "$1/$rel" "$2/$rel" "$off" "$len" "$rel" >> "$4"
        off=$((off + len))
      done
    else
      printf '%s\0%s\0%s\0%s\0%s\0' "$1/$rel" "$2/$rel" "0" "0" "$rel" >> "$4"
    fi
  done < "$3"
}

# Each chunk gets 3 tries and leaves a marker only after dd exits 0.  A short
# dd is otherwise invisible: a later chunk can already have extended the file
# to its full size, so a size check alone would pass over a hole.
run_jobs() {  # $1 jobs-file $2 marker-dir
  export STAGE_MK=$2
  xargs -0 -r -n 5 -P "$STREAMS" bash -c '
    src=$1; dst=$2; off=$3; len=$4; rel=$5
    mk="$STAGE_MK/$rel.$off"
    n=0
    while [ "$n" -lt 3 ]; do
      if [ "$len" -eq 0 ]; then
        dd if="$src" of="$dst" bs=1M iflag=fullblock conv=notrunc status=none
      else
        dd if="$src" of="$dst" bs=1M iflag=fullblock skip="$off" seek="$off" \
           count="$len" conv=notrunc status=none
      fi
      if [ $? -eq 0 ]; then
        mkdir -p "$(dirname "$mk")" && : > "$mk"
        exit 0
      fi
      n=$((n+1)); sleep 1
    done
    printf "%s\n" "$rel" >> "$STAGE_MK/.failed"
    exit 0' _ < "$1"
}

bad_chunks() {  # $1 jobs-file $2 marker-dir $3 out-list
  STAGE_MK=$2 xargs -0 -r -n 5 bash -c '
    [ -f "$STAGE_MK/$5.$3" ] || printf "%s\n" "$5"' _ < "$1" > "$3"
}

stage_tree() {
  local src=$1 dst=$2 tag=$3
  local t0 want size_free jobs mk rels pass pending failed got secs bytes
  t0=$(date +%s)
  if [ ! -d "$src" ]; then echo "STAGE_SKIP $tag missing_src=$src" >> "$PLOG"; return 1; fi
  want=$(src_sig "$src")
  if [ -f "$dst/.staged_ok" ] && [ "$(cat "$dst/.staged_ok")" = "$want" ]; then
    echo "STAGE_SKIP $tag cached sig=$want" >> "$PLOG"; return 0
  fi
  size_free=$(df -Pk "$STAGE_ROOT" 2>/dev/null | awk 'NR==2{print $4}')
  echo "STAGE_START $tag src=$src dst=$dst free_kb=${size_free:-?} sig=$want streams=$STREAMS" >> "$PLOG"
  rm -f "$dst/.staged_ok" "$dst/.staged_fail"
  mkdir -p "$dst"
  ( cd "$src" && find -L . -type d -print0 2>/dev/null ) | \
    xargs -0 -r -I{} mkdir -p "$dst/{}"

  # Manifests are node-local and PID-scoped.  They used to live in $OUT, which
  # every rank shares: concurrent `: > "$jobs"` truncated a peer's job list
  # mid-copy (v1 moved 10.3G/41G and then failed the signature check).
  jobs=$STAGE_ROOT/.stage_$tag.jobs.$$
  mk=$STAGE_ROOT/.stage_$tag.mk.$$
  rels=$STAGE_ROOT/.stage_$tag.rels.$$
  rm -rf "$mk"; mkdir -p "$mk"
  size_list "$src" | cut -f1 > "$rels"

  for pass in $(seq 1 "$STAGE_PASSES"); do
    : > "$mk/.failed"
    build_jobs "$src" "$dst" "$rels" "$jobs"
    run_jobs "$jobs" "$mk"
    bad_sizes "$src" "$dst" "$rels"
    bad_chunks "$jobs" "$mk" "$rels.pending"
    cat "$rels.pending" "$mk/.failed" >> "$rels"
    sort -u "$rels" -o "$rels"
    pending=$(wc -l < "$rels")
    echo "STAGE_PASS $tag pass=$pass/$STAGE_PASSES pending=$pending" >> "$PLOG"
    [ "$pending" -eq 0 ] && break
  done

  prune_extras "$src" "$dst"
  got=$(src_sig "$dst")
  secs=$(( $(date +%s) - t0 ))
  bytes=$(find "$dst" -type f ! -name "$STAGE_MARK_GLOB" -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{printf "%.1f", s/1073741824}')
  failed=$(wc -l < "$mk/.failed" 2>/dev/null || echo 0)
  rm -rf "$mk" "$jobs" "$rels" "$rels.pending"
  if [ "$got" = "$want" ] && [ "${failed:-0}" -eq 0 ]; then
    echo "$want" > "$dst/.staged_ok"
    echo "STAGE_DONE $tag seconds=$secs gib=$bytes streams=$STREAMS chunks=$CHUNKS sig=$got" >> "$PLOG"
    return 0
  fi
  echo "$want" > "$dst/.staged_fail"
  echo "STAGE_FAIL $tag seconds=$secs gib=$bytes sig_got=$got sig_want=$want failed_chunks=$failed" >> "$PLOG"
  return 1
}

wait_pid_timeout() {  # $1 pid $2 seconds -> 0 exited, 1 timed out
  local pid=$1 secs=$2 waited=0
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$waited" -ge "$secs" ]; then return 1; fi
    sleep 5; waited=$((waited + 5))
  done
  wait "$pid" 2>/dev/null || true
  return 0
}

kill_stage() {  # $1 pid $2 dst
  kill -TERM "$1" 2>/dev/null || true
  sleep 1
  kill -9 "$1" 2>/dev/null || true
  pkill -9 -f "of=$2/" 2>/dev/null || true
}

# Copy one tree with a bounded wait; returns 0 only when `.staged_ok` exists.
stage_with_timeout() {  # src dst tag timeout_s streams min_free_kb
  local src=$1 dst=$2 tag=$3 secs=$4 streams=$5 min_kb=${6:-20000000}
  local pid free_kb
  if [ ! -d "$STAGE_ROOT" ]; then
    echo "STAGE_SKIP $tag no_local_disk root=$STAGE_ROOT" >> "$PLOG"; return 1
  fi
  free_kb=$(df -Pk "$STAGE_ROOT" 2>/dev/null | awk 'NR==2{print $4}')
  if [ "${free_kb:-0}" -lt "$min_kb" ]; then
    echo "STAGE_SKIP $tag free_kb=${free_kb:-?} < $min_kb" >> "$PLOG"; return 1
  fi
  ( export STREAMS=$streams; stage_tree "$src" "$dst" "$tag" ) >> "$PLOG" 2>&1 &
  pid=$!
  if wait_pid_timeout "$pid" "$secs"; then
    [ -f "$dst/.staged_ok" ] && return 0
    return 1
  fi
  echo "STAGE_TIMEOUT $tag after ${secs}s streams=$streams; killing copy" >> "$PLOG"
  kill_stage "$pid" "$dst"
  return 1
}

export KLEIN_DIR QWEN_VL_DIR
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
if [ -z "${QWEN_VL_DIR:-}" ]; then
  QWEN_VL_DIR=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*/ 2>/dev/null | head -1)
  export QWEN_VL_DIR=${QWEN_VL_DIR%/}
fi
echo "QWEN_VL_DIR_SRC=$QWEN_VL_DIR" >> "$PLOG"
QWEN_STAGE_TIMEOUT=${QWEN_STAGE_TIMEOUT:-900}
KLEIN_STAGE_TIMEOUT=${KLEIN_STAGE_TIMEOUT:-1800}
KLEIN_RETRY_STREAMS=${KLEIN_RETRY_STREAMS:-32}
KLEIN_MIN_FREE_KB=${KLEIN_MIN_FREE_KB:-45000000}   # 41G tree + slack
STAGE_T0=$(date +%s)
FREE_KB=$(df -Pk "$STAGE_ROOT" 2>/dev/null | awk 'NR==2{print $4}')
echo "stage_root=$STAGE_ROOT free_kb=${FREE_KB:-?} timeout_qwen=${QWEN_STAGE_TIMEOUT}s timeout_klein=${KLEIN_STAGE_TIMEOUT}s" >> "$PLOG"

# Qwen is the policy's weights, so it is staged (and waited for) first; klein
# follows once those streams are free instead of competing for FUSE bandwidth.
QWEN_STAGED=0
if [ "$QWEN_VL_DIR" = "$QWEN_STAGE" ]; then
  echo "STAGE_SKIP qwen already_staged" >> "$PLOG"
  QWEN_STAGED=1
elif stage_with_timeout "$QWEN_VL_DIR" "$QWEN_STAGE" qwen \
       "$QWEN_STAGE_TIMEOUT" "$STREAMS" 20000000 \
     || stage_with_timeout "$QWEN_VL_DIR" "$QWEN_STAGE" qwen \
       "$QWEN_STAGE_TIMEOUT" "$KLEIN_RETRY_STREAMS" 20000000; then
  QWEN_STAGED=1
fi
if [ "$QWEN_STAGED" = "1" ]; then
  export QWEN_VL_DIR="$QWEN_STAGE"
  echo "QWEN_FROM_STAGE $QWEN_VL_DIR" >> "$PLOG"
else
  echo "QWEN_STAGE_UNUSABLE fallback=$QWEN_VL_DIR" >> "$PLOG"
fi

# klein must be complete *before* the flux replicas start: a replica that
# reads the 41G tree over FUSE costs ~76s/step instead of ~21s.
KLEIN_STAGED=0
export KLEIN_DIR="$KLEIN_SRC"
if [ "${REWARD_MODE:-carousel}" = "plan_rm" ]; then
  # plan_rm never renders an image (run_debug gets --no-flux): copying 41G of
  # klein into the pod's STAGE_ROOT only burns disk and startup time.
  echo "STAGE_SKIP klein not_needed_for_plan_rm" >> "$PLOG"
elif [ "$KLEIN_STAGE" = "$KLEIN_SRC" ]; then
  echo "STAGE_SKIP klein already_staged" >> "$PLOG"
  KLEIN_STAGED=1
elif stage_with_timeout "$KLEIN_SRC" "$KLEIN_STAGE" klein \
       "$KLEIN_STAGE_TIMEOUT" "$STREAMS" "$KLEIN_MIN_FREE_KB"; then
  KLEIN_STAGED=1
else
  echo "KLEIN_STAGE_RETRY streams=$KLEIN_RETRY_STREAMS timeout=${KLEIN_STAGE_TIMEOUT}s" >> "$PLOG"
  if stage_with_timeout "$KLEIN_SRC" "$KLEIN_STAGE" klein \
       "$KLEIN_STAGE_TIMEOUT" "$KLEIN_RETRY_STREAMS" "$KLEIN_MIN_FREE_KB"; then
    KLEIN_STAGED=1
  fi
fi
if [ "$KLEIN_STAGED" = "1" ]; then
  export KLEIN_DIR="$KLEIN_STAGE"
  export KLEIN_STAGE_DIR="$KLEIN_STAGE"
  echo "KLEIN_FROM_STAGE $KLEIN_STAGE" >> "$PLOG"
else
  # No KLEIN_STAGE_DIR: FluxClient then uses the shared tree straight away
  # instead of waiting out its own staging timeout.
  echo "KLEIN_FROM_FUSE $KLEIN_SRC (klein_staged=0)" >> "$PLOG"
fi
STAGE_TOTAL_S=$(( $(date +%s) - STAGE_T0 ))
echo "STAGING_SUMMARY klein_staged=$KLEIN_STAGED qwen_staged=$QWEN_STAGED seconds=$STAGE_TOTAL_S" >> "$PLOG"
{
  printf '{"event":"startup","host":"%s","klein_staged":%s,"qwen_staged":%s,"klein_dir":"%s","stage_root":"%s","staging_seconds":%s,"time":%s}\n' \
    "$HOST_TAG" "$KLEIN_STAGED" "$QWEN_STAGED" "$KLEIN_DIR" "$STAGE_ROOT" \
    "$STAGE_TOTAL_S" "$(date +%s)"
} >> "$OUT/step_metrics.jsonl"

# Stage-only mode: exercise the copy path without touching torch/GPUs.
if [ "${STAGE_ONLY:-0}" = "1" ]; then
  echo "STAGE_ONLY_DONE klein_staged=$KLEIN_STAGED qwen_staged=$QWEN_STAGED" >> "$PLOG"
  exit 0
fi

# Platform keepalive port.
if [ -n "${ARNOLD_WORKER_0_PORT:-}" ]; then
  P0="${ARNOLD_WORKER_0_PORT%%,*}"
  (cd "$OUT" && nohup python3 -m http.server "$P0" > "$OUT/port.log" 2>&1 &) || true
fi

export NCCL_NET_PLUGIN=none
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export KLEIN_STAGE_TIMEOUT=${KLEIN_STAGE_TIMEOUT:-1800}
if [ -z "${QWEN_VL_DIR:-}" ]; then
  QWEN_VL_DIR=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*/ 2>/dev/null | head -1)
  export QWEN_VL_DIR=${QWEN_VL_DIR%/}
fi
cd "$M" || exit 9

echo "PY=$PY" >> "$PLOG"
ls -la "$PY" >> "$PLOG" 2>&1
"$PY" --version >> "$PLOG" 2>&1 || echo "PY_MISSING $PY" >> "$PLOG"
echo "QWEN_VL_DIR=$QWEN_VL_DIR" >> "$PLOG"
"$PY" -c 'import sys, types, importlib.machinery; m=types.ModuleType("boto3"); m.__spec__=importlib.machinery.ModuleSpec("boto3", None); sys.modules.setdefault("boto3", m); import accelerate, torch, transformers, peft; from transformers import AutoProcessor, Qwen3VLForConditionalGeneration; from peft import LoraConfig, get_peft_model; print("DIAG", sys.version.split()[0], torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), transformers.__version__, peft.__version__, accelerate.__version__)' >> "$PLOG" 2>&1 \
  || { echo "DIAG_FAILED_IMPORT" >> "$PLOG"; exit 3; }
echo "DIAG_OK" >> "$PLOG"

MODE=${MODE:-train}
# P1-2: KL / reference-KL knobs.  grpo.GRPOTrainer reads RL_REF_KL straight
# from the environment and --kl-coef comes from KL_COEF, so export both here:
# a launch script sets them once and every child (single- or multi-node) sees
# the same values instead of silently defaulting to kl_coef=0 / ref_kl=off.
export RL_REF_KL="${RL_REF_KL:-0}"
[ -n "${KL_COEF:-}" ] && export KL_COEF
NUM_NODES=${NUM_NODES:-1}
if [ "${NUM_NODES:-1}" -gt 1 ]; then
  LIMIT_CASES=${LIMIT_CASES:-0}      # 0 = the whole (sharded) dataset
else
  LIMIT_CASES=${LIMIT_CASES:-4}
fi
GROUP_SIZE=${GROUP_SIZE:-4}
IMGS_PER_PLAN=${IMGS_PER_PLAN:-2}
SEED=${SEED:-20261121}
CTR_DEVICE=${CTR_DEVICE:-cuda:0}
POLICY_DEVICE=${POLICY_DEVICE:-cuda:0}
# Legacy single-flux override; leave empty to let --gpu-plan spread FLUX on
# GPU1..N-1 (8-GPU layout).
GEN_DEVICE=${GEN_DEVICE:-}
FLUX_MODEL=${FLUX_MODEL:-flux-3-klein}
REWARD_MODE=${REWARD_MODE:-carousel}
FLUX_REPLICAS=${FLUX_REPLICAS:-auto}
if [ -z "${GPU_PLAN:-}" ]; then
  if [ "${N_GPU:-1}" -ge 8 ]; then GPU_PLAN="0:policy,1-7:flux"
  elif [ "${N_GPU:-1}" -ge 2 ]; then GPU_PLAN="0:policy,1:flux"
  else GPU_PLAN="0:policy+flux"; fi
fi
export GPU_PLAN FLUX_REPLICAS
# GPU_PLAN may name a dedicated vLLM card ("0:policy,7:vllm,1-6:flux").
# run_debug has no `vllm` role, so translate it into VLLM_GPU, which is what
# --vllm-gpu defaults to (and what keeps vLLM off the policy card).
LOCAL_DP=${LOCAL_DP:-1}
if [ -z "${VLLM_GPU:-}" ] && [ "$LOCAL_DP" -le 1 ]; then
  # First vllm card only (a multi-rank plan lists one per rank; LOCAL_DP>1
  # assigns those per rank below instead).
  VLLM_GPU=$(awk -F, '{for (i = 1; i <= NF; i++) { split($i, kv, ":");
                        if (kv[2] == "vllm") { print kv[1]; exit } }}' <<< "$GPU_PLAN")
  VLLM_GPU=${VLLM_GPU%%+*}
  VLLM_GPU=${VLLM_GPU%%-*}
  [ -n "$VLLM_GPU" ] && echo "VLLM_GPU_FROM_PLAN=$VLLM_GPU" >> "$PLOG"
fi
[ -n "${VLLM_GPU:-}" ] && export VLLM_GPU
POLICY_BATCH=${POLICY_BATCH:-0}        # 0 = all G plans in one generate; 1 = serial
CASE_BATCH=${CASE_BATCH:-2}           # cases sampled before fanning G*CASE_BATCH plans
POLICY_LOGPROB_BATCH=${POLICY_LOGPROB_BATCH:-1}
POLICY_LOGPROB_CHUNK=${POLICY_LOGPROB_CHUNK:-0}
# Both flux and policy interpreters need this (see flux_worker.py / ENV.md):
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
# phase syntax: "OV:STEPS" (legacy, single flux) or "REPLICAS:OV:STEPS"
PHASES=${PHASES:-"0:1 1:1 1:2"}


# ---------------------------------------------------------------------------
# Multi-node synchronous data parallel (NUM_NODES>1):
#   Every pod runs ONE long-lived run_debug.py (models load once), trains on
#   its own shard (case_index % NUM_NODES == rank, rank from nodes/*.json) and
#   averages LoRA weights through the shared disk every SYNC_EVERY steps.
#   This must NOT go through train.py: its per-step subprocess would reload
#   the policy + FLUX weights on every step.
# ---------------------------------------------------------------------------
if [ "${NUM_NODES:-1}" -gt 1 ]; then
  CASES_FILE=${CASES_FILE:-tmp/output/rl/_dataset_cache/train_cases.json}
  CASES_PER_STEP=${CASES_PER_STEP:-2}
  SYNC_EVERY=${SYNC_EVERY:-20}
  MAX_STEPS=${MAX_STEPS:-0}                 # 0 = one full epoch on the shard
  ROLLOUT_BACKEND=${ROLLOUT_BACKEND:-hf}
  HOST=$(hostname)
  MN_LOG="$OUT/rank_train_${HOST}.log"
  MN_ARGS=(--mode train --cases "$CASES_FILE" --limit-cases "$LIMIT_CASES"
           --num-nodes "$NUM_NODES" --node-rank "${NODE_RANK:-0}"
           --gpus-per-node "${GPUS_PER_NODE:-0}"
           --cases-per-step "$CASES_PER_STEP" --sync-every "$SYNC_EVERY"
           # FedAvg moves 4x175MB adapters over bytenas (~3.5MB/s, rank0 reads
           # them serially = 4-6 min); a timeout here is NOT fatal, it silently
           # degrades to 4 independent runs, so keep it well above one round.
           --sync-timeout "$( [ "${SYNC_TIMEOUT:-600}" -lt 1200 ] && echo 1200 || echo "$SYNC_TIMEOUT" )"
           --rank-timeout "${RANK_TIMEOUT:-300}"
           --max-steps "$MAX_STEPS"
           --group-size "$GROUP_SIZE" --imgs-per-plan "$IMGS_PER_PLAN"
           --temperature "${TEMPERATURE:-1.0}" --top-p "${TOP_P:-0.95}"
           --lr "${LR:-1.0e-6}" --eps "${CLIP:-0.2}"
           --kl-coef "${KL_COEF:-0.0}"
           --seed "$SEED" --save-every "${SAVE_EVERY:-1}"
           --gpu-plan "${GPU_PLAN:-0:policy,1-7:flux}"
           --flux-replicas "$FLUX_REPLICAS" --flux-model "$FLUX_MODEL"
           --flux-steps "${FLUX_STEPS:-16}"
           --case-batch "$CASE_BATCH"
           --policy-batch "$POLICY_BATCH"
           --policy-logprob-batch "$POLICY_LOGPROB_BATCH"
           --policy-logprob-chunk "$POLICY_LOGPROB_CHUNK"
           --rollout-backend "$ROLLOUT_BACKEND"
           --reward-mode "$REWARD_MODE"
           --out-root "$M/tmp/output/rl" --run-name "$RUN_NAME"
           --heartbeat "${HEARTBEAT:-auto}")
  [ "$REWARD_MODE" = "plan_rm" ] && MN_ARGS+=(--no-flux)
  [ -n "${PLAN_RM_CKPT:-}" ] && MN_ARGS+=(--plan-rm-ckpt "$PLAN_RM_CKPT")
  [ -n "${VLLM_PY:-}" ] && MN_ARGS+=(--vllm-venv "$VLLM_PY")
  [ -n "${VLLM_MODEL:-}" ] && MN_ARGS+=(--vllm-model "$VLLM_MODEL")
  [ -n "${VLLM_PORT:-}" ] && MN_ARGS+=(--vllm-port "$VLLM_PORT")
  [ "${DRY_RUN:-0}" = "1" ] && MN_ARGS+=(--dry-run)
  # run_debug starts its own heartbeat (and stops it before the timed loop).
  pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
  echo "MULTINODE_LAUNCH host=$HOST nodes=$NUM_NODES cases=$CASES_FILE " \
       "limit=$LIMIT_CASES cases_per_step=$CASES_PER_STEP sync_every=$SYNC_EVERY " \
       "max_steps=$MAX_STEPS backend=$ROLLOUT_BACKEND" >> "$PLOG"
  "$PY" code/agent/train/train_planner_policy_step.py "${MN_ARGS[@]}" > "$MN_LOG" 2>&1
  RC=$?
  if [ "$RC" -eq 0 ]; then echo "ALL_DONE" >> "$PLOG"; else echo "RUN_FAILED rc=$RC" >> "$PLOG"; fi
  pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
  exit "$RC"
fi

# ---------------------------------------------------------------------------
# Resumable multi-step launcher (GRPO_TRAIN=1):
#   train.py drives run_debug.py one step at a time, checkpointing an adapter
#   and train_state.json each SAVE_EVERY steps.  Unlike PHASES, this path is
#   resumable: re-submit with RESUME=1 to continue from the last completed
#   step without re-consuming a case.
# ---------------------------------------------------------------------------
if [ "${GRPO_TRAIN:-0}" = "1" ]; then
  GRPO_CONFIG=${GRPO_CONFIG:-$M/code/agent/config/planner_policy_default.yaml}
  export TVM_FFI_DISABLE_TORCH_C_DLPACK=${TVM_FFI_DISABLE_TORCH_C_DLPACK:-1}
  TRAIN_ARGS=(--config "$GRPO_CONFIG" --out-root "$M/tmp/output/rl"
              --run-name "$RUN_NAME" --python "$PY")
  [ -n "${PLAN_SCOPE:-}" ]       && TRAIN_ARGS+=(--plan-scope "$PLAN_SCOPE")
  [ -n "${MAX_STEPS:-}" ]        && TRAIN_ARGS+=(--max-steps "$MAX_STEPS")
  [ -n "${CASES_FILE:-}" ]       && TRAIN_ARGS+=(--cases-file "$CASES_FILE")
  [ -n "${CASES:-}" ]            && TRAIN_ARGS+=(--cases "$CASES")
  [ -n "${CASES_PER_STEP:-}" ]   && TRAIN_ARGS+=(--cases-per-step "$CASES_PER_STEP")
  [ -n "${GROUP_SIZE:-}" ]       && TRAIN_ARGS+=(--group-size "$GROUP_SIZE")
  [ -n "${IMGS_PER_PLAN:-}" ]    && TRAIN_ARGS+=(--imgs-per-plan "$IMGS_PER_PLAN")
  [ -n "${LR:-}" ]               && TRAIN_ARGS+=(--lr "$LR")
  [ -n "${CLIP:-}" ]             && TRAIN_ARGS+=(--clip "$CLIP")
  [ -n "${TEMPERATURE:-}" ]      && TRAIN_ARGS+=(--temperature "$TEMPERATURE")
  [ -n "${TOP_P:-}" ]            && TRAIN_ARGS+=(--top-p "$TOP_P")
  [ -n "${SEED:-}" ]             && TRAIN_ARGS+=(--seed "$SEED")
  [ -n "${SAVE_EVERY:-}" ]       && TRAIN_ARGS+=(--save-every "$SAVE_EVERY")
  [ -n "${GPU_PLAN:-}" ]         && TRAIN_ARGS+=(--gpu-plan "$GPU_PLAN")
  [ -n "${FLUX_REPLICAS:-}" ]    && TRAIN_ARGS+=(--flux-replicas "$FLUX_REPLICAS")
  [ -n "${FLUX_MODEL:-}" ]       && TRAIN_ARGS+=(--flux-model "$FLUX_MODEL")
  [ -n "${FLUX_STEPS:-}" ]       && TRAIN_ARGS+=(--flux-steps "$FLUX_STEPS")
  [ -n "${CASE_BATCH:-}" ]       && TRAIN_ARGS+=(--case-batch "$CASE_BATCH")
  [ -n "${POLICY_BATCH:-}" ]     && TRAIN_ARGS+=(--policy-batch "$POLICY_BATCH")
  [ -n "${POLICY_LOGPROB_BATCH:-}" ] && TRAIN_ARGS+=(--policy-logprob-batch "$POLICY_LOGPROB_BATCH")
  [ -n "${POLICY_LOGPROB_CHUNK:-}" ] && TRAIN_ARGS+=(--policy-logprob-chunk "$POLICY_LOGPROB_CHUNK")
  [ -n "${KL_COEF:-}" ]          && TRAIN_ARGS+=(--kl-coef "$KL_COEF")
  [ -n "${MAX_NEW_TOKENS:-}" ]   && TRAIN_ARGS+=(--max-new-tokens "$MAX_NEW_TOKENS")
  [ "${RESUME:-0}" = "1" ]       && TRAIN_ARGS+=(--resume)
  [ "${DRY_RUN:-0}" = "1" ]      && TRAIN_ARGS+=(--dry-run)
  echo "TRAIN_LAUNCHER config=$GRPO_CONFIG run=$RUN_NAME resume=${RESUME:-0} dry=${DRY_RUN:-0}" >> "$PLOG"
  "$PY" code/agent/train/train_planner_policy.py "${TRAIN_ARGS[@]}" > "$OUT/train.log" 2>&1
  RC=$?
  if [ "$RC" -eq 0 ]; then echo "ALL_DONE" >> "$PLOG"; else echo "RUN_FAILED rc=$RC" >> "$PLOG"; fi
  pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
  exit "$RC"
fi

# The heartbeat stays on through each phase's model load and is killed by
# run_debug.py right before the Sampler starts, so SM windows stay honest.

# Timed phases must not be padded: the load generator exits before the sampler
# starts, otherwise SM numbers and peak memory are meaningless.
pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
sleep 2
{
  echo "heartbeat_killed_before_phases pids=$(pgrep -cf 'hb_keepgpu_marker')"
  df -Ph "$STAGE_ROOT" /tmp 2>&1 | tail -3
  du -sh "$KLEIN_STAGE" 2>/dev/null || true
  du -sh /tmp/grpo_rollout 2>/dev/null || true
} >> "$PLOG" 2>&1

# ---------------------------------------------------------------------------
# Phase arguments shared by the single-rank and the local-DP launch.
# Fullreview 11-29 F1/C2/C8: KL_COEF / SAVE_EVERY / CASES_FILE used to be
# silently dropped on this path (kl=0 for 400/400 steps, 167 MB adapter per
# step, cases from whatever default resolved).  They are forwarded explicitly
# now, and echoed to the probe log so a dropped knob is visible.
# ---------------------------------------------------------------------------
CASES_FILE=${CASES_FILE:-tmp/output/rl/_dataset_cache/train_cases.json}
SAVE_EVERY=${SAVE_EVERY:-20}
AUTO_RESUME=${AUTO_RESUME:-0}
echo "PHASE_KNOBS kl_coef=${KL_COEF:-0} ref_kl=${RL_REF_KL:-0} clip=${CLIP:-0.2} temperature=${TEMPERATURE:-1.0} top_p=${TOP_P:-0.95} save_every=$SAVE_EVERY cases=$CASES_FILE auto_resume=$AUTO_RESUME local_dp=$LOCAL_DP val=${RL_VAL_CASES_FILE:-<unset>} val_every=${RL_VAL_EVERY:-100} vllm_max_num_seqs=${VLLM_MAX_NUM_SEQS:-40} vllm_gpu_util=${VLLM_GPU_UTIL:-0.30}" >> "$PLOG"
if [ "$AUTO_RESUME" != "1" ] && [ "${RESUME:-0}" != "1" ]; then
  # C4: explicit, so nobody assumes a re-submit continues the run.
  echo "NO_RESUME (AUTO_RESUME=0: a restart begins at step 0 / case 0)" >> "$PLOG"
fi
case "${RL_REF_KL:-0}" in 1|true|yes|on) ;; *)
  [ "${KL_COEF:-0}" != "0" ] && echo "WARN RL_REF_KL=${RL_REF_KL:-0}: KL anchors to the sampler (old_logprobs), not the frozen base" >> "$PLOG" ;;
esac

phase_args() {  # $1=OV $2=STEPS $3=run-name -> PHASE_ARGS
  PHASE_ARGS=(--mode "$MODE"
    --cases "$CASES_FILE"
    --limit-cases "$LIMIT_CASES"
    --group-size "$GROUP_SIZE"
    --imgs-per-plan "$IMGS_PER_PLAN"
    --max-steps "$2"
    --overlap "$1"
    --lr "${LR:-1.0e-6}"
    --kl-coef "${KL_COEF:-0}"
    --eps "${CLIP:-0.2}"
    --temperature "${TEMPERATURE:-1.0}"
    --top-p "${TOP_P:-0.95}"
    --save-every "$SAVE_EVERY"
    --auto-resume "$( [ "$AUTO_RESUME" = "1" ] && echo 1 || echo 0 )"
    --seed "$SEED"
    --policy-batch "$POLICY_BATCH"
    --case-batch "$CASE_BATCH"
    --policy-logprob-batch "$POLICY_LOGPROB_BATCH"
    --policy-logprob-chunk "$POLICY_LOGPROB_CHUNK"
    --ctr-device "$CTR_DEVICE"
    --policy-device "$POLICY_DEVICE"
    --flux-model "$FLUX_MODEL"
    --reward-mode "$REWARD_MODE"
    --heartbeat off
    --run-name "$3"
    --out-root "$M/tmp/output/rl"
    --rollout-backend "${ROLLOUT_BACKEND:-hf}")
  [ -n "${CASES_PER_STEP:-}" ] && PHASE_ARGS+=(--cases-per-step "$CASES_PER_STEP")
  [ -n "${PLAN_RM_CKPT:-}" ] && PHASE_ARGS+=(--plan-rm-ckpt "$PLAN_RM_CKPT")
  [ -n "${MAX_NEW_TOKENS:-}" ] && PHASE_ARGS+=(--max-new-tokens "$MAX_NEW_TOKENS")
  return 0
}

# F2: local data parallel -- LOCAL_DP ranks on ONE pod, each owning one
# policy card + one vLLM card taken pairwise from GPU_PLAN
# ("0:policy,1:vllm,2:policy,3:vllm,...").  Every rank is a full run_debug.py
# with --num-nodes $LOCAL_DP (RL_NODE_ID=localrN makes multinode.py treat the
# processes as nodes), CUDA_VISIBLE_DEVICES=<policy>,<vllm> (so the in-process
# plan is the plain "0:policy,1:vllm"), and its own VLLM_PORT -- a shared port
# makes ranks 1..3 fail START and fall back to HF silently (report A, risk 1).
# Fail-fast: the first rank exiting non-zero takes the others down.
run_local_dp() {  # $1=OV $2=STEPS $3=TAG $4=PDIR -> sets RC
  local ov=$1 steps=$2 tag=$3 pdir=$4
  local pol vll
  pol=($(awk -F, '{for(i=1;i<=NF;i++){split($i,kv,":"); if(kv[2]=="policy") print kv[1]}}' <<< "$GPU_PLAN"))
  vll=($(awk -F, '{for(i=1;i<=NF;i++){split($i,kv,":"); if(kv[2]=="vllm") print kv[1]}}' <<< "$GPU_PLAN"))
  if [ "${#pol[@]}" -ne "$LOCAL_DP" ] || [ "${#vll[@]}" -ne "$LOCAL_DP" ]; then
    echo "LOCAL_DP_PLAN_MISMATCH local_dp=$LOCAL_DP policy=${pol[*]} vllm=${vll[*]} plan=$GPU_PLAN" >> "$PLOG"
    RC=5; return
  fi
  local port_base=${VLLM_PORT_BASE:-${VLLM_PORT:-8127}}
  local stride=${VLLM_PORT_STRIDE:-10}
  local stagger=${LOCAL_DP_STAGGER:-20}
  export RL_LAUNCH_T0=$(date +%s)
  local sync_root="$STAGE_ROOT/rl_sync/$RUN_NAME/$tag"
  mkdir -p "$sync_root"
  local -a pids=()
  local i
  for ((i = 0; i < LOCAL_DP; i++)); do
    phase_args "$ov" "$steps" "$RUN_NAME/$tag"
    local port=$((port_base + stride * i))
    echo "LOCAL_RANK_START rank=$i cvd=${pol[$i]},${vll[$i]} vllm_port=$port log=$pdir/run_r$i.log $(date -u +%H:%M:%S)" >> "$PLOG"
    CUDA_VISIBLE_DEVICES="${pol[$i]},${vll[$i]}" \
    RL_NODE_ID="localr$i" NODE_RANK="$i" \
    VLLM_PORT="$port" VLLM_GPU=1 \
    VLLM_GLOBAL_SWEEP=0 \
    VLLM_CACHE_ROOT="$STAGE_ROOT/vllm_cache_r$i" \
    RL_SYNC_ROOT="$sync_root" \
    OMP_NUM_THREADS="${LOCAL_DP_OMP_THREADS:-16}" \
    HEARTBEAT=off OVERLAP="$ov" FLUX_REPLICAS=0 \
      "$PY" code/agent/train/train_planner_policy_step.py "${PHASE_ARGS[@]}" \
        --gpu-plan "0:policy,1:vllm" --flux-replicas 0 \
        --num-nodes "$LOCAL_DP" --node-rank "$i" \
        --sync-every "${SYNC_EVERY:-20}" \
        --sync-timeout "${SYNC_TIMEOUT:-1200}" \
        --rank-timeout "${RANK_TIMEOUT:-300}" \
        --vllm-port "$port" --vllm-gpu 1 \
        --rollout-root "/tmp/grpo_rollout_r$i" \
        > "$pdir/run_r$i.log" 2>&1 &
    pids+=($!)
    [ "$i" -lt $((LOCAL_DP - 1)) ] && sleep "$stagger"
  done
  echo "LOCAL_DP_PIDS ${pids[*]}" >> "$PLOG"
  RC=0
  local alive rc_i j
  while :; do
    alive=0
    for i in "${!pids[@]}"; do
      [ -z "${pids[$i]}" ] && continue
      if kill -0 "${pids[$i]}" 2>/dev/null; then alive=$((alive + 1)); continue; fi
      wait "${pids[$i]}"; rc_i=$?
      echo "LOCAL_RANK_END rank=$i rc=$rc_i $(date -u +%H:%M:%S)" >> "$PLOG"
      pids[$i]=""
      if [ "$rc_i" -ne 0 ] && [ "$RC" -eq 0 ]; then
        RC=$rc_i
        echo "LOCAL_DP_FAIL_FAST rank=$i rc=$rc_i; stopping the other ranks" >> "$PLOG"
        for j in "${!pids[@]}"; do
          [ -n "${pids[$j]}" ] && kill -TERM "${pids[$j]}" 2>/dev/null
        done
      fi
    done
    [ "$alive" -eq 0 ] && break
    sleep "${LOCAL_DP_POLL:-10}"
  done
}

RC_ALL=0
for phase in $PHASES; do
  NCOLON=$(awk -F: '{print NF-1}' <<< "$phase")
  if [ "$NCOLON" -ge 2 ]; then
    REP=${phase%%:*}
    REST=${phase#*:}
    OV=${REST%%:*}
    STEPS=${REST##*:}
    TAG="rep${REP}_overlap${OV}_steps${STEPS}"
  else
    REP="$FLUX_REPLICAS"
    OV=${phase%%:*}
    STEPS=${phase##*:}
    TAG="overlap${OV}_steps${STEPS}"
  fi
  PDIR="$OUT/$TAG"
  mkdir -p "$PDIR"
  # round4: an explicit cosine/linear horizon that disagrees with this phase's
  # step count is almost always a copied smoke value (50).
  if [ -n "${RL_LR_DECAY_STEPS:-}" ] && [ "${RL_LR_DECAY_STEPS}" != "0" ] && \
     [ "${RL_LR_DECAY_STEPS}" != "$STEPS" ]; then
    echo "WARN RL_LR_DECAY_STEPS=${RL_LR_DECAY_STEPS} != phase steps=$STEPS (ignored: horizon follows max_steps unless RL_LR_DECAY_STEPS_FORCE=1)" >> "$PLOG"
  fi
  echo "PHASE_START $TAG $(date -u +%H:%M:%S) replicas=$REP" >> "$PLOG"
  if [ "$LOCAL_DP" -gt 1 ]; then
    run_local_dp "$OV" "$STEPS" "$TAG" "$PDIR"
  else
    phase_args "$OV" "$STEPS" "$RUN_NAME/$TAG"
    # run_debug's --rollout-backend defaults to hf, so a single-node run only
    # gets vLLM when the backend is forwarded explicitly (in PHASE_ARGS).
    EXTRA_ARGS=(--gpu-plan "$GPU_PLAN" --flux-replicas "$REP")
    [ -n "${GEN_DEVICE:-}" ] && EXTRA_ARGS+=(--gen-device "$GEN_DEVICE")
    # P0-3: RESUME=1 continues from the newest COMPLETE adapter instead of
    # silently restarting at step 0.  run_debug derives start_step from the
    # adapter_stepNNN name, so weights and the case cursor advance together;
    # the search covers single-node ($PDIR/adapter_step*) and local-DP
    # ($PDIR/rank*/adapter_step*) layouts.
    #
    # Round2 P0-2/P0-3: a SIGKILL in the middle of save_adapter leaves a torn
    # adapter_stepNNN (dir + partial/no weights).  Picking it on the name alone
    # crashed every resume in load_resume_adapter, forever.  Only directories
    # holding BOTH adapter_config.json AND a weight file are candidates; the
    # newest such step wins and torn ones are logged and skipped (the same
    # completeness test multinode.find_resume_point applies).
    if [ "${RESUME:-0}" = "1" ]; then
      LAST_AD=""
      AD_CANDS=$(ls -d "$PDIR"/adapter_step* "$PDIR"/rank*/adapter_step* \
        2>/dev/null | awk -F/ '{n=$NF; sub(/^adapter_step/, "", n);
                               if (n ~ /^[0-9]+$/) print n"\t"$0}' \
        | sort -t"$(printf '\t')" -k1,1nr | cut -f2-)
      while IFS= read -r cand; do
        [ -n "$cand" ] || continue
        [ -d "$cand" ] || continue
        if [ -f "$cand/adapter_config.json" ] && \
           { [ -f "$cand/adapter_model.safetensors" ] || \
             [ -f "$cand/adapter_model.bin" ]; }; then
          LAST_AD="$cand"
          break
        fi
        echo "PHASE_RESUME $TAG skip incomplete adapter (no weights): $cand" >> "$PLOG"
      done <<< "$AD_CANDS"
      # round4 P1-E: a restart after a fallback to adapter_best but before
      # the first new checkpoint has no adapter_step* (best's own step dir is
      # long pruned; run_debug now also materializes it).  Never restart from
      # step 0 then: resume from adapter_best (run_debug reads its step from
      # BEST.json -> start_step = best.step + 1).
      if [ -z "$LAST_AD" ]; then
        for cand in "$PDIR/adapter_best" "$PDIR"/rank*/adapter_best; do
          [ -f "$cand/BEST.json" ] && [ -f "$cand/adapter_config.json" ] && \
          { [ -f "$cand/adapter_model.safetensors" ] || \
            [ -f "$cand/adapter_model.bin" ]; } || continue
          LAST_AD="$cand"
          echo "PHASE_RESUME $TAG no adapter_step*: falling back to $cand ($(head -c 200 "$cand/BEST.json"))" >> "$PLOG"
          break
        done
      fi
      if [ -n "$LAST_AD" ]; then
        EXTRA_ARGS+=(--resume-from "$LAST_AD")
        echo "PHASE_RESUME $TAG from=$LAST_AD" >> "$PLOG"
      else
        echo "PHASE_RESUME $TAG none (no complete adapter_step* under $PDIR)" >> "$PLOG"
      fi
    fi
    HEARTBEAT=off OVERLAP="$OV" FLUX_REPLICAS="$REP" "$PY" code/agent/train/train_planner_policy_step.py \
      "${PHASE_ARGS[@]}" "${EXTRA_ARGS[@]}" \
      > "$PDIR/run.log" 2>&1
    RC=$?
  fi
  [ "$RC" -ne 0 ] && RC_ALL=$RC
  {
    echo "PHASE_END $TAG rc=$RC"
    # F3: a breaker stop is a failure with a name, never a silent rc=0.
    for mk in DEGENERATE_STOP INFRA_STOP NO_VLLM_STOP; do
      [ -f "$PDIR/$mk" ] && echo "$mk $(head -c 400 "$PDIR/$mk")"
    done
    grep -hE "policy_load_seconds|flux_load_seconds|flux replica [0-9]+|\[rl.sched\] flux replicas|\[rl.sched\] sm |\[rl.sched\] policy_gen|\[rl.sched\] gpu[0-9]|\[rl.sm\] step=|step=[0-9]+ mean_reward|\[bench|BENCH_DONE|\[rl.backend\]|\[rl.resume\]|\[rl.kl\]" "$PDIR"/run*.log \
      | sed "s|^|[$TAG] |"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
      --format=csv,noheader | sed "s|^|[$TAG] post-gpu |"
  } >> "$PLOG" 2>&1
done

du -sh /tmp/grpo_rollout 2>/dev/null >> "$PLOG"
[ "$RC_ALL" -eq 0 ] && echo "ALL_DONE" >> "$PLOG" || echo "RUN_FAILED rc=$RC_ALL" >> "$PLOG"
pkill -f "hb_keepgpu_marker" >/dev/null 2>&1 || true
exit "$RC_ALL"