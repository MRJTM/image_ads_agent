#!/bin/bash
# CTR RM v3.1: make a FRESH GPU worker usable for the v3.1 scripts and write the env file they source.
#   bash code/reward/ctr/script/prep_ctr_worker_bootstrap.sh        (on the worker; idempotent; ~1 min)
# Writes $LOC/ctr_v31_env.sh and tmp/ctr_rm_v3/worker_env_<host>.sh with: M, LOC, PY, PATH (venv python3 first, so
# launch_keep_gpu_busy.sh's bare `python3` has torch), PYTHONPATH (rapidocr pylibs), CTR_CLIP_MODEL, N_GPU, N_CPU.
# Python: repo .venv if it imports torch here; otherwise a node-local venv on the worker's python3.11 whose
# site-packages .pth points at the repo .venv's site-packages (no 40k-file copy over FUSE, see CLAUDE.md pitfall 3).
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
LOC=/mnt/local/localcache00; [ -d $LOC ] && [ -w $LOC ] || LOC=/tmp/ctr_v31_local   # GRPO pods have no localcache00
mkdir -p $LOC
log() { echo "[bootstrap] $*"; }
SITE=$M/.venv/lib/python3.11/site-packages
PY=""
if $M/.venv/bin/python -c "import torch, transformers" 2>/dev/null; then
  PY=$M/.venv/bin/python
else
  BASE=""
  for c in "$(readlink -f /home/tiger/.local/bin/python3.11 2>/dev/null)" /home/tiger/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11 \
           "$(command -v python3.11 2>/dev/null)"; do
    [ -n "$c" ] && [ -x "$c" ] && "$c" -c "import sys; assert sys.version_info[:2]==(3,11)" 2>/dev/null && { BASE=$c; break; }
  done
  [ -n "$BASE" ] || { log "FATAL: no python3.11 on this worker (needed for the cp311 torch wheels in .venv)"; exit 1; }
  V=$LOC/venv_v31
  [ -x $V/bin/python ] || "$BASE" -m venv --without-pip $V
  echo "$SITE" > $(ls -d $V/lib/python3.11/site-packages)/repo_venv.pth
  for d in $SITE/nvidia/*/lib; do [ -d "$d" ] && LDP="$d:${LDP:-}"; done
  PY=$V/bin/python
fi
mkdir -p $LOC/bin   # wrappers, not symlinks: a symlinked venv python would not find its pyvenv.cfg
for n in python3 python; do printf '#!/bin/sh\nexec %s "$@"\n' "$PY" > $LOC/bin/$n; chmod +x $LOC/bin/$n; done
# rapidocr pylibs: stage node-local (score_v3 prefers this path), tiny
[ -d $LOC/pylibs_ocr_py311 ] || cp -r $M/tmp/env/pylibs/ocr_py311 $LOC/pylibs_ocr_py311
# driver userspace libs: some pods ship 0-byte libcuda placeholders (same fix as code/image_gen/script/launch_keep_gpu_busy.sh)
NVD=$LOC/nvlib535
if [ ! -e "$NVD/libcuda.so.1" ] && [ -f /usr/lib/x86_64-linux-gnu/libcuda.so.535.129.03 ]; then
  mkdir -p $NVD
  for f in /usr/lib/x86_64-linux-gnu/libcuda.so.535.129.03 /usr/lib/x86_64-linux-gnu/libnvidia-*.so.535.129.03; do
    [ -f "$f" ] || continue; son=$(readelf -d "$f" 2>/dev/null | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p'); [ -n "$son" ] && ln -sf "$f" "$NVD/$son"
  done
fi
[ -e "$NVD/libcuda.so.1" ] && LDP="$NVD:${LDP:-}"
CLIP=$(ls -d /mnt/bn/genai-global-apply-ml/zhijie/hf_cache/hub/models--openai--clip-vit-large-patch14/snapshots/*/ 2>/dev/null | head -1)
NG=$(nvidia-smi -L 2>/dev/null | wc -l); NC=$(nproc)
# container CPU quota (nproc can report the host's cores): cgroup v2 cpu.max, else v1 cfs quota
if [ -f /sys/fs/cgroup/cpu.max ]; then read q p < /sys/fs/cgroup/cpu.max; [ "$q" != max ] && NC=$(( (q + p - 1) / p ));
elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); [ "$q" -gt 0 ] && NC=$(( (q + p - 1) / p )); fi
ENV=$LOC/ctr_v31_env.sh
cat > $ENV <<EOT
export M=$M LOC=$LOC PY=$PY CTR_CLIP_MODEL=$CLIP N_GPU=$NG N_CPU=$NC
export PATH=$LOC/bin:\$PATH PYTHONPATH=$LOC/pylibs_ocr_py311\${PYTHONPATH:+:\$PYTHONPATH}
export LD_LIBRARY_PATH=${LDP:-}\${LD_LIBRARY_PATH:-}
export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
EOT
mkdir -p $M/tmp/ctr_rm_v3; cp $ENV $M/tmp/ctr_rm_v3/worker_env_$(hostname).sh
source $ENV
# probe: imports, CLIP snapshot, GPUs
$PY - <<PYEOF
import torch, transformers, numpy, PIL, rapidocr_onnxruntime, os
print("[bootstrap] torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count(),
      "transformers", transformers.__version__, "clip", os.path.isdir("$CLIP"))
PYEOF
rc=$?
if [ $rc = 0 ] && [ "$NG" -gt 0 ] && ! $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  log "FATAL: $NG GPUs visible to nvidia-smi but torch.cuda.is_available() is False (driver libs?)"; rc=2
fi
log "env=$ENV PY=$PY LOC=$LOC gpus=$NG cpus=$NC rc=$rc"
[ $rc = 0 ] && echo BOOTSTRAP_OK
