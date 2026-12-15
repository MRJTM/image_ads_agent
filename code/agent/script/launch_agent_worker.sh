#!/bin/bash
# Worker-side wrapper for code/agent/script/run_baseline.py.
#
#   # generation (GPU0)
#   setsid nohup bash code/agent/script/launch_agent_worker.sh \
#       --no-rewards --run baseline_YYYYmmdd \
#       > $M/tmp/output/_runtime_logs/agent_baseline.log 2>&1 < /dev/null &
#
#   # rewards (GPU0 CLIP + GPU1 27B); use T2's judging venv
#   CUDA_VISIBLE_DEVICES=0,1 SCORE_CLIP_DEVICE=cuda:0 \
#   PYTHON_BIN=/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python \
#   setsid nohup bash code/agent/script/launch_agent_worker.sh \
#       --score-only --run baseline_YYYYmmdd \
#       > $M/tmp/output/_runtime_logs/agent_score.log 2>&1 < /dev/null &
#
# Extra args are passed straight through to run_baseline.py.
set -u

M=${M:-/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent}
PY=${PYTHON_BIN:-/mnt/local/localcache00/venv_img/bin/python}

export PYTHONUNBUFFERED=1
export NCCL_NET_PLUGIN=none
# Reward models (CLIP-L/14) resolve from this cache with local_files_only=True.
export HF_HOME=${HF_HOME:-/mnt/bn/genai-global-apply-ml/zhijie/hf_cache}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Driver userspace libs (same fix as code/image_gen/script/infer_imagegen.sh):
# the container's libcuda.so.1 symlinks can be 0-byte placeholders while the
# real 535.129.03 userspace libs exist; without this torch sees 0 GPUs.
NV_DRIVER_DIR=${NV_DRIVER_DIR:-/mnt/local/localcache00/nvlib535}
if [ -e "$NV_DRIVER_DIR/libcuda.so.1" ]; then
  export LD_LIBRARY_PATH="$NV_DRIVER_DIR:${LD_LIBRARY_PATH:-}"
fi

# One card by default (GPU0 = image generation; GPU1 is reserved for judging).
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export KLEIN_DIR=${KLEIN_DIR:-/mnt/local/localcache00/klein}
# FLUX.3 modular blocks import transformers>=5 (Qwen3.5); the base venv is
# pinned to 4.57.6 for FLUX.2, so overlay the validated py311 tree.
export KLEIN_PYLIBS=${KLEIN_PYLIBS:-/mnt/local/localcache00/pylibs_klein}
export FLUX2_DEV_DIR=${FLUX2_DEV_DIR:-/mnt/local/localcache00/flux2dev}

if [ ! -x "$PY" ]; then
  echo "FATAL: python not executable: $PY" >&2
  exit 1
fi

GEN_MODEL=flux-3-klein
SCORE_ONLY=0
prev=""
for a in "$@"; do
  [ "$prev" = "--gen-model" ] && GEN_MODEL="$a"
  [ "$a" = "--score-only" ] && SCORE_ONLY=1
  prev="$a"
done

if [ "$SCORE_ONLY" = "0" ]; then
  # venv staging carries torchaudio but not torchvision; Qwen3VLProcessor imports
  # Qwen3VLVideoProcessor, which requires torchvision. Self-heal from the shared
  # wheel (7 MB) after a worker restart wipes the local disk.
  if ! "$PY" -c 'import torchvision' >/dev/null 2>&1; then
    SP=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    echo "torchvision missing; extracting $M/tmp/env/wheels/torchvision260.whl"
    "$PY" -m zipfile -e "$M/tmp/env/wheels/torchvision260.whl" "$SP" || exit 1
  fi

  # FLUX.3 needs the transformers-5.22.2 overlay; stage it locally if a restart
  # wiped /mnt/local. Parallel copy from FUSE (~200 MB) takes under a minute.
  if [ "$GEN_MODEL" = "flux-3-klein" ] && [ ! -d "$KLEIN_PYLIBS/transformers" ]; then
    echo "KLEIN_PYLIBS missing; staging $M/tmp/env/pylibs/imagegen_py311 -> $KLEIN_PYLIBS"
    bash "$M/code/image_gen/script/prep_stage_dir_parallel.sh" \
      "$M/tmp/env/pylibs/imagegen_py311" "$KLEIN_PYLIBS" 16 || exit 1
  fi
fi

# Pick the pylibs overlay before the interpreter starts (sitecustomize runs at
# startup). Score-only must use T2's judging venv untouched.
if [ "$SCORE_ONLY" = "0" ] && [ "$GEN_MODEL" = "flux-3-klein" ] && [ -d "$KLEIN_PYLIBS" ]; then
  export PYTHONPATH="$KLEIN_PYLIBS:${PYTHONPATH:-}"
  echo "PYTHONPATH overlay (klein): $KLEIN_PYLIBS"
fi

echo "=== agent baseline $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "PY=$PY CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES KLEIN_DIR=$KLEIN_DIR score_only=$SCORE_ONLY"
"$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())' || exit 1

cd "$M"
exec "$PY" "$M/code/agent/script/run_baseline.py" "$@"
