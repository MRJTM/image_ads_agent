#!/bin/bash
# Build the image-gen venv on NODE-LOCAL NVMe (not on the FUSE share).
#
# Building on /mnt/bn is unusable: ~40k small files at ~3.5MB/s meant 19MB in 6
# minutes. Local NVMe writes at 1.8GB/s. A tarball on the share (venv_img.tar)
# is the portable artifact other workers unpack in ~1 min.
#
# Result: /mnt/local/localcache00/venv_img/bin/python
#   torch 2.6.0+cu124 (nvidia libs inside the venv -> cudnn9 resolves),
#   diffusers 0.42.1, transformers 4.57.6, accelerate 1.15.0.
set -eu
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
PY311=${PY311:-/home/tiger/.local/bin/python3.11}
V=${V:-/mnt/local/localcache00/venv_img}
TARBALL=${TARBALL:-$M/tmp/plan_ctr/venv_img.tar}

echo "[venvL] base: $($PY311 -V 2>&1) target=$V"
if [ -x "$V/bin/python" ] && "$V/bin/python" -c 'import torch' >/dev/null 2>&1; then
  echo "[venvL] reusing $V (torch already importable)"
else
  rm -rf "$V"
  "$PY311" -m venv "$V"
  "$V/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
fi
PIP="$V/bin/python -m pip"

echo "[venvL] torch 2.6.0+cu124 from shared wheels"
$PIP install --no-index --find-links "$M/tmp/env/wheels" "torch==2.6.0" 2>&1 | tail -3

echo "[venvL] numpy/pillow from index"
$PIP install -q --index-url https://bytedpypi.byted.org/simple/ --trusted-host bytedpypi.byted.org \
  "numpy<3" "pillow" "ftfy" "regex" 2>&1 | tail -2

# The t4 tree does not carry these pure-python runtime deps (packaging/yaml
# were the first imports to fail). --no-deps keeps the resolver away from the
# pinned diffusers/transformers pair.
echo "[venvL] pure-python deps"
$PIP install -q --no-deps --index-url https://bytedpypi.byted.org/simple/ --trusted-host bytedpypi.byted.org \
  packaging pyyaml requests urllib3 charset_normalizer certifi idna jinja2 markupsafe 2>&1 | tail -2

# The pinned diffusers/transformers pair (0.42.1 / 4.57.6) is a rolling build that
# pip's resolver refuses next to torch 2.6 (ResolutionImpossible). Use the exact
# site-packages tree that was already validated by earlier runs instead.
echo "[venvL] copy pinned diffusers/transformers tree from shared FS"
SP=$("$V/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
T4=$M/tmp/env/pylibs/imagegen_py311_t4
for d in "$T4"/*; do
  b=$(basename "$d")
  case "$b" in bin|__pycache__|torch|torch-*|numpy|numpy-*|PIL|pillow*|pip|pip-*) continue ;; esac
  cp -a "$d" "$SP/" 2>/dev/null || true
done
echo "[venvL] copied: $(ls "$SP" | wc -l) entries"

echo "[venvL] verify"
"$V/bin/python" - <<'PY'
import torch, diffusers, transformers, accelerate, PIL, numpy
print("torch       ", torch.__version__, "cuda", torch.cuda.is_available(), "ndev", torch.cuda.device_count())
print("diffusers   ", diffusers.__version__, "transformers", transformers.__version__, "accelerate", accelerate.__version__)
from diffusers import Flux2Pipeline  # noqa: F401
print("Flux2Pipeline import OK")
PY

if [ "${MAKE_TARBALL:-1}" = "1" ]; then
  echo "[venvL] tarball -> $TARBALL"
  tar cf "$TARBALL" -C "$(dirname "$V")" "$(basename "$V")"
  echo "[venvL] tarball size: $(du -sh "$TARBALL" | cut -f1)"
fi
echo "[venvL] size: $(du -sh "$V" | cut -f1)"
echo "VENV_LOCAL_READY $V"
