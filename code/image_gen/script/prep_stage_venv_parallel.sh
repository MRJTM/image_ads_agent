#!/bin/bash
# Stage a python venv from bytenas FUSE to node-local NVMe, parallelised at the
# site-packages granularity.
#
# Why not plain cp -a: a venv is ~one giant `lib/` subtree, so top-level parallelism
# is useless -- a single cp crawls at FUSE speed (~3.5 MB/s => 12 GB ≈ 1 hour) and the
# pod sits in D-state with the GPU idle. site-packages has hundreds of entries, so
# copying those in parallel reaches ~15-25 MB/s.
#
# Usage: bash prep_stage_venv_parallel.sh <src_venv> <dst_venv> [parallel]
set -u
SRC=${1:?src}
DST=${2:?dst}
PAR=${3:-16}
echo "VENV_STAGE_START $(date -u +%FT%TZ) $SRC -> $DST par=$PAR"
mkdir -p "$DST" || exit 1

PYVER=$(ls "$SRC/lib" 2>/dev/null | grep -E '^python3' | head -1)
if [ -z "${PYVER:-}" ]; then echo "no lib/pythonX found"; exit 1; fi
SP_SRC="$SRC/lib/$PYVER/site-packages"
SP_DST="$DST/lib/$PYVER/site-packages"
mkdir -p "$SP_DST"

# 1) parallel copy of every site-packages entry
if [ -d "$SP_SRC" ]; then
  ls -A "$SP_SRC" | xargs -P "$PAR" -I{} bash -c '
    e="$1"
    if [ -e "'"$SP_DST"'/$e" ]; then exit 0; fi
    cp -a "'"$SP_SRC"'/$e" "'"$SP_DST"'/$e.tmp.$$" 2>/dev/null \
      && mv -f "'"$SP_DST"'/$e.tmp.$$" "'"$SP_DST"'/$e" || echo "FAIL $e"
  ' _ {}
fi

# 2) the small top-level bits (bin, lib64 symlinks, pyvenv.cfg, include)
cp -a "$SRC/bin" "$DST/" 2>/dev/null || true
cp -a "$SRC/pyvenv.cfg" "$DST/" 2>/dev/null || true
cp -a "$SRC/include" "$DST/" 2>/dev/null || true
[ -L "$SRC/lib64" ] && cp -a "$SRC/lib64" "$DST/" 2>/dev/null || true

# 3) sanity: the interpreter must run and import torch
if [ -x "$DST/bin/python" ] && "$DST/bin/python" -c 'import torch, transformers' >/dev/null 2>&1; then
  echo "VENV_STAGE_OK import torch+transformers"
else
  echo "VENV_STAGE_WARN interpreter/import not verified"
fi
echo "VENV_STAGE_SIZE $(du -sh "$DST" | cut -f1)"
echo "VENV_STAGE_DONE $(date -u +%FT%TZ)"
