#!/bin/bash
# Stage FLUX.2-dev weights from bytenas FUSE to node-local NVMe.
# Why: FUSE read throughput measures ~3.5 MB/s here, so loading the 106 GB
# pipeline straight from /mnt/bn takes 4-8 h (the 2026-11-13 formal run died at
# 3 of 7 transformer shards). Local NVMe reads at ~1.8 GB/s.
# Idempotent: re-running skips files of identical size.
set -u
SRC=${FLUX2_SRC:-/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/black-forest-labs/FLUX.2-dev}
DST=${FLUX2_LOCAL_DIR:-/mnt/local/localcache00/flux2dev}
PAR=${FLUX2_COPY_PAR:-16}

echo "STAGE_START $(date -u +%FT%TZ) src=$SRC dst=$DST par=$PAR"
mkdir -p "$DST" || exit 1
cd "$SRC" || exit 1

# Build the file list once (skip teaser images / docs, keep weights + configs).
mapfile -t FILES < <(find . -type f \
  \( -name '*.safetensors' -o -name '*.json' -o -name '*.txt' -o -name '*.model' -o -name '*.jinja' \) \
  -printf '%P\n' | sort)
echo "STAGE_FILES=${#FILES[@]}"

copy_one() {
  local rel="$1"
  local dst="$DST/$rel"
  if [ -f "$dst" ] && [ "$(stat -c%s "$SRC/$rel" 2>/dev/null)" = "$(stat -c%s "$dst" 2>/dev/null)" ]; then
    echo "SKIP $rel"
    return 0
  fi
  mkdir -p "$(dirname "$dst")"
  cp -f "$SRC/$rel" "$dst.part" && mv -f "$dst.part" "$dst" || { echo "FAIL $rel"; return 1; }
  echo "DONE $rel $(stat -c%s "$dst")"
}
export -f copy_one
export SRC DST

printf '%s\n' "${FILES[@]}" | xargs -P "$PAR" -I{} bash -c 'copy_one "$@"' _ {}

FAILS=$(find "$DST" -name '*.part' | wc -l)
echo "STAGE_SIZE $(du -sh "$DST" | cut -f1)"
echo "STAGE_PARTIALS=$FAILS"
echo "STAGE_DONE $(date -u +%FT%TZ)"
