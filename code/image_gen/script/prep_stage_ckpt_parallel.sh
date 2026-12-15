#!/bin/bash
# Generic parallel checkpoint stager: bytenas FUSE -> node-local NVMe.
#
# FUSE single-stream reads measure 2.6-5.5 MB/s here, so a 56-106 GB checkpoint
# loaded straight from /mnt/bn takes hours (and usually gets the trial killed
# mid-load). 16 parallel streams reach ~5 GB/min.
#
# Usage: bash prep_stage_ckpt_parallel.sh <src_dir> <dst_dir> [parallel] [logfile]
# Idempotent: a file whose local size matches the source is skipped.
set -u
SRC=${1:?src}
DST=${2:?dst}
PAR=${3:-16}
LOG=${4:-/tmp/stage_ckpt.log}

echo "STAGE_START $(date -u +%FT%TZ) src=$SRC dst=$DST par=$PAR" | tee -a "$LOG"
mkdir -p "$DST" || exit 1
cd "$SRC" || exit 1

copy_one() {
  rel="$1"
  if [ -f "$DST/$rel" ] && [ "$(stat -c%s "$SRC/$rel" 2>/dev/null)" = "$(stat -c%s "$DST/$rel" 2>/dev/null)" ]; then
    echo "SKIP $rel" >> "$LOG"; return 0
  fi
  mkdir -p "$DST/$(dirname "$rel")"
  cp -f "$SRC/$rel" "$DST/$rel.part" && mv -f "$DST/$rel.part" "$DST/$rel" \
    && echo "DONE $rel $(stat -c%s "$DST/$rel")" >> "$LOG" \
    || echo "FAIL $rel" >> "$LOG"
}
export -f copy_one
export SRC DST LOG

find . -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.txt' \
  -o -name '*.model' -o -name '*.jinja' -o -name '*.py' \) -printf '%P\n' \
  | xargs -P "$PAR" -I{} bash -c 'copy_one "$@"' _ {}

echo "STAGE_SIZE $(du -sh "$DST" | cut -f1)" | tee -a "$LOG"
echo "STAGE_PARTIALS $(find "$DST" -name '*.part' | wc -l)" | tee -a "$LOG"
echo "STAGE_DONE $(date -u +%FT%TZ)" | tee -a "$LOG"
