#!/bin/bash
# Parallel copy of a whole directory tree from bytenas FUSE to node-local NVMe.
#
# Why: python venvs on /mnt/bn import at ~3.5 MB/s. A fresh pod spends 5-15 min in
# D-state reading site-packages before the first token (torch/transformers alone are
# hundreds of MB of small files). Copying the venv locally once makes imports normal.
#
# Parallelism is per TOP-LEVEL entry (cp -a is single-threaded per entry, but
# site-packages has many, and FUSE throughput scales with concurrent readers).
#
# Usage: bash prep_stage_dir_parallel.sh <src_dir> <dst_dir> [parallel]
set -u
SRC=${1:?src}
DST=${2:?dst}
PAR=${3:-16}
echo "DIR_STAGE_START $(date -u +%FT%TZ) src=$SRC dst=$DST par=$PAR"
mkdir -p "$DST" || exit 1

copy_entry() {
  e="$1"
  if [ -e "$DST/$e" ]; then
    # cheap idempotence: same size + same entry count for dirs
    if [ -d "$SRC/$e" ]; then
      a=$(find "$SRC/$e" | wc -l); b=$(find "$DST/$e" | wc -l)
      [ "$a" = "$b" ] && { echo "SKIP $e"; return 0; }
    else
      [ "$(stat -c%s "$SRC/$e")" = "$(stat -c%s "$DST/$e" 2>/dev/null)" ] && { echo "SKIP $e"; return 0; }
    fi
  fi
  cp -a "$SRC/$e" "$DST/$e.tmp.$$" 2>/dev/null && mv -f "$DST/$e.tmp.$$" "$DST/$e" \
    && echo "DONE $e" || echo "FAIL $e"
}
export -f copy_entry
export SRC DST

ls -A "$SRC" | xargs -P "$PAR" -I{} bash -c 'copy_entry "$@"' _ {}
echo "DIR_STAGE_SIZE $(du -sh "$DST" | cut -f1)"
echo "DIR_STAGE_DONE $(date -u +%FT%TZ)"
