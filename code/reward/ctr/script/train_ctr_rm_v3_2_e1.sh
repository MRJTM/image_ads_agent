#!/bin/bash
# CTR RM v3.2 E1: the V4-Bounded margin grid, one command, CPU only.
#
# Reuses the v3.1 rehearsal cache (feed, CLIP/OCR features and the synthetic overlay set): no re-render, no CLIP,
# no OCR, no GPU. Trains m = 0.1 / 0.2 / 0.3 on 5 folds x 3 seeds and evaluates them against the fixed rehearsal
# controls V0 / V2 / V4 with the v3.2 guard set. Pre-registration: code/reward/ctr/eval/PREREGISTRATION.md.
#
#   # on the mlx GPU worker pod (NOT on the devbox: the owner's rule is that the devbox only edits code)
#   CTR_V32_I_AM_NOT_ON_DEVBOX=1 bash code/reward/ctr/script/train_ctr_rm_v3_2_e1.sh
#   # variants: EXP=<dir> JOBS=1 THREADS=16 M_LIST="0.2" CTRL_EXP=<other rehearsal dir>
# Output: <exp>/{PREREGISTRATION.md,prereg.sha256,sigma0.json,runs/M0*/...,tables_v32.md,tables_v32.csv,
#               eval_v32.json}; log: tmp/output/_runtime_logs/ctr_rm_v32_e1/e1.log ending in ALL_DONE.
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd $M || exit 1
L=$M/tmp/output/_runtime_logs/ctr_rm_v32_e1; mkdir -p $L
log() { echo "$(date -u +%FT%T) $*" | tee -a $L/e1.log; }
die() { log "ABORT: $*"; exit 2; }

[ "${CTR_V32_I_AM_NOT_ON_DEVBOX:-0}" = "1" ] || die "refusing to run here: the owner's rule is that the devbox only
edits code and never trains/scores. Launch this on the mlx GPU worker pod with CTR_V32_I_AM_NOT_ON_DEVBOX=1."

CODE=$M/code/reward/ctr
FEED=${CTR_V3_FEED:-$M/tmp/benchmark/20261001_20261030_feed/v31_rehearsal}
GEN=$M/tmp/benchmark/20261001_20261030_feed/feature/20261201_ctr_v3_gen_features_clip-L14
GENDIRS=$GEN/gen_textabl,$GEN/gen_render_v1,$GEN/gen_overlay_v1
CTRL=${CTRL_EXP:-$M/tmp/output/20261201_235007_ctr_rm_v31_rehearsal}
EXP=${EXP:-$M/tmp/output/$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_ctr_rm_v32_e1}
M_LIST=${M_LIST:-"0.1 0.2 0.3"}
JOBS=${JOBS:-3}
NCPU=$(nproc 2>/dev/null || echo 16)
THREADS=${THREADS:-$(( NCPU / JOBS > 1 ? NCPU / JOBS : 1 ))}
export CUDA_VISIBLE_DEVICES=            # E1 must not touch a GPU (design §2 row 1: "现有特征全 CPU")
export CTR_V3_FEED=$FEED
export PYTHONPATH=$M:${PYTHONPATH:-}

PY=${PY:-}
if [ -z "$PY" ]; then
  for c in $M/.venv/bin/python /home/tiger/.local/bin/python3.11 python3.11 python3; do
    command -v $c >/dev/null 2>&1 && $c -c "import torch" >/dev/null 2>&1 && { PY=$c; break; }
  done
fi
name_from_m() { local t=${1/./}; printf "M%02d" "$((10#$t))"; }
[ -n "$PY" ] || die "no python with torch found; run scripts/prep_ctr_worker_bootstrap.sh first or set PY=<python>"
log "START exp=$EXP py=$PY threads=$THREADS jobs=$JOBS m='$M_LIST'"

# ---------------------------------------------------------------- 0. preflight (fail fast, no compute)
for p in "$FEED/base_data/labels_v2_units.csv" "$FEED/base_data/labels_v2_pairs.csv" \
         "$FEED/feature/20261201_image_embedding_clip-L14/vision_emb_l14.npz" \
         "$FEED/feature/20261201_ocr_rapidocr-1.4.4/ocr_lines.jsonl" "$GEN/gen_overlay_v1/manifest.json" "$GEN/gen_overlay_v1/vision_l14.npz" \
         "$GEN/gen_overlay_v1/ocr_lines.jsonl" "$GEN/gen_textabl/manifest.json" "$GEN/gen_render_v1/manifest.json" \
         "$CODE/eval/PREREGISTRATION.md"; do
  [ -e "$p" ] || die "missing $p"
done
for v in V0 V2 V4; do
  for f in 0 1 2 3 4; do
    for s in 42 43 44; do
      [ -f "$CTRL/runs/$v/f${f}_s${s}/done.json" ] || die "control $v f${f}_s${s} missing under $CTRL"
    done
  done
done
log "preflight ok: feed=$FEED ctrl=$CTRL"

mkdir -p $EXP/runs
cp $CODE/eval/PREREGISTRATION.md $EXP/PREREGISTRATION.md || die "cannot copy the pre-registration"
sha256sum $CODE/eval/PREREGISTRATION.md | awk '{print $1}' > $EXP/prereg.sha256
log "prereg sha256 $(cat $EXP/prereg.sha256)"

# ---------------------------------------------------------------- 1. freeze sigma0 (I0 denominator) BEFORE any training
cd $CODE || exit 1
$PY $M/code/reward/ctr/train/train_ctr_rm_v3_2.py --sigma0-only --exp $EXP --sigma0-json $EXP/sigma0.json --ctrl-exp $CTRL \
  --seeds 42,43,44 --splits f0,f1,f2,f3,f4 --threads $THREADS >> $L/sigma0.log 2>&1 \
  || die "sigma0 step failed, see $L/sigma0.log"
[ -s $EXP/sigma0.json ] || die "sigma0.json was not written"
log "sigma0: $(tr -d '\n ' < $EXP/sigma0.json | head -c 300)"

# ---------------------------------------------------------------- 2. train the m grid (resume-safe, CPU)
run_m() {   # $1 = m value
  local m=$1 name
  name=$(name_from_m "$m")
  OMP_NUM_THREADS=$THREADS nice -n 19 $PY $M/code/reward/ctr/train/train_ctr_rm_v3_2.py --exp $EXP --name $name --m $m \
    --sigma0-json $EXP/sigma0.json --ctrl-exp $CTRL \
    --anchor-exp $CTRL --anchor-name V2 \
    --gen-dirs $GENDIRS \
    --gen-k 8 --text ocr --tie-w 1 --tie-batch 32 --tie-target 0.5 --pc-dirs gen_textabl --tie-dirs gen_textabl \
    --g-lr 3e-3 --g-wd 0.01 --fit-scope train --gen-date-filter --t-clip \
    --distill-w 2.0 --garble-w 0.05 --area-w 0.05 --area-belt 0.3 --garble-batch 32 --area-batch 32 --hard-boost 4 \
    --splits f0,f1,f2,f3,f4 --seeds 42,43,44 --epochs 3 --batch 128 --lr 1e-4 --wd 0.1 --dropout 0.3 \
    --threads $THREADS --device cpu --allow-cpu > $L/train_$name.log 2>&1
  log "train $name (m=$m) rc=$? $(tail -n 1 $L/train_$name.log)"
}
pids=()
for m in $M_LIST; do
  run_m "$m" & pids+=($!)
  if [ ${#pids[@]} -ge $JOBS ]; then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi
done
wait
NAMED=$(for m in $M_LIST; do name_from_m "$m"; printf ","; done | sed 's/,$//')
NDONE=$(ls $EXP/runs/*/*/done.json 2>/dev/null | wc -l)
log "training done: runs=$NDONE (expect $(echo $M_LIST | wc -w) x 15)"
[ "$NDONE" -ge 1 ] || die "no run finished; see $L/train_*.log"

# ---------------------------------------------------------------- 3. v3.2 guards (including the fixed controls)
$PY $M/code/reward/ctr/eval/eval_v32.py --exp $EXP,$CTRL --cands "$NAMED" --report V2,V4 --ref V0 --baseline V2 \
  --sigma0-json $EXP/sigma0.json --gen-dirs $GENDIRS --out $EXP >> $L/eval.log 2>&1 \
  || die "eval failed, see $L/eval.log"
for f in tables_v32.md tables_v32.csv eval_v32.json; do [ -s $EXP/$f ] || die "eval did not write $f"; done
log "eval ok: $(ls -la $EXP/tables_v32.md | awk '{print $5}') bytes of tables"

# ---------------------------------------------------------------- 4. tmp/output index / layout (best effort)
cd $M || exit 1
$PY code/reward/ctr/script/make_outputs_overview.py >> $L/overview.log 2>&1 || log "WARN overview refresh failed"
$PY code/tools/check_outputs_layout.py >> $L/layout.log 2>&1 || log "WARN layout check reported issues, see $L/layout.log"

log "RESULT: $(grep -m1 'E1 success' $EXP/tables_v32.md | sed 's/\*\*//g')"
log "ALL_DONE $EXP"
