#!/bin/bash
# v3.1 full run on worker 1207873: waits for the new feed window, extracts its features (GPU when no RL job holds the
# GPUs; heartbeat stopped only while CLIP runs and restored after), merges old_noneu + new with joint folds, trains
# V0-V4 on CPU (nice 19), runs eval_v31. Pre-registration: shared_context/code_dev/20261201_ctr_rm_v3.md.
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent; cd $M
ENVF=${ENVF:-$(ls /mnt/local/localcache00/ctr_v31_env.sh /tmp/ctr_v31_local/ctr_v31_env.sh 2>/dev/null | head -1)}
[ -n "$ENVF" ] || { echo "run scripts/prep_ctr_worker_bootstrap.sh first"; exit 1; }; source $ENVF
DR=$M/tmp/benchmark; NEW=${NEW:-$DR/20260809_20261129_feed}; F=$DR/20261001_20261030_feed; V3=$F/feature/20261201_ctr_v3_gen_features_clip-L14
L=$M/tmp/output/_runtime_logs/ctr_rm_v3/v31_full; mkdir -p $L
PYB=$PY; PY="nice -n 19 $PYB"
step() { echo "$(date -u +%FT%T) $*" >> $L/full.log; }
busy() { pgrep -f "train_planner_policy_[s]tep.py|flux_[w]orker.py|vllm.[e]ntrypoints|_[v]llm_eval.py|imgctr_[c]kpt_eval.py" >/dev/null; }
step "START NEW=$NEW"
until [ -f "$NEW/base_data/data_summary.json" ] && [ -f "$NEW/base_data/labels_v2_units.csv" ] && [ -f "$NEW/base_data/carousel_image_urls.json" ]; do sleep 600; done
step "data landed: $(cat $NEW/base_data/data_summary.json | head -c 300 | tr '\n' ' ')"
# 1. download + OCR need no GPU: run with CLIP deferred
CUDA_VISIBLE_DEVICES= $PY code/reward/ctr/data/extract_window_feats.py --data-dir $NEW --img-dir $LOC/ctr_v31_imgs/new \
  --exclude-npz $F/feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz --download-workers $(( N_CPU * 4 < 192 ? N_CPU * 4 : 192 )) --ocr-workers $(( N_CPU > 4 ? N_CPU - 3 : 1 )) --skip vision,ocrfeat > $L/feats_cpu.log 2>&1
step "cpu feats rc=$?"
# 2. CLIP on one GPU once no RL/eval job holds the GPUs (CPU fallback after 6 h of waiting)
w=0; while busy && [ $w -lt 36 ]; do sleep 600; w=$((w+1)); done
if busy; then
  step "GPUs still busy after 6h: CLIP on CPU"
  CUDA_VISIBLE_DEVICES= $PY code/reward/ctr/data/extract_window_feats.py --data-dir $NEW --img-dir $LOC/ctr_v31_imgs/new \
    --exclude-npz $F/feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz --skip images,text,ocr > $L/feats_gpu.log 2>&1
else
  for p in $(pgrep -f "hb_keepgpu_[m]arker"); do g=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p'); [ "$g" = 0 ] && kill $p; done
  CUDA_VISIBLE_DEVICES=0 $PYB code/reward/ctr/data/extract_window_feats.py --data-dir $NEW --img-dir $LOC/ctr_v31_imgs/new \
    --exclude-npz $F/feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz --skip images,text,ocr > $L/feats_gpu.log 2>&1
fi
step "clip feats rc=$?"
if ! busy && [ "$(pgrep -fc 'hb_keepgpu_[m]arker')" -lt $N_GPU ]; then pkill -f "hb_keepgpu_[m]arker"; sleep 2; HB_SIZE=16384 HB_SLEEP=0.06 bash $M/code/image_gen/script/launch_keep_gpu_busy.sh $N_GPU $M/tmp/output/_runtime_logs/ctr_rm_v3/hb >> $L/full.log 2>&1; fi
# 3. merge with joint folds
MD=$DR/$(basename $NEW)_v31
CUDA_VISIBLE_DEVICES= $PY code/reward/ctr/data/build_v31_data.py --windows $DR/20261001_20261030_feed/noneu,$NEW --feat-dirs $F,$NEW --out $MD > $L/build.log 2>&1
step "build rc=$? $(tail -n 1 $L/build.log)"
export CTR_V3_FEED=$MD
TS=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S); EXP=$M/tmp/output/${TS}_ctr_rm_v31_train; mkdir -p $EXP; echo $EXP > $L/exp.txt
GEN=$V3/gen_textabl,$V3/gen_render_v1,$V3/gen_overlay_v1
COM="--fit-scope train --gen-date-filter --t-clip --pc-dirs gen_textabl --tie-dirs gen_textabl --text ocr --g-lr 3e-3 --g-wd 0.01 --tie-w 1"
# training device: GPU 0 when this node has a GPU and no RL/eval job holds it (heartbeat paused meanwhile), else CPU
TH=$(( N_CPU / 5 > 1 ? N_CPU / 5 : 1 ))
if [ "${N_GPU:-0}" -gt 0 ] && ! busy; then
  export CUDA_VISIBLE_DEVICES=0; pkill -f "hb_keepgpu_[m]arker"; step "train on GPU0 (heartbeat paused)"
else
  export CUDA_VISIBLE_DEVICES=; step "train on CPU threads=$TH"
fi
run() { n=$1; shift; OMP_NUM_THREADS=$TH $PY $M/code/reward/ctr/train/train_ctr_rm_v3.py --exp $EXP --name $n --threads $TH --gen-dirs $GEN "$@" > $L/train_$n.log 2>&1 || step "FAIL $n"; }
run V0 &
run V1 --real-k 16 --gen-k 8 $COM &
run V2 --gen-k 8 $COM &
run V3 $COM &
run V4 --gen-k 8 $COM --garble-w 0.05 --garble-dirs gen_overlay_v1 &
wait; step "train done"
export CUDA_VISIBLE_DEVICES=
if ! busy && [ "$(pgrep -fc 'hb_keepgpu_[m]arker')" -lt "${N_GPU:-0}" ]; then pkill -f "hb_keepgpu_[m]arker"; sleep 2; HB_SIZE=16384 HB_SLEEP=0.06 bash $M/code/image_gen/script/launch_keep_gpu_busy.sh $N_GPU $M/tmp/output/_runtime_logs/ctr_rm_v3/hb >> $L/full.log 2>&1; fi
cd $M/code/reward/ctr
OMP_NUM_THREADS=$N_CPU $PY $M/code/reward/ctr/eval/eval_v31.py --exp $EXP --ref V0 --cands V1,V2,V3,V4 --gen-dirs $GEN > $L/eval.log 2>&1; step "eval rc=$?"
step ALL_DONE
