#!/bin/bash
# wait until no RL / eval job holds the GPUs, then GPU fp16 vs CPU parity on one card, then heartbeat if idle
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent; cd $M
ENVF=${ENVF:-$(ls /mnt/local/localcache00/ctr_v31_env.sh /tmp/ctr_v31_local/ctr_v31_env.sh 2>/dev/null | head -1)}; source $ENVF
L=$M/tmp/output/_runtime_logs/ctr_rm_v3/parity_watch.log
busy() { pgrep -f "train_planner_policy_[s]tep.py|flux_[w]orker.py|vllm.[e]ntrypoints|_[v]llm_eval.py|imgctr_[c]kpt_eval.py|gen_[f]eats.py|encode_[v]ision" >/dev/null; }
echo "wait start $(date -u +%FT%T)" >> $L
while busy; do sleep 120; done
echo "gpus free $(date -u +%FT%T)" >> $L
for p in $(pgrep -f "hb_keepgpu_[m]arker"); do g=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p'); [ "$g" = 0 ] && kill $p; done
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY code/reward/ctr/tests/test_gpu_parity.py --gpu cuda:0 --n-cases 30 \
  --out $M/tmp/output/_runtime_logs/ctr_rm_v3/gpu_parity.json >> $L 2>&1
echo "PARITY rc=$? $(date -u +%FT%T)" >> $L
if ! busy; then pkill -f "hb_keepgpu_[m]arker"; sleep 2; HB_SIZE=16384 HB_SLEEP=0.06 bash $M/code/image_gen/script/launch_keep_gpu_busy.sh $N_GPU $M/tmp/output/_runtime_logs/ctr_rm_v3/hb >> $L 2>&1; fi
echo WATCH_DONE >> $L
