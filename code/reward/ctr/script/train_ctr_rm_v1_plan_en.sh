#!/bin/bash
# 英文 plan 重训（tmp/output/20261201_142736_plan_rm_en_retrain）的训练部分，供复现用。
# 原始一次性流水线在 tmp/plan_rm_en_retrain/worker_pipeline.sh（tmp/ 被 gitignore，这里只保留训练这一步）。
#
# 前置（已跑过，产物在共享盘）：
#   tmp/benchmark/20261001_20261030_feed/feature/20261201_plan_emb_{e0,e1,e3}/plan_emb_{E0,E1,E3}_en.npz
#   tmp/benchmark/20261001_20261030_feed/feature/20261201_plan_emb_ablation_e0-e4/plan_emb_{E0,E1,E3}_en_abl.npz
#   tmp/benchmark/20261001_20261030_feed/feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs/{pairs_ctr20.csv,strict_holdout_campaigns_20261024.txt}
#
# 关键：--select-metric camp_eq 必须显式传。train_ctr_rm_v1.py 的默认值已恢复成 pair_auc
# （与改动前一致，见 tmp/output/20261205_111308_analysis_归档/plan_rm_en_retrain_review_20261201.md 的 P0-1），
# 本实验是按内部 val 的 campaign 等权 AUC 选 best.pt，不能依赖默认值。
set -u
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
L=/mnt/local/localcache00
P=${PY:-$L/venv_enc/bin/python}          # 需要 torch；换机器时用 PY=... 覆盖
FEED=$M/tmp/benchmark/20261001_20261030_feed
EXP=${EXP:-$M/tmp/output/20261201_142736_plan_rm_en_retrain}
SEEDS=${SEEDS:-"42 43 44 45 46"}
LOG=${LOG:-$M/tmp/output/_runtime_logs/plan_rm_en_retrain}
mkdir -p "$LOG" "$EXP/en" "$EXP/cn"
cd "$M"

# cfgs: 组:编码器:维度:特征文件（顺序与原始流水线一致，决定显卡轮转与产物命名）
for cfg in "en:E0:512:$FEED/feature/20261201_plan_emb_e0/plan_emb_E0_en.npz" \
           "en:E1:1024:$FEED/feature/20261201_plan_emb_e1/plan_emb_E1_en.npz" \
           "en:E3:1024:$FEED/feature/20261201_plan_emb_e3/plan_emb_E3_en.npz" \
           "cn:E0:512:$FEED/feature/20261201_plan_emb_e0/plan_emb_E0.npz"; do
  IFS=: read grp e dim f <<< "$cfg"
  for s in $SEEDS; do
    r=$EXP/$grp/${e}_s$s
    if [ -f "$r/done.json" ]; then echo "skip $r"; continue; fi
    CUDA_VISIBLE_DEVICES=${GPU:-0} "$P" code/reward/ctr/train/train_ctr_rm_v1.py --out-root "$EXP/$grp" --run-name "${e}_s$s" \
      --pairs-csv "$FEED/feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs/pairs_ctr20.csv" --cache-dir tmp/cache/data \
      --vision-emb "$f" --vision-dim "$dim" --epochs 6 --batch 256 --adapter --seed "$s" --num-threads 8 \
      --strict-dates --exclude-campaigns "$FEED/feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs/strict_holdout_campaigns_20261024.txt" \
      --internal-val-frac 0.15 --internal-val-seed 0 --select-metric camp_eq --eval-every 50 \
      > "$LOG/train_${grp}_${e}_s$s.log" 2>&1
    echo "[train] $grp $e s$s rc=$? $(date +%T)"
  done
done