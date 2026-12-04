#!/usr/bin/env python3
"""严格切分 + campaign 分组：导出严格 holdout 的 campaign 列表，训练时排除这些 campaign。

holdout 定义与 eval_encoder_cmp 一致：feed_pairs_all_v2_with_img_url.csv 经 PairDataset 过滤
（show≥50、ΔCTR≥20%），两侧日期都 ≥ split_date，且两侧都有 plan 特征。
输出：tmp/benchmark/.../plan_pairs/strict_holdout_campaigns_<split>.txt，并打印训练侧剩余 pair 数。
"""
import argparse, csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctr"))
from dataset import PairDataset, load_rows  # noqa: E402
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
FEED = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")

ap = argparse.ArgumentParser()
ap.add_argument("--split-date", type=int, default=20261024)
ap.add_argument("--plan-emb", default=os.path.join(FEED, "plan_emb_E0.npz"))
a = ap.parse_args()
with np.load(a.plan_emb) as z:
    keys = set(z.files)
dummy = {k: np.zeros((1, 1), np.float32) for k in keys}
txt = {"[FEED]": np.zeros(1, np.float32)}
allrows = [r for r in csv.DictReader(open(os.path.join(FEED, "feed_pairs_all_v2_with_img_url.csv")))
           if r["aweme_a"].strip() in keys and r["aweme_b"].strip() in keys]
ds = PairDataset(allrows, dummy, txt, {}, a.split_date, "val", strict_dates=True)
camps = sorted({str(r.get("campaign_id")) for r, _ in ds.samples})
out = os.path.join(FEED, f"plan_pairs/strict_holdout_campaigns_{a.split_date}.txt")
open(out, "w").write("\n".join(camps) + "\n")
tr = load_rows(os.path.join(FEED, "plan_pairs/pairs_ctr20.csv"))
tr = [r for r in tr if str(r["aweme_a"]).strip() in keys and str(r["aweme_b"]).strip() in keys]
ex = set(camps)
for strict in (False, True):
    t = PairDataset(tr, dummy, txt, {}, a.split_date, "train", strict_dates=strict)
    n_keep = sum(1 for r, _ in t.samples if str(r.get("campaign_id")) not in ex)
    print(f"train strict_dates={strict}: {len(t.samples)} pairs, after excluding holdout campaigns: {n_keep} "
          f"({len({str(r.get('campaign_id')) for r, _ in t.samples if str(r.get('campaign_id')) not in ex})} campaigns)")
print(f"holdout strict pairs={len(ds.samples)} campaigns={len(camps)} -> {out}")
