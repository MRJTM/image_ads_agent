#!/usr/bin/env python3
"""K 折交叉拟合的折划分 + L1 降噪标签（plan RM / image-CTR RM 共用一份）。

产物（W1 plan RM 与 W2 image-CTR 同口径评估共读，已存在则不覆盖，除非 --force）：
  tmp/benchmark/carousel_reward/20261001_20261030_feed/cv_folds_v1.json
      {meta, campaign_fold: {campaign_id: fold}, group_of_campaign: {campaign_id: gid}, fold_stats}
  tmp/benchmark/carousel_reward/20261001_20261030_feed/labels_l1.csv
      pairs_ctr20 的每一行一条：campaign_id, aweme_a, aweme_b, date_a, date_b, fold,
      strict_ok（两侧日期同在切分点一侧）, y_l0, keep_l1, y_l1, ctr_post_a/b, lo/hi_a/b

分组：campaign 为基本单元，经共享 aweme（可选再并 advertiser）做连通分量，同一分量必进同一折。
  先试 campaign+advertiser+aweme；若最大分量 > 25% pair 或折间 pair 数比 > 2，退回 campaign+aweme。
  （单个最大 campaign 本身就占 27%，所以 25% 阈值只能用来判断「advertiser 合并有没有把大 campaign 粘到一起」：
    比较的是 merge 后最大分量 vs 最大单 campaign。）
折分配：分量按 pair 数降序，贪心放进当前 pair 最少的折（同分随机，seed 固定）。
日期 embargo：strict_ok = 两侧日期同在 split_date(20261024) 的同一侧；跨切分点的 pair 训练和评估都不用。

L1 标签：两侧 show ≥ L1_MIN_SHOW；每个 campaign 的 Beta 先验 mean = 该 campaign 汇总 CTR、强度 L1_PRIOR_K
  （伪曝光数）；后验 Beta(α0+click, β0+show−click)，取 L1_CI 等尾区间；两侧区间不重叠才保留，
  y_l1 = 1[后验均值 a > b]。
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import time

import numpy as np
from scipy.stats import beta as beta_dist

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
FEED = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
PAIRS = os.path.join(FEED, "plan_pairs/pairs_ctr20.csv")
OUT_FOLDS = os.path.join(FEED, "cv_folds_v1.json")
OUT_L1 = os.path.join(FEED, "labels_l1.csv")

L1_MIN_SHOW = 2000
L1_PRIOR_K = 200.0
L1_CI = 0.95


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def components(rows, use_adv):
    d = DSU()
    for r in rows:
        c = "c:" + r["campaign_id"]
        d.find(c)
        for s in ("a", "b"):
            d.union(c, "w:" + r[f"aweme_{s}"].strip())
            if use_adv:
                d.union(c, "v:" + r[f"advertiser_id_{s}"].strip())
    return {r["campaign_id"]: d.find("c:" + r["campaign_id"]) for r in rows}


def assign(rows, comp, k, seed):
    cnt = collections.Counter(comp[r["campaign_id"]] for r in rows if r["_strict"])
    for g in set(comp.values()):
        cnt.setdefault(g, 0)
    rng = random.Random(seed)
    groups = sorted(cnt, key=lambda g: (-cnt[g], rng.random()))
    load = [0] * k
    gf = {}
    for g in groups:
        m = min(load)
        f = rng.choice([i for i in range(k) if load[i] == m])
        gf[g] = f
        load[f] += cnt[g]
    return gf, load, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-date", default="20261024")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if os.path.exists(OUT_FOLDS) and os.path.exists(OUT_L1) and not a.force:
        print("已存在，直接复用：", OUT_FOLDS, OUT_L1)
        return
    rows = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
    for r in rows:
        r["_strict"] = (r["date_a"] >= a.split_date) == (r["date_b"] >= a.split_date)
    n_strict = sum(r["_strict"] for r in rows)
    max_camp = max(collections.Counter(r["campaign_id"] for r in rows if r["_strict"]).values())

    chosen = None
    tried = {}
    for mode, use_adv in (("campaign+advertiser+aweme", True), ("campaign+aweme", False)):
        comp = components(rows, use_adv)
        gf, load, cnt = assign(rows, comp, a.k, a.seed)
        big = max(cnt.values())
        ratio = max(load) / max(1, min(load))
        tried[mode] = {"n_groups": len(set(comp.values())), "largest_group_pairs": big,
                       "largest_group_frac": round(big / n_strict, 4),
                       "largest_campaign_frac": round(max_camp / n_strict, 4),
                       "fold_pairs": load, "fold_ratio": round(ratio, 3)}
        print(mode, json.dumps(tried[mode]))
        # 单 campaign 已占 >25%，故阈值判定：merge 后最大分量比最大单 campaign 还多出 >25% 总量的一半以上
        # 才算「被 advertiser 粘大」；或折间比 > 2
        glued = big > max(0.25 * n_strict, max_camp) + 1e-9
        if not glued and ratio <= 2.0:
            chosen = (mode, comp, gf, load)
            break
    if chosen is None:
        chosen = (mode, comp, gf, load)
    mode, comp, gf, load = chosen
    camp_fold = {c: gf[g] for c, g in comp.items()}

    # ---- L1 标签 ----
    camp_sc = collections.defaultdict(lambda: [0.0, 0.0])   # campaign -> [click, show]（按 aweme 去重）
    seen = set()
    for r in rows:
        for s in ("a", "b"):
            key = (r["campaign_id"], r[f"aweme_{s}"], r[f"date_{s}"])
            if key in seen:
                continue
            seen.add(key)
            camp_sc[r["campaign_id"]][0] += float(r[f"click_{s}"])
            camp_sc[r["campaign_id"]][1] += float(r[f"show_{s}"])
    lo_q, hi_q = (1 - L1_CI) / 2, 1 - (1 - L1_CI) / 2
    out = []
    n_keep = 0
    for r in rows:
        cl, sh = camp_sc[r["campaign_id"]]
        mu = min(max(cl / max(sh, 1.0), 1e-5), 1 - 1e-5)
        a0, b0 = mu * L1_PRIOR_K, (1 - mu) * L1_PRIOR_K
        st = {}
        for s in ("a", "b"):
            c, n = float(r[f"click_{s}"]), float(r[f"show_{s}"])
            al, be = a0 + c, b0 + max(n - c, 0.0)
            st[s] = (al / (al + be), beta_dist.ppf(lo_q, al, be), beta_dist.ppf(hi_q, al, be), n)
        ok_show = st["a"][3] >= L1_MIN_SHOW and st["b"][3] >= L1_MIN_SHOW
        disjoint = st["a"][1] > st["b"][2] or st["b"][1] > st["a"][2]
        keep = bool(ok_show and disjoint)
        n_keep += keep and r["_strict"]
        out.append({
            "campaign_id": r["campaign_id"], "aweme_a": r["aweme_a"].strip(), "aweme_b": r["aweme_b"].strip(),
            "date_a": r["date_a"], "date_b": r["date_b"], "fold": camp_fold[r["campaign_id"]],
            "strict_ok": int(r["_strict"]),
            "y_l0": int(float(r["ctr_a"]) > float(r["ctr_b"])),
            "keep_l1": int(keep), "y_l1": int(st["a"][0] > st["b"][0]),
            "ctr_post_a": f"{st['a'][0]:.6g}", "ctr_post_b": f"{st['b'][0]:.6g}",
            "lo_a": f"{st['a'][1]:.6g}", "hi_a": f"{st['a'][2]:.6g}",
            "lo_b": f"{st['b'][1]:.6g}", "hi_b": f"{st['b'][2]:.6g}",
        })
    flip = sum(1 for o in out if o["keep_l1"] and o["y_l1"] != o["y_l0"])
    with open(OUT_L1 + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    os.replace(OUT_L1 + ".tmp", OUT_L1)

    fold_stats = []
    for k in range(a.k):
        sub = [o for o in out if o["fold"] == k and o["strict_ok"]]
        fold_stats.append({"fold": k, "pairs_l0": len(sub), "pairs_l1": sum(o["keep_l1"] for o in sub),
                           "campaigns": len({o["campaign_id"] for o in sub})})
    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "creator": "W1 plan_rm_arch_cv (make_cv_folds.py)",
        "pairs_csv": os.path.relpath(PAIRS, REPO), "k": a.k, "seed": a.seed,
        "group_mode": mode, "group_tried": tried,
        "note_group": (f"strict 后最大单 campaign 占 {max_camp / n_strict:.1%}；判定规则（coordinator 约定）："
                       "最大分量 >25% 总 pair（若最大单 campaign 本身已 >25%，则以『advertiser 合并后比它更大』为准）"
                       "或折间 pair 数比 >2 时退回 campaign+aweme。"),
        "split_date": a.split_date, "embargo": "两侧日期同在 split_date 同一侧（strict_ok=1）才用于训练/评估",
        "n_pairs": len(rows), "n_strict": n_strict,
        "l1": {"min_show": L1_MIN_SHOW, "prior": "Beta, mean=campaign 汇总 CTR(按 aweme×date 去重)",
               "prior_k": L1_PRIOR_K, "ci": L1_CI, "rule": "两侧后验等尾区间不重叠",
               "n_keep_strict": n_keep, "n_flip_vs_l0": flip},
    }
    json.dump({"meta": meta, "fold_stats": fold_stats, "campaign_fold": camp_fold,
               "group_of_campaign": comp}, open(OUT_FOLDS + ".tmp", "w"), indent=1)
    os.replace(OUT_FOLDS + ".tmp", OUT_FOLDS)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(fold_stats))


if __name__ == "__main__":
    main()
