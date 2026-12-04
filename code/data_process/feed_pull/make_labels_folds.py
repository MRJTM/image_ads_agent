#!/usr/bin/env python3
"""feed_pull: parameterized copy of code/reward/ctr_plan/make_labels_folds_v2.py for a new feed window.

Differences vs v2 (logic otherwise identical, same output files/columns):
  - --data-dir instead of the hard-coded 20261001_20261030_feed path;
  - feature gate: v2 required l14 + plan_E0_en + S1 features for both awemes. New windows have no features yet,
    so the default gate is "both awemes have fully valid image URLs" (= rows of feed_pairs_all_v2_with_img_url.csv);
    pass --feat-index/--vision-npz/--plan-npz to reproduce the v2 gate once features exist;
  - --split (OOT cut, default = 14 days before the last date): period E = both dates < split, L = both >= split
    (the OOT test period), X = crosses the cut;
  - ctr20 file = <data-dir>/plan_pairs/pairs_ctr20.csv written by build_pairs.py (show>=50, raw rel diff>=20%).

--- original v2 docstring ---
任务 D：CTR RM 数据/标签 v2 —— 生成 cv_folds_v2.json + labels_v2_pairs.csv + labels_v2_units.csv。

输入：feed_pairs_all_v2_with_img_url.csv（191,310 原始 pair，同 campaign 两个 carousel，各带 show/click/date）。
特征门槛：两侧 aweme 同时有 vision_emb_l14、plan_emb_E0_en、S1 clip 缓存索引（I0/S0/S1 同一批数据）。

单位（unit，pointwise 观测）= (campaign, aweme, date)，show/click 取该 pair 行里的 d3 值（同 key 多行时校验一致，取 max）。
pair（v2）= 原始 pair 按无序 (campaign, unit_a, unit_b) 去重；字段：
  y_ctr20 / is_ctr20：是否在 plan_pairs/pairs_ctr20.csv（show≥50、相对差≥20%）里及方向（对照标签）
  bt_t = c_a/(c_a+c_b)、bt_n = c_a+c_b、log_show_ratio = log(s_a/s_b) —— Bradley-Terry / 条件二项（Poisson 条件化，
       campaign 固定效应在差分里消掉，click 越多权重越大 = 按 show 加权）
  period：E（两侧 date≤1023）/ L（两侧 ≥1024）/ X（跨切分点）——OOT 用
分组：union-find over {campaign, aweme, advertiser_id, 图片 URI(去签名，carousel_image_urls.json.uris.json), 归一化 title}。
  title 只并入出现在 ≤ TITLE_MAX_CAMPS 个 campaign 的非空 title（防止通用 title 把全集连成一片），记录被跳过的数量。
big：pair 数 top3 的 campaign 所在的连通分量 → fold "B"（大 campaign 口径，单独 held-out）。
small：其余分量按「合格 campaign 数」（≥5 条 ctr20 pair 且两类都有）分层贪心分到 K=5 折，次级按 pair 数均衡。
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FEED = RAW = CTR20 = URIS = None  # set from --data-dir in main()
SPLIT = None
TITLE_MAX_CAMPS = 20
MIN_QUAL = 5
csv.field_size_limit(1 << 30)


class UF:
    def __init__(self):
        self.p = {}

    def f(self, x):
        p = self.p
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def u(self, a, b):
        ra, rb = self.f(a), self.f(b)
        if ra != rb:
            self.p[ra] = rb


def norm_title(t):
    return re.sub(r"\s+", " ", (t or "").strip().lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", type=int, default=0, help="OOT cut yyyymmdd; default = last date - 13 days")
    ap.add_argument("--feat-index", default="", help="optional v2 gate: S1 clip cache index.json")
    ap.add_argument("--vision-npz", default="", help="optional v2 gate: embedding/vision_emb_l14.npz")
    ap.add_argument("--plan-npz", default="", help="optional v2 gate: plan_emb_E0_en.npz")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-big", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    global FEED, RAW, CTR20, URIS, SPLIT
    FEED = os.path.abspath(a.data_dir)
    RAW = os.path.join(FEED, "feed_pairs_all_v2_with_img_url.csv")
    CTR20 = os.path.join(FEED, "plan_pairs/pairs_ctr20.csv")
    URIS = os.path.join(FEED, "carousel_info/carousel_image_urls.json.uris.json")
    t0 = time.time()
    ok_aw = set(json.load(open(os.path.join(FEED, "carousel_info/carousel_image_urls.json"))))
    gate = "aweme 在 carousel_info/carousel_image_urls.json（全部图片 URL 有效）"
    if a.vision_npz:
        ok_aw &= set(np.load(a.vision_npz).files)
        gate += " + vision npz"
    if a.plan_npz:
        ok_aw &= set(np.load(a.plan_npz).files)
        gate += " + plan npz"
    if a.feat_index:
        ok_aw &= set(json.load(open(a.feat_index)))
        gate += " + S1 index"
    uris = json.load(open(URIS))
    if a.split:
        SPLIT = a.split
    else:
        import datetime as _dt
        last = None
        for r in csv.DictReader(open(RAW, encoding="utf-8-sig")):
            m = max(r["date_a"], r["date_b"])
            last = m if last is None or m > last else last
        SPLIT = int((_dt.datetime.strptime(last, "%Y%m%d") - _dt.timedelta(days=13)).strftime("%Y%m%d"))
    print(f"[split] OOT period L = dates >= {SPLIT}", flush=True)
    # ctr20 方向：key=(camp, a, b, da, db)
    c20 = {}
    for r in csv.DictReader(open(CTR20, encoding="utf-8-sig")):
        c20[(r["campaign_id"], r["aweme_a"].strip(), r["aweme_b"].strip(), r["date_a"], r["date_b"])] = \
            1 if float(r["ctr_a"]) > float(r["ctr_b"]) else 0
    print(f"[load] feat_ok awemes={len(ok_aw)} ctr20={len(c20)} {time.time()-t0:.0f}s", flush=True)

    units, unit_of = [], {}
    pairs, seen = [], set()
    n_raw = n_feat = n_dup = n_conf = 0
    side_cols = None
    for r in csv.DictReader(open(RAW, encoding="utf-8-sig")):
        n_raw += 1
        camp = r["campaign_id"]
        aw = {s: r[f"aweme_{s}"].strip() for s in "ab"}
        if not (aw["a"] in ok_aw and aw["b"] in ok_aw) or aw["a"] == aw["b"]:
            continue
        n_feat += 1
        if side_cols is None:
            side_cols = sorted({c[:-2] for c in r if c.endswith("_a") and c[:-2] + "_b" in r})
        uid = {}
        for s in "ab":
            key = (camp, aw[s], r[f"date_{s}"])
            sh, ck = float(r[f"show_{s}"] or 0), float(r[f"click_{s}"] or 0)
            if key not in unit_of:
                u = {"unit": len(units), "campaign_id": camp, "aweme": aw[s], "date": r[f"date_{s}"],
                     "show": sh, "click": ck, "ad_type": r.get("ad_type", "feed")}
                for c in side_cols:
                    if c not in ("show", "click", "ctr", "date", "aweme"):
                        u[c] = r[f"{c}_{s}"]
                unit_of[key] = len(units)
                units.append(u)
            else:
                u = units[unit_of[key]]
                if (u["show"], u["click"]) != (sh, ck):
                    n_conf += 1
                    u["show"], u["click"] = max(u["show"], sh), max(u["click"], ck)
            uid[s] = unit_of[key]
        k = (camp, min(uid["a"], uid["b"]), max(uid["a"], uid["b"]))
        if k in seen:
            n_dup += 1
            continue
        seen.add(k)
        y20 = c20.get((camp, aw["a"], aw["b"], r["date_a"], r["date_b"]))
        pairs.append({"campaign_id": camp, "ua": uid["a"], "ub": uid["b"], "is_ctr20": int(y20 is not None),
                      "y_ctr20": -1 if y20 is None else y20})
    print(f"[pairs] raw={n_raw} feat_ok={n_feat} dedup_pairs={len(pairs)} dup={n_dup} units={len(units)} "
          f"unit_conflict={n_conf} {time.time()-t0:.0f}s", flush=True)

    # 补 pair 字段
    for p in pairs:
        ua, ub = units[p["ua"]], units[p["ub"]]
        ca, cb, sa, sb = ua["click"], ub["click"], max(ua["show"], 1.0), max(ub["show"], 1.0)
        p.update(aweme_a=ua["aweme"], aweme_b=ub["aweme"], date_a=ua["date"], date_b=ub["date"],
                 show_a=ua["show"], show_b=ub["show"], click_a=ca, click_b=cb,
                 bt_n=ca + cb, bt_t=(ca / (ca + cb)) if ca + cb > 0 else 0.5,
                 log_show_ratio=math.log(sa / sb))
        da, db = int(ua["date"]), int(ub["date"])
        p["period"] = "E" if (da < SPLIT and db < SPLIT) else ("L" if (da >= SPLIT and db >= SPLIT) else "X")

    # ---------------- 分组
    title_camps = collections.defaultdict(set)
    for u in units:
        t = norm_title(u.get("title"))
        if t:
            title_camps[t].add(u["campaign_id"])
    uf = UF()
    n_title_skip = 0
    for u in units:
        c = "c:" + u["campaign_id"]
        uf.u(c, "w:" + u["aweme"])
        if u.get("advertiser_id"):
            uf.u(c, "a:" + u["advertiser_id"])
        for im in uris.get(u["aweme"], []) or []:
            uf.u(c, "i:" + str(im))
        t = norm_title(u.get("title"))
        if t:
            if len(title_camps[t]) <= TITLE_MAX_CAMPS:
                uf.u(c, "t:" + t)
            else:
                n_title_skip += 1
    camps = sorted({p["campaign_id"] for p in pairs})
    grp_of = {c: uf.f("c:" + c) for c in camps}
    gid = {g: i for i, g in enumerate(sorted(set(grp_of.values())))}
    grp_of = {c: gid[g] for c, g in grp_of.items()}

    npair = collections.Counter(p["campaign_id"] for p in pairs)
    n20 = collections.Counter(p["campaign_id"] for p in pairs if p["is_ctr20"])
    pos20 = collections.Counter(p["campaign_id"] for p in pairs if p["is_ctr20"] and p["y_ctr20"] == 1)
    qual = {c for c in camps if n20[c] >= MIN_QUAL and 0 < pos20[c] < n20[c]}
    gpairs = collections.Counter()
    gqual = collections.Counter()
    gcamps = collections.defaultdict(list)
    for c in camps:
        gpairs[grp_of[c]] += npair[c]
        gqual[grp_of[c]] += c in qual
        gcamps[grp_of[c]].append(c)
    big_camps = [c for c, _ in npair.most_common(a.n_big)]
    big_groups = {grp_of[c] for c in big_camps}
    # 分层贪心：合格 campaign 多的分量先放，放进 (qual, pairs) 最少的折
    rng = np.random.default_rng(a.seed)
    gs = [g for g in gpairs if g not in big_groups]
    rng.shuffle(gs)
    gs.sort(key=lambda g: (-gqual[g], -gpairs[g]))
    fq = [0] * a.k
    fp = [0] * a.k
    fold_of_group = {}
    for g in gs:
        if gqual[g] > 0:
            f = min(range(a.k), key=lambda i: (fq[i], fp[i]))
        else:
            f = min(range(a.k), key=lambda i: (fp[i], fq[i]))
        fold_of_group[g] = f
        fq[f] += gqual[g]
        fp[f] += gpairs[g]
    for g in big_groups:
        fold_of_group[g] = "B"
    camp_fold = {c: fold_of_group[grp_of[c]] for c in camps}

    # 统计
    fs = collections.defaultdict(lambda: collections.Counter())
    for c in camps:
        f = str(camp_fold[c])
        fs[f]["campaigns"] += 1
        fs[f]["qual_campaigns"] += c in qual
        fs[f]["pairs"] += npair[c]
        fs[f]["ctr20_pairs"] += n20[c]
    per = collections.Counter((p["period"]) for p in pairs)
    per20 = collections.Counter((p["period"]) for p in pairs if p["is_ctr20"])
    gsz = sorted(gpairs.values(), reverse=True)
    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "code/data_process/feed_pull/make_labels_folds.py (copy of ctr_plan/make_labels_folds_v2.py)",
        "raw_csv": os.path.relpath(RAW, REPO), "ctr20_csv": os.path.relpath(CTR20, REPO),
        "feature_gate": gate, "period_rule": f"E: both dates < {SPLIT}; L (OOT test): both >= {SPLIT}; X: crosses",
        "n_raw": n_raw, "n_feat_ok": n_feat, "n_pairs": len(pairs), "n_dup_dropped": n_dup, "n_units": len(units),
        "unit_conflict_rows": n_conf, "n_campaigns": len(camps), "n_qual_campaigns": len(qual),
        "qual_rule": f">={MIN_QUAL} ctr20 pair 且两类都有（全部日期）",
        "group_mode": "union(campaign, aweme, advertiser_id, image_uri, title[≤%d campaign])" % TITLE_MAX_CAMPS,
        "title_links_skipped_units": n_title_skip, "n_groups": len(gpairs),
        "largest_groups_pairs": gsz[:10], "big_campaigns": {c: npair[c] for c in big_camps},
        "big_groups_campaigns": {str(g): len(gcamps[g]) for g in big_groups},
        "k": a.k, "seed": a.seed, "split_date_oot": SPLIT,
        "period_pairs": dict(per), "period_ctr20_pairs": dict(per20), "fold_stats": {k: dict(v) for k, v in fs.items()},
        "labels": {
            "ctr20": "is_ctr20=1 的 pair，y_ctr20 = [ctr_a > ctr_b]（对照，与 v1 相同的 pair 定义）",
            "bt": "全部 pair：logit = f_a − f_b + log_show_ratio，目标 bt_t = c_a/(c_a+c_b)，权重 bt_n = c_a+c_b（条件 Poisson/二项，campaign 固定效应在差分中消掉）",
            "pt": "pointwise：units 表 click ~ Binomial(show, σ(α_campaign + f(x)))，α_campaign 显式固定效应",
        },
        "sampling": {"cap200": "训练时每 epoch 每个 campaign 至多抽 200 条（pt：200 个 unit）",
                     "isq": "全部样本，权重 ∝ 1/√n_campaign（均值归一到 1）"},
    }
    out = {"meta": meta, "campaign_fold": camp_fold, "group_of_campaign": grp_of,
           "qual_campaigns": sorted(qual), "big_campaigns": big_camps}
    json.dump(out, open(os.path.join(FEED, "cv_folds_v2.json"), "w"), ensure_ascii=False, indent=1)
    pf = ["campaign_id", "fold", "group", "ua", "ub", "aweme_a", "aweme_b", "date_a", "date_b", "show_a", "show_b",
          "click_a", "click_b", "is_ctr20", "y_ctr20", "bt_n", "bt_t", "log_show_ratio", "period"]
    with open(os.path.join(FEED, "labels_v2_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pf, extrasaction="ignore")
        w.writeheader()
        for p in pairs:
            p["fold"] = camp_fold[p["campaign_id"]]
            p["group"] = grp_of[p["campaign_id"]]
            w.writerow(p)
    ucols = ["unit", "campaign_id", "aweme", "date", "show", "click", "ad_type"] + \
        [c for c in side_cols if c not in ("show", "click", "ctr", "date", "aweme")]
    with open(os.path.join(FEED, "labels_v2_units.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ucols + ["fold", "period"], extrasaction="ignore")
        w.writeheader()
        for u in units:
            u["fold"] = camp_fold[u["campaign_id"]]
            u["period"] = "E" if int(u["date"]) < SPLIT else "L"
            w.writerow(u)
    print(json.dumps({k: meta[k] for k in ("n_pairs", "n_units", "n_campaigns", "n_qual_campaigns", "n_groups",
                                           "largest_groups_pairs", "big_campaigns", "big_groups_campaigns",
                                           "fold_stats", "period_pairs", "period_ctr20_pairs",
                                           "title_links_skipped_units")}, indent=1), flush=True)
    print(f"DONE {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
