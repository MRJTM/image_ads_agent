#!/usr/bin/env python3
"""P0-5：CTR RM 折/分组 v3 —— 只重算分组与折，只写 cv_folds_v3.json。

为什么要有 v3（对应 review §5 P0-5）：
  1. v2 的连通分量没有并入归一化 external_url（落地页），同一落地页的 campaign 会被分到不同折
     → 主 OOF 口径存在落地页跨折泄漏（新窗口 25,242 pairs / 4.60%）。
  2. v2 用「pair 数 top3 的单个 campaign 所在分量 → fold B」来隔离巨型分量，规则跟 campaign 排名绑定，
     对 6,685 个分量的长尾不稳健（新窗口 group 3811 = 65,144 pairs / 231 合格 campaign，
     占 fold 0 的 25.9%，campaign 等权 AUC 的方差被单簇主导）。
  3. 因此 v3：
     - 分组边改为 union(campaign, aweme, advertiser_id, image_uri, title[≤T 个 campaign],
       normalized external_url[≤U 个 campaign])；
     - 去掉 top-N campaign 规则，改为**按分量规模隔离**：pair 占比 ≥ --max-group-share 或
       合格 campaign 数 ≥ --max-group-qual 的分量整体进 fold "B"；其余分量按合格 campaign 数
       分层贪心分到 K 折；
     - 结果只写 <data-dir>/cv_folds_v3.json，绝不覆盖 cv_folds_v2.json（会做前后 sha256 校验）；
     - 打印 v2 → v3 的前后对比表：折大小、每折最大分量占比、aweme / image URI / title /
       external_url / v2_group 的跨折泄漏。

输入（只读）：<data-dir>/labels_v2_units.csv、labels_v2_pairs.csv、cv_folds_v2.json、
             carousel_info/carousel_image_urls.json.uris.json
输出（只写）：<data-dir>/cv_folds_v3.json

  python code/reward/ctr_plan/make_labels_folds_v3.py \
      --data-dir tmp/benchmark/carousel_reward/20260809_20261129_feed
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys
import time
from urllib.parse import urlsplit

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TITLE_MAX_CAMPS = 20
URL_MAX_CAMPS = 20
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


def norm_url(u):
    """归一化 external_url：去 scheme/host 大小写差异与签名参数，只留 host + path。"""
    u = (u or "").strip()
    if not u or u == "__NULL__":
        return ""
    s = urlsplit(u)
    return (s.netloc.lower() + s.path.rstrip("/")).strip()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_inputs(data_dir):
    units = list(csv.DictReader(open(os.path.join(data_dir, "labels_v2_units.csv"))))
    pairs = list(csv.DictReader(open(os.path.join(data_dir, "labels_v2_pairs.csv"))))
    uris_path = os.path.join(data_dir, "carousel_info/carousel_image_urls.json.uris.json")
    uris = json.load(open(uris_path)) if os.path.exists(uris_path) else {}
    return units, pairs, uris


def build_groups(units, pairs, uris, title_max, url_max):
    """v3 分组：在 v2 的边之外加入归一化 external_url（≤url_max 个 campaign）。"""
    title_camps = collections.defaultdict(set)
    url_camps = collections.defaultdict(set)
    for u in units:
        t = norm_title(u.get("title"))
        if t:
            title_camps[t].add(u["campaign_id"])
        x = norm_url(u.get("external_url"))
        if x:
            url_camps[x].add(u["campaign_id"])
    uf = UF()
    n_title_skip = n_url_skip = 0
    url_used = 0
    for u in units:
        c = "c:" + u["campaign_id"]
        uf.u(c, "w:" + u["aweme"])
        if u.get("advertiser_id"):
            uf.u(c, "a:" + u["advertiser_id"])
        for im in uris.get(u["aweme"], []) or []:
            uf.u(c, "i:" + str(im))
        t = norm_title(u.get("title"))
        if t:
            if len(title_camps[t]) <= title_max:
                uf.u(c, "t:" + t)
            else:
                n_title_skip += 1
        x = norm_url(u.get("external_url"))
        if x:
            if len(url_camps[x]) <= url_max:
                uf.u(c, "u:" + x)
                url_used += 1
            else:
                n_url_skip += 1
    camps = sorted({p["campaign_id"] for p in pairs})
    grp = {c: uf.f("c:" + c) for c in camps}
    gid = {g: i for i, g in enumerate(sorted(set(grp.values()), key=str))}
    grp = {c: gid[g] for c, g in grp.items()}
    info = {"title_links_skipped_units": n_title_skip, "url_links_skipped_units": n_url_skip,
            "url_links_used_units": url_used,
            "n_title_generic": sum(1 for t, cs in title_camps.items() if len(cs) > title_max),
            "n_url_generic": sum(1 for x, cs in url_camps.items() if len(cs) > url_max),
            "n_url_distinct": len(url_camps)}
    return grp, info


def assign_folds(grp, npair, n20, pos20, k, max_share, max_qual, seed):
    camps = sorted(grp)
    qual = {c for c in camps if n20[c] >= MIN_QUAL and 0 < pos20[c] < n20[c]}
    gpairs = collections.Counter()
    gqual = collections.Counter()
    gcamps = collections.defaultdict(list)
    for c in camps:
        gpairs[grp[c]] += npair[c]
        gqual[grp[c]] += c in qual
        gcamps[grp[c]].append(c)
    total = sum(npair.values())
    oversized = {g for g in gpairs if gpairs[g] / total >= max_share or gqual[g] >= max_qual}
    rng = np.random.default_rng(seed)
    gs = [g for g in gpairs if g not in oversized]
    rng.shuffle(gs)
    gs.sort(key=lambda g: (-gqual[g], -gpairs[g]))
    fq = [0] * k
    fp = [0] * k
    fold_of_group = {}
    for g in gs:
        f = (min(range(k), key=lambda i: (fq[i], fp[i])) if gqual[g] > 0
             else min(range(k), key=lambda i: (fp[i], fq[i])))
        fold_of_group[g] = f
        fq[f] += gqual[g]
        fp[f] += gpairs[g]
    for g in oversized:
        fold_of_group[g] = "B"
    camp_fold = {c: fold_of_group[grp[c]] for c in camps}
    return camp_fold, qual, gpairs, gqual, gcamps, oversized, total


def fold_stats(camp_fold, npair, n20, qual):
    fs = collections.defaultdict(lambda: collections.Counter())
    for c, f in camp_fold.items():
        f = str(f)
        fs[f]["campaigns"] += 1
        fs[f]["qual_campaigns"] += c in qual
        fs[f]["pairs"] += npair[c]
        fs[f]["ctr20_pairs"] += n20[c]
    return {f: dict(v) for f, v in fs.items()}


def component_share(camp_fold, grp, npair):
    """每折内最大单一分量（v3 分组）的 pair 占比。"""
    fpair = collections.Counter()
    fgp = collections.defaultdict(collections.Counter)
    for c, f in camp_fold.items():
        f = str(f)
        fpair[f] += npair[c]
        fgp[f][grp[c]] += npair[c]
    out = {}
    for f, tot in fpair.items():
        g, p = max(fgp[f].items(), key=lambda kv: kv[1])
        out[f] = {"max_component_pairs": int(p), "fold_pairs": int(tot),
                  "max_component_share": round(p / max(1, tot), 4), "group": str(g),
                  "n_components": len(fgp[f])}
    return out


def leakage(camp_fold, u, pua, pub, npairs, uris, v2_group, title_max, url_max):
    """跨折实体泄漏：pair 任一端实体在另一折也出现过 → 记为泄漏 pair。"""
    n = len(u["campaign_id"])
    ents = {
        "aweme": [set() for _ in range(n)],
        "title": [set() for _ in range(n)],
        "external_url": [set() for _ in range(n)],
        "image_uri": [set() for _ in range(n)],
        "v2_group": [set() for _ in range(n)],
    }
    title_camps = collections.defaultdict(set)
    url_camps = collections.defaultdict(set)
    for i in range(n):
        a = u["aweme"][i]
        ents["aweme"][i].add(a)
        ents["title"][i].add(norm_title(u["title"][i]))
        ents["external_url"][i].add(norm_url(u["external_url"][i]))
        ents["image_uri"][i].update(str(x) for x in (uris.get(a, []) or []))
        ents["v2_group"][i].add(str(v2_group.get(u["campaign_id"][i], "")))
        title_camps[norm_title(u["title"][i])].add(u["campaign_id"][i])
        url_camps[norm_url(u["external_url"][i])].add(u["campaign_id"][i])
    # 只统计「可作为分组边」的实体，generic title/url（> 阈值 campaign）单独报
    generic_title = {t for t, cs in title_camps.items() if t and len(cs) > title_max}
    generic_url = {x for x, cs in url_camps.items() if x and len(cs) > url_max}
    res = {}
    total_pairs = npairs
    for name, per_unit in ents.items():
        ent_folds = collections.defaultdict(set)
        for i in range(n):
            f = str(camp_fold.get(u["campaign_id"][i]))
            for e in per_unit[i]:
                if e:
                    ent_folds[e].add(f)
        multi = {e for e, fs in ent_folds.items() if len(fs) > 1}
        leaked = 0
        for ia, ib in zip(pua, pub):
            if (per_unit[ia] | per_unit[ib]) & multi:
                leaked += 1
        res[name] = {"leaked_pairs": leaked, "leak_share": round(leaked / max(1, total_pairs), 6),
                     "n_multi_fold_entities": len(multi)}
    res["_generic"] = {"titles": len(generic_title) - (1 if "" in generic_title else 0),
                       "urls": len(generic_url) - (1 if "" in generic_url else 0),
                       "note": "generic title/url（连接 > 阈值的 campaign）不参与分组边，其跨折泄漏已计入上表"}
    return res


def assert_no_v2_overwrite(data_dir, out):
    v2 = os.path.join(data_dir, "cv_folds_v2.json")
    if os.path.basename(out) != "cv_folds_v3.json":
        sys.exit(f"拒绝写入 {out}：脚本只允许写 cv_folds_v3.json")
    if os.path.realpath(out) == os.path.realpath(v2):
        sys.exit("拒绝覆盖 cv_folds_v2.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--v2-folds", default=None, help="默认 <data-dir>/cv_folds_v2.json（只读，用于 before 对比）")
    ap.add_argument("--out", default=None, help="默认 <data-dir>/cv_folds_v3.json（只能写这个文件名）")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-group-share", type=float, default=0.03,
                    help="分量 pair 占比 ≥ 该值 → 整体隔离到 fold B（默认 0.03）")
    ap.add_argument("--max-group-qual", type=int, default=100,
                    help="分量合格 campaign 数 ≥ 该值 → 整体隔离到 fold B（默认 100）")
    ap.add_argument("--title-max-camps", type=int, default=TITLE_MAX_CAMPS)
    ap.add_argument("--url-max-camps", type=int, default=URL_MAX_CAMPS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    data_dir = a.data_dir
    v2_path = a.v2_folds or os.path.join(data_dir, "cv_folds_v2.json")
    out = a.out or os.path.join(data_dir, "cv_folds_v3.json")
    assert_no_v2_overwrite(data_dir, out)
    v2_hash_before = sha256(v2_path)

    units, pairs, uris = load_inputs(data_dir)
    u = {
        "ix": {int(x["unit"]): i for i, x in enumerate(units)},
        "campaign_id": [x["campaign_id"] for x in units],
        "aweme": [x["aweme"] for x in units],
        "title": [x.get("title") or "" for x in units],
        "external_url": [x.get("external_url") or "" for x in units],
    }
    npair = collections.Counter(p["campaign_id"] for p in pairs)
    n20 = collections.Counter(p["campaign_id"] for p in pairs if p["is_ctr20"] == "1")
    pos20 = collections.Counter(p["campaign_id"] for p in pairs
                                if p["is_ctr20"] == "1" and p["y_ctr20"] == "1")
    camps = sorted({p["campaign_id"] for p in pairs})
    pua = np.array([u["ix"][int(p["ua"])] for p in pairs], np.int64)
    pub = np.array([u["ix"][int(p["ub"])] for p in pairs], np.int64)
    print(f"[load] units={len(units)} pairs={len(pairs)} campaigns={len(camps)} {time.time()-t0:.0f}s", flush=True)

    v2 = json.load(open(v2_path))
    v2_fold = v2["campaign_fold"]
    v2_group = v2.get("group_of_campaign", {})

    grp, ginfo = build_groups(units, pairs, uris, a.title_max_camps, a.url_max_camps)
    print(f"[groups] v3 n_groups={len(set(grp.values()))} (v2={len(set(v2_group.values()))}) "
          f"title_skip_units={ginfo['title_links_skipped_units']} url_skip_units={ginfo['url_links_skipped_units']} "
          f"generic_title={ginfo['n_title_generic']} generic_url={ginfo['n_url_generic']} "
          f"{time.time()-t0:.0f}s", flush=True)

    camp_fold, qual, gpairs, gqual, gcamps, oversized, total_pairs = assign_folds(
        grp, npair, n20, pos20, a.k, a.max_group_share, a.max_group_qual, a.seed)

    v2_stats = fold_stats({c: v2_fold[c] for c in camps}, npair, n20, qual)
    v3_stats = fold_stats(camp_fold, npair, n20, qual)
    v2_share = component_share({c: v2_fold[c] for c in camps}, v2_group, npair)
    v3_share = component_share(camp_fold, grp, npair)
    v2_leak = leakage({c: v2_fold[c] for c in camps}, u, pua, pub, len(pairs), uris, v2_group,
                      a.title_max_camps, a.url_max_camps)
    v3_leak = leakage(camp_fold, u, pua, pub, len(pairs), uris, v2_group, a.title_max_camps, a.url_max_camps)

    # ---- 前后对比表 ----
    L = []
    L.append("# cv_folds_v2 → cv_folds_v3（分组/隔离/泄漏 前后对比）")
    L.append("")
    L.append(f"data_dir = `{os.path.relpath(data_dir, REPO)}`；pairs = {total_pairs:,}；campaigns = {len(camps):,}；"
             f"K = {a.k}；分量隔离阈值：pair 占比 ≥ {a.max_group_share:.1%} 或 合格 campaign ≥ {a.max_group_qual}")
    L.append("")
    L.append("## 折大小")
    L.append("")
    L.append("| fold | v2 campaigns | v2 qual | v2 pairs (share) | v3 campaigns | v3 qual | v3 pairs (share) |")
    L.append("|---|---|---|---|---|---|---|")
    folds = [str(i) for i in range(a.k)] + ["B"]
    for f in folds:
        s2, s3 = v2_stats.get(f, {}), v3_stats.get(f, {})
        p2, p3 = s2.get("pairs", 0), s3.get("pairs", 0)
        L.append(f"| {f} | {s2.get('campaigns', 0):,} | {s2.get('qual_campaigns', 0):,} | "
                 f"{p2:,} ({p2/total_pairs:.2%}) | {s3.get('campaigns', 0):,} | {s3.get('qual_campaigns', 0):,} | "
                 f"{p3:,} ({p3/total_pairs:.2%}) |")
    main2 = sum(v2_stats.get(str(i), {}).get("pairs", 0) for i in range(a.k))
    main3 = sum(v3_stats.get(str(i), {}).get("pairs", 0) for i in range(a.k))
    L.append(f"| **main(0..{a.k-1})** | — | — | {main2:,} ({main2/total_pairs:.2%}) | — | — | "
             f"{main3:,} ({main3/total_pairs:.2%}) |")
    L.append("")
    L.append("## 每折最大单分量占比（campaign 等权 AUC 的方差主导项）")
    L.append("")
    L.append("| fold | v2 max component share | v3 max component share |")
    L.append("|---|---|---|")
    for f in folds:
        a2 = v2_share.get(f, {}).get("max_component_share")
        a3 = v3_share.get(f, {}).get("max_component_share")
        L.append(f"| {f} | {'—' if a2 is None else f'{a2:.2%}'} | {'—' if a3 is None else f'{a3:.2%}'} |")
    m2 = max((v["max_component_share"] for v in v2_share.values()), default=0.0)
    m3 = max((v["max_component_share"] for v in v3_share.values()), default=0.0)
    L.append(f"| **max over folds** | **{m2:.2%}** | **{m3:.2%}** |")
    L.append("")
    L.append("## 跨折泄漏（pair 任一端实体出现在其它折）")
    L.append("")
    L.append("| entity | v2 leaked pairs | v2 share | v3 leaked pairs | v3 share |")
    L.append("|---|---|---|---|---|")
    for name in ("aweme", "image_uri", "title", "external_url", "v2_group"):
        x2, x3 = v2_leak[name], v3_leak[name]
        L.append(f"| {name} | {x2['leaked_pairs']:,} | {x2['leak_share']:.2%} | "
                 f"{x3['leaked_pairs']:,} | {x3['leak_share']:.2%} |")
    L.append("")
    L.append(f"generic（不参与分组边）：v2/v3 相同 — titles={v2_leak['_generic']['titles']}，"
             f"urls={v2_leak['_generic']['urls']}；这些实体的跨折泄漏已计入上表。")
    L.append("")
    L.append("## 被隔离到 fold B 的超大分量（v3）")
    L.append("")
    L.append("| group | pairs | pair share | qual campaigns | campaigns |")
    L.append("|---|---|---|---|---|")
    for g in sorted(oversized, key=lambda x: -gpairs[x]):
        L.append(f"| {g} | {gpairs[g]:,} | {gpairs[g]/total_pairs:.2%} | {gqual[g]} | {len(gcamps[g])} |")
    table = "\n".join(L)
    print("\n" + table + "\n", flush=True)
    # 表格只写到 tmp，避免在只读数据目录里产生额外文件
    tbl_dir = os.path.join(REPO, "tmp/logs")
    os.makedirs(tbl_dir, exist_ok=True)
    tbl_path = os.path.join(tbl_dir, "cv_folds_v3_table.md")
    open(tbl_path, "w").write(table + "\n")

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "code/reward/ctr_plan/make_labels_folds_v3.py",
        "source_v2": os.path.relpath(v2_path, REPO), "v2_sha256": v2_hash_before,
        "data_dir": os.path.relpath(data_dir, REPO),
        "n_pairs": total_pairs, "n_campaigns": len(camps), "n_qual_campaigns": len(qual),
        "n_groups": len(set(grp.values())), "n_groups_v2": len(set(v2_group.values())),
        "k": a.k, "seed": a.seed, "split_date_oot": v2.get("meta", {}).get("split_date_oot"),
        "qual_rule": f">={MIN_QUAL} ctr20 pair 且两类都有（全部日期）",
        "group_mode": ("union(campaign, aweme, advertiser_id, image_uri, "
                       "title[≤%d campaign], normalized_external_url[≤%d campaign])"
                       % (a.title_max_camps, a.url_max_camps)),
        "isolation_rule": ("oversized component -> fold B if pair_share >= %.4f or qual_campaigns >= %d"
                           % (a.max_group_share, a.max_group_qual)),
        "isolation_replaces": "v2 的「pair 数 top3 单 campaign 所在分量 → B」",
        **ginfo,
        "url_norm": "urlsplit(u).netloc.lower() + path.rstrip('/')",
        "oversized_groups": {str(g): {"pairs": gpairs[g], "pair_share": round(gpairs[g] / total_pairs, 4),
                                      "qual_campaigns": gqual[g], "campaigns": len(gcamps[g])}
                             for g in oversized},
        "fold_stats": v3_stats, "fold_stats_v2": v2_stats,
        "max_component_share": v3_share, "max_component_share_v2": v2_share,
        "cross_fold_leakage": v3_leak, "cross_fold_leakage_v2": v2_leak,
        "labels": v2.get("meta", {}).get("labels"),
        "sampling": v2.get("meta", {}).get("sampling"),
    }
    out_obj = {"meta": meta, "campaign_fold": camp_fold, "group_of_campaign": grp,
               "qual_campaigns": sorted(qual),
               "big_campaigns": [max(gcamps[g], key=lambda c: npair[c]) for g in sorted(oversized, key=str)]}
    tmp = out + ".tmp"
    json.dump(out_obj, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    v2_hash_after = sha256(v2_path)
    assert v2_hash_before == v2_hash_after, "cv_folds_v2.json 被改动了！"
    print(f"[write] {out} ; cv_folds_v2.json 未被修改（sha256 {v2_hash_after[:16]}…）")
    print(f"V3_DONE {time.time()-t0:.0f}s table={os.path.relpath(tbl_path, REPO)}")


if __name__ == "__main__":
    main()