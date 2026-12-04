#!/usr/bin/env python3
"""Data summary for a feed window dir + side-by-side with the old 20261001_20261030_feed window.

Writes <data-dir>/data_summary.json and data_summary.md. Reads only CSV/JSON (no features).
usage: python3 code/data_process/feed_pull/summarize.py --data-dir tmp/benchmark/carousel_reward/<dir> [--old-dir ...]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OLD = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
csv.field_size_limit(1 << 30)
FILES = ["feed_pairs_all_v2.csv", "feed_pairs_all_v2_with_img_url.csv", "labels_v2_pairs.csv", "labels_v2_units.csv",
         "plan_pairs/pairs_ctr20.csv"]


def header(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8-sig") as f:
        return next(csv.reader(f))


def stats(d):
    s = {}
    p_all = os.path.join(d, "feed_pairs_all_v2.csv")
    units, camps_aw, per_day_pairs = {}, collections.defaultdict(set), collections.Counter()
    n = 0
    with open(p_all, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            n += 1
            per_day_pairs[r["date_a"]] += 1
            for x in "ab":
                units[(r["campaign_id"], r[f"aweme_{x}"], r[f"date_{x}"])] = 1
                camps_aw[r["campaign_id"]].add(r[f"aweme_{x}"])
    per_day_units = collections.Counter(k[2] for k in units)
    s["pairs_all_v2"] = n
    urls_all, urls_img = set(), set()
    with open(p_all, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            urls_all.add(r["external_url_a"]); urls_all.add(r["external_url_b"])
    p_img = os.path.join(d, "feed_pairs_all_v2_with_img_url.csv")
    if os.path.exists(p_img):
        with open(p_img, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                urls_img.add(r["external_url_a"]); urls_img.add(r["external_url_b"])
    s["unique_product_urls"] = len(urls_all)
    s["unique_product_urls_with_img"] = len(urls_img)
    s["disk_gb"] = round(sum(os.path.getsize(os.path.join(r_, f_)) for r_, _, fs in os.walk(d) for f_ in fs) / 1e9, 2)
    s["units_in_pairs"] = len(units)
    s["carousels_in_pairs"] = len({k[1] for k in units})
    s["campaigns_in_pairs"] = len(camps_aw)
    s["campaigns_ge2_carousels"] = sum(len(v) >= 2 for v in camps_aw.values())
    top = sorted(((len(v), c) for c, v in camps_aw.items()), reverse=True)[:3]
    s["dates"] = f"{min(per_day_units)}..{max(per_day_units)}" if per_day_units else ""
    s["n_dates"] = len(per_day_units)
    s["per_day"] = {d: {"units": per_day_units[d], "pairs_by_date_a": per_day_pairs[d]} for d in sorted(per_day_units)}
    pc = collections.Counter()
    with open(p_all, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pc[r["campaign_id"]] += 1
    s["top3_campaign_pair_share"] = round(sum(c for _, c in pc.most_common(3)) / max(1, n), 3)
    s["inventory_type_top"] = dict(collections.Counter(
        r for r in (u for u in [])).most_common(3))
    for name, rel in (("pairs_with_img_url", "feed_pairs_all_v2_with_img_url.csv"),
                      ("pairs_ctr20", "plan_pairs/pairs_ctr20.csv"),
                      ("pairs_strict_ctr20", "plan_pairs/pairs_strict_ctr20.csv"),
                      ("labels_v2_pairs", "labels_v2_pairs.csv"), ("labels_v2_units", "labels_v2_units.csv")):
        p = os.path.join(d, rel)
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8-sig") as f:
                s[name] = sum(1 for _ in csv.reader(f)) - 1
    p = os.path.join(d, "labels_v2_pairs.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        s["labels_period"] = dict(collections.Counter(r["period"] for r in rows))
        s["oot_L_ctr20_pairs"] = sum(r["period"] == "L" and r["is_ctr20"] == "1" for r in rows)
        s["oot_L_campaigns"] = len({r["campaign_id"] for r in rows if r["period"] == "L"})
    p = os.path.join(d, "labels_v2_units.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8-sig") as f:
            s["labels_units_period"] = dict(collections.Counter(r["period"] for r in csv.DictReader(f)))
    for rel in ("carousel_info/carousel_image_urls.json", "carousel_info/carousel_image_urls.json.uris.json"):
        p = os.path.join(d, rel)
        if os.path.exists(p):
            s[os.path.basename(rel)] = len(json.load(open(p)))
    p = os.path.join(d, "carousel_info/fetch_summary.json")
    if os.path.exists(p):
        s["url_fetch"] = json.load(open(p))
    p = os.path.join(d, "raw_units/units_stats.json")
    if os.path.exists(p):
        s["raw_units"] = json.load(open(p))
    p = os.path.join(d, "cv_folds_v2.json")
    if os.path.exists(p):
        m = json.load(open(p))["meta"]
        s["folds"] = {k: m.get(k) for k in ("n_campaigns", "n_qual_campaigns", "n_groups", "split_date_oot")}
    s.pop("inventory_type_top", None)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--old-dir", default=OLD)
    a = ap.parse_args()
    new, old = stats(a.data_dir), stats(a.old_dir)
    schema = {f: {"same_header": header(os.path.join(a.data_dir, f)) == header(os.path.join(a.old_dir, f)),
                  "new_only": sorted(set(header(os.path.join(a.data_dir, f)) or []) - set(header(os.path.join(a.old_dir, f)) or [])),
                  "old_only": sorted(set(header(os.path.join(a.old_dir, f)) or []) - set(header(os.path.join(a.data_dir, f)) or []))}
              for f in FILES}
    out = {"new_dir": os.path.abspath(a.data_dir).replace(REPO + "/", ""), "old_dir": os.path.abspath(a.old_dir).replace(REPO + "/", ""),
           "new": new, "old": old, "schema": schema}
    json.dump(out, open(os.path.join(a.data_dir, "data_summary.json"), "w"), indent=1, ensure_ascii=False)
    keys = ["dates", "n_dates", "units_in_pairs", "carousels_in_pairs", "campaigns_in_pairs", "campaigns_ge2_carousels",
            "pairs_all_v2", "top3_campaign_pair_share", "pairs_with_img_url", "carousel_image_urls.json",
            "pairs_ctr20", "pairs_strict_ctr20", "labels_v2_pairs", "labels_v2_units", "labels_period",
            "labels_units_period", "oot_L_ctr20_pairs", "oot_L_campaigns", "unique_product_urls",
            "unique_product_urls_with_img", "disk_gb"]
    md = [f"# data summary: {out['new_dir']} vs {out['old_dir']}", "", "| metric | new | old |", "|---|---|---|"]
    for k in keys:
        md.append(f"| {k} | {new.get(k, '—')} | {old.get(k, '—')} |")
    if "url_fetch" in new:
        md += ["", "## URL fetch (new)", "```", json.dumps(new["url_fetch"], indent=1), "```"]
    if "raw_units" in new:
        md += ["", "## raw units (new)", "```", json.dumps({k: v for k, v in new["raw_units"].items() if k != "params"}, indent=1), "```"]
    md += ["", "## schema vs old", "| file | same header | new-only cols | old-only cols |", "|---|---|---|---|"]
    for f, v in schema.items():
        md.append(f"| {f} | {v['same_header']} | {v['new_only']} | {v['old_only']} |")
    md += ["", "## per-day (new)", "| date | units | pairs (by date_a) |", "|---|---|---|"]
    for d, v in new["per_day"].items():
        md.append(f"| {d} | {v['units']} | {v['pairs_by_date_a']} |")
    open(os.path.join(a.data_dir, "data_summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:len(keys) + 4]))


if __name__ == "__main__":
    main()
