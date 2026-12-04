#!/usr/bin/env python3
"""raw_units/*.jsonl  ->  feed_pairs_all_v2.csv (same 57 columns / formatting as 20261001_20261030_feed)
                       +  plan_pairs/pairs_ctr20.csv          (show>=50 & raw rel CTR diff>=20%, subset of all_v2)
                       +  plan_pairs/pairs_strict_ctr20.csv   (coordinator rules, see below; NOT in the old window)
                       +  raw_units/units_stats.json

Pairing rules for feed_pairs_all_v2.csv, reverse-engineered from the old CSV (no SQL in the repo; see README):
  unit         = one table row (campaign_id, aweme_item_id, date); show/click = show_d3/click_d3
                 (old data: date - creative_create_date == 3 for 100% of rows; d3 = matured 3-day window)
  unit filter  = show >= 1000                                     (old min show_a/b is exactly 1000)
  pair         = two units in the SAME campaign_id, SAME deliver_country_code, SAME external_url,
                 different aweme, any date gap                     (old: 0 kept pairs violate any of these)
                 abs(ctr_a - ctr_b) >= 0.002                        (old min abs_ctr_diff is exactly 0.002)
  orientation  = aweme_a < aweme_b (numeric)                        (old: 100%)
  NOT reproduced: the old file keeps only ~78% of the eligible pairs in mid-size campaigns (looks like random
  sub-sampling; 6,324 of 6,821 campaigns are complete). We keep all eligible pairs (a superset).

Strict pairs (task rules, separate file): same campaign & country, show>=50 both, same inventory_type,
  |date_a - date_b| <= 1 day, smoothed CTR (click + A*p0)/(show + A) with p0 = pooled pair CTR, A = 100
  (same smoothing as code/reward/ctr_v3), relative smoothed difference >= 20%.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import glob
import itertools
import json
import os
import time

HEADER = ("ad_type,campaign_id,aweme_a,aweme_b,show_a,show_b,click_a,click_b,ctr_a,ctr_b,abs_ctr_diff,date_a,date_b,"
          "country_a,country_b,query_a,query_b,advertiser_id_a,advertiser_id_b,advertiser_name_a,advertiser_name_b,"
          "advertiser_brand_name_a,advertiser_brand_name_b,is_smb_advertiser_a,is_smb_advertiser_b,"
          "adgroup_text_language_a,adgroup_text_language_b,adgroup_optimize_goal_a,adgroup_optimize_goal_b,"
          "creative_id_a,creative_id_b,inventory_type_a,inventory_type_b,l1_vertical_tag_a,l1_vertical_tag_b,"
          "l2_vertical_tag_a,l2_vertical_tag_b,l3_vertical_tag_a,l3_vertical_tag_b,l4_vertical_tag_a,l4_vertical_tag_b,"
          "title_a,title_b,external_url_a,external_url_b,creative_create_date_a,creative_create_date_b,"
          "advertiser_id_same,adgroup_text_language_same,adgroup_optimize_goal_same,inventory_type_same,"
          "l1_vertical_tag_same,l2_vertical_tag_same,l3_vertical_tag_same,l4_vertical_tag_same,title_same,"
          "external_url_same").split(",")
SIDE = ["aweme", "show", "click", "ctr", "date", "country", "query", "advertiser_id", "advertiser_name",
        "advertiser_brand_name", "is_smb_advertiser", "adgroup_text_language", "adgroup_optimize_goal",
        "creative_id", "inventory_type", "l1_vertical_tag", "l2_vertical_tag", "l3_vertical_tag", "l4_vertical_tag",
        "title", "external_url", "creative_create_date"]
SAME = ["advertiser_id", "adgroup_text_language", "adgroup_optimize_goal", "inventory_type", "l1_vertical_tag",
        "l2_vertical_tag", "l3_vertical_tag", "l4_vertical_tag", "title", "external_url"]
NULL = "__NULL__"
ALPHA = 100.0


def sval(v):
    return NULL if v is None else str(v)


def ymd(v):
    if v is None:
        return NULL
    s = str(v).strip()
    if len(s) == 10 and s[4] == "-":
        return s.replace("-", "")
    return s


def dord(s):
    return dt.datetime.strptime(s, "%Y%m%d").toordinal()


def load_units(raw_dir, show_col, click_col, min_show=0.0, aweme_ok=None):
    """Dedup to one row per (campaign, aweme, date) = max show row. Rows below min_show or with aweme not in
    aweme_ok are dropped before dedup (equivalent: they can never be the max-show row of a kept unit)."""
    units, dup_keys, n_rows = {}, 0, 0
    for path in sorted(glob.glob(os.path.join(raw_dir, "units_*.jsonl"))):
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            n_rows += 1
            if min_show and float(r.get(show_col) or 0.0) < min_show:
                continue
            if aweme_ok is not None and sval(r.get("aweme_item_id")) not in aweme_ok:
                continue
            u = {
                "campaign_id": sval(r.get("campaign_id")), "aweme": sval(r.get("aweme_item_id")),
                "date": sval(r.get("date")), "ad_type": sval(r.get("ad_type")),
                "show": float(r.get(show_col) or 0.0), "click": float(r.get(click_col) or 0.0),
                "country": sval(r.get("deliver_country_code")),
                "query": "" if r.get("query") in (None, "") else str(r["query"]),
                "creative_create_date": ymd(r.get("creative_create_date")),
            }
            for c in ("advertiser_id", "advertiser_name", "advertiser_brand_name", "is_smb_advertiser",
                      "adgroup_text_language", "adgroup_optimize_goal", "creative_id", "inventory_type",
                      "l1_vertical_tag", "l2_vertical_tag", "l3_vertical_tag", "l4_vertical_tag", "title",
                      "external_url"):
                u[c] = sval(r.get(c))
            u["ctr"] = u["click"] / u["show"] if u["show"] > 0 else 0.0
            k = (u["campaign_id"], u["aweme"], u["date"])
            if k in units:
                dup_keys += 1
                if u["show"] <= units[k]["show"]:   # keep the row with the larger show (logged)
                    continue
            units[k] = u
    return list(units.values()), n_rows, dup_keys


def fmt_side(u):
    return {"aweme": u["aweme"], "show": repr(u["show"]), "click": repr(u["click"]), "ctr": repr(u["ctr"]),
            **{c: u[c] for c in SIDE if c not in ("aweme", "show", "click", "ctr")}}


def pair_row(a, b):
    fa, fb = fmt_side(a), fmt_side(b)
    row = {"ad_type": a["ad_type"], "campaign_id": a["campaign_id"],
           "abs_ctr_diff": repr(abs(a["ctr"] - b["ctr"]))}
    for c in SIDE:
        row[f"{c}_a"], row[f"{c}_b"] = fa[c], fb[c]
    for c in SAME:
        row[f"{c}_same"] = "1" if a[c] == b[c] else "0"
    return row


def ctr20_from_img_csv(data_dir):
    """Rewrite plan_pairs/pairs_ctr20.csv from feed_pairs_all_v2_with_img_url.csv (old layout: 59 columns incl.
    image_urls_a/b; filter show>=50 both & raw rel CTR diff>=20%, as code/reward/ctr_plan/auto_research.py)."""
    src = os.path.join(data_dir, "feed_pairs_all_v2_with_img_url.csv")
    dst = os.path.join(data_dir, "plan_pairs/pairs_ctr20.csv")
    n = k = 0
    with open(src, newline="", encoding="utf-8-sig") as f, open(dst + ".tmp", "w", newline="", encoding="utf-8") as g:
        rd = csv.DictReader(f)
        w = csv.DictWriter(g, fieldnames=rd.fieldnames)
        w.writeheader()
        for r in rd:
            n += 1
            ca, cb = float(r["ctr_a"]), float(r["ctr_b"])
            if float(r["show_a"]) >= 50 and float(r["show_b"]) >= 50 and abs(ca - cb) / max(ca, cb, 1e-9) >= 0.20:
                w.writerow(r)
                k += 1
    os.replace(dst + ".tmp", dst)
    print(json.dumps({"ctr20_from_img_csv": {"rows_in": n, "pairs_ctr20": k}}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctr20-from-img-csv", action="store_true",
                    help="only rewrite plan_pairs/pairs_ctr20.csv from the with_img_url CSV (run after fetch_urls)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--min-show", type=float, default=1000.0)
    ap.add_argument("--min-abs-diff", type=float, default=0.002)
    ap.add_argument("--show-col", default="show_d3")
    ap.add_argument("--click-col", default="click_d3")
    ap.add_argument("--units-jsonl-dir", default="", help="default <data-dir>/raw_units")
    ap.add_argument("--no-strict", action="store_true",
                    help="bulk mode: skip pairs_strict_ctr20 here and load only units with show>=min-show")
    ap.add_argument("--strict-valid-only", action="store_true",
                    help="only (re)write plan_pairs/pairs_strict_ctr20.csv, restricted to carousels with fully valid "
                         "image URLs (carousel_info/carousel_image_urls.json); run after fetch_urls")
    a = ap.parse_args()
    if a.ctr20_from_img_csv:
        return ctr20_from_img_csv(a.data_dir)
    t0 = time.time()
    raw_dir = a.units_jsonl_dir or os.path.join(a.data_dir, "raw_units")
    aweme_ok = None
    if a.strict_valid_only:
        aweme_ok = set(json.load(open(os.path.join(a.data_dir, "carousel_info/carousel_image_urls.json"))))
    units, n_rows, dup = load_units(raw_dir, a.show_col, a.click_col,
                                    min_show=a.min_show if a.no_strict else 50.0 if a.strict_valid_only else 0.0,
                                    aweme_ok=aweme_ok)
    by_camp = collections.defaultdict(list)
    for u in units:
        by_camp[u["campaign_id"]].append(u)
    stats = collections.Counter(rows=n_rows, units=len(units), dup_unit_rows=dup)

    os.makedirs(os.path.join(a.data_dir, "plan_pairs"), exist_ok=True)
    do_main = not a.strict_valid_only
    do_strict = not a.no_strict
    outs = {}
    if do_main:
        outs["feed_pairs_all_v2"] = os.path.join(a.data_dir, "feed_pairs_all_v2.csv")
        outs["pairs_ctr20"] = os.path.join(a.data_dir, "plan_pairs/pairs_ctr20.csv")
    if do_strict:
        outs["pairs_strict_ctr20"] = os.path.join(a.data_dir, "plan_pairs/pairs_strict_ctr20.csv")
    fh = {k: open(v + ".tmp", "w", newline="", encoding="utf-8") for k, v in outs.items()}
    wr = {k: csv.DictWriter(f, fieldnames=HEADER) for k, f in fh.items()}
    for w in wr.values():
        w.writeheader()
    w_all, w_20, w_st = wr.get("feed_pairs_all_v2"), wr.get("pairs_ctr20"), wr.get("pairs_strict_ctr20")
    for camp, us in by_camp.items():
        us.sort(key=lambda u: (int(u["aweme"]), u["date"]))
        for x, y in itertools.combinations(us, 2):
            if x["aweme"] == y["aweme"] or x["country"] != y["country"]:
                continue
            a_, b_ = (x, y) if int(x["aweme"]) < int(y["aweme"]) else (y, x)
            # strict (show>=50 universe)
            if (w_st is not None and a_["show"] >= 50 and b_["show"] >= 50 and a_["inventory_type"] == b_["inventory_type"]
                    and abs(dord(a_["date"]) - dord(b_["date"])) <= 1):
                p0 = (a_["click"] + b_["click"]) / max(a_["show"] + b_["show"], 1.0)
                sa = (a_["click"] + ALPHA * p0) / (a_["show"] + ALPHA)
                sb = (b_["click"] + ALPHA * p0) / (b_["show"] + ALPHA)
                if max(sa, sb) > 0 and abs(sa - sb) / max(sa, sb) >= 0.2:
                    w_st.writerow(pair_row(a_, b_))
                    stats["pairs_strict_ctr20"] += 1
            # old all_v2 rules
            if w_all is None or a_["show"] < a.min_show or b_["show"] < a.min_show or a_["external_url"] != b_["external_url"]:
                continue
            if abs(a_["ctr"] - b_["ctr"]) < a.min_abs_diff - 1e-15:
                continue
            row = pair_row(a_, b_)
            w_all.writerow(row)
            stats["pairs_all_v2"] += 1
            m = max(a_["ctr"], b_["ctr"], 1e-9)
            if a_["show"] >= 50 and b_["show"] >= 50 and abs(a_["ctr"] - b_["ctr"]) / m >= 0.2:
                w_20.writerow(row)
                stats["pairs_ctr20"] += 1
    for k, f in fh.items():
        f.close()
        os.replace(outs[k] + ".tmp", outs[k])
    stats["units_show_ge_min"] = sum(u["show"] >= a.min_show for u in units)
    stats["campaigns"] = len(by_camp)
    out = dict(stats, params=vars(a), secs=round(time.time() - t0, 1))
    name = "units_stats_strict.json" if a.strict_valid_only else "units_stats.json"
    json.dump(out, open(os.path.join(raw_dir, name), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
