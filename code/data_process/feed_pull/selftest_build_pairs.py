#!/usr/bin/env python3
"""Self-test for build_pairs.py: rebuild units from the OLD feed_pairs_all_v2.csv (units with show>=1000 only),
run build_pairs on them, and check (1) every old pair is reproduced, (2) all 57 columns match byte-for-byte,
(3) how many extra pairs we emit (the old file sub-sampled mid-size campaigns).
Writes only to the given scratch dir.  usage: selftest_build_pairs.py <scratch_dir> [max_rows]
"""
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OLD = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_all_v2.csv")
MAP = {"aweme_item_id": "aweme", "deliver_country_code": "country", "show_d3": "show", "click_d3": "click"}
COLS = ["campaign_id", "date", "ad_type", "query", "advertiser_id", "advertiser_name", "advertiser_brand_name",
        "is_smb_advertiser", "adgroup_text_language", "adgroup_optimize_goal", "creative_id", "inventory_type",
        "l1_vertical_tag", "l2_vertical_tag", "l3_vertical_tag", "l4_vertical_tag", "title", "external_url",
        "creative_create_date", "aweme_item_id", "deliver_country_code", "show_d3", "click_d3"]
NUMERIC = {"show_a", "show_b", "click_a", "click_b", "ctr_a", "ctr_b", "abs_ctr_diff"}


def main():
    scratch = sys.argv[1]
    max_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    os.makedirs(os.path.join(scratch, "raw_units"), exist_ok=True)
    old = []
    units = {}
    with open(OLD, newline="", encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if max_rows and i >= max_rows:
                break
            old.append(r)
            for s in "ab":
                u = {}
                for c in COLS:
                    src = MAP.get(c, c)
                    v = r["campaign_id"] if c == "campaign_id" else r["ad_type"] if c == "ad_type" else r[f"{src}_{s}"]
                    if c in ("show_d3", "click_d3"):
                        v = float(v)
                    elif v == "__NULL__":
                        v = None
                    u[c] = v
                units[(r["campaign_id"], r[f"aweme_{s}"], r[f"date_{s}"])] = u
    with open(os.path.join(scratch, "raw_units/units_selftest.jsonl"), "w") as f:
        for u in units.values():
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    subprocess.check_call([sys.executable, os.path.join(HERE, "build_pairs.py"), "--data-dir", scratch],
                          stdout=subprocess.DEVNULL)
    new = {}
    with open(os.path.join(scratch, "feed_pairs_all_v2.csv"), newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        hdr_new = rd.fieldnames
        for r in rd:
            new[(r["campaign_id"], r["aweme_a"], r["date_a"], r["aweme_b"], r["date_b"])] = r
    hdr_old = list(old[0].keys())
    missing = mism = 0
    bad_cols, ulp = {}, {}
    for r in old:
        k = (r["campaign_id"], r["aweme_a"], r["date_a"], r["aweme_b"], r["date_b"])
        n = new.get(k)
        if n is None:
            missing += 1
            continue
        for c in hdr_old:
            if c in NUMERIC and r[c] != n[c] and abs(float(r[c]) - float(n[c])) <= 1e-12 * max(1.0, abs(float(r[c]))):
                ulp[c] = ulp.get(c, 0) + 1   # last-ulp float differences (old file computed upstream)
                continue
            if r[c] != n[c]:
                mism += 1
                bad_cols[c] = bad_cols.get(c, 0) + 1
                break
    res = {"header_equal": hdr_old == hdr_new, "old_pairs": len(old), "units": len(units), "new_pairs": len(new),
           "old_missing_in_new": missing, "rows_with_value_mismatch": mism, "mismatch_cols": bad_cols, "ulp_only_diffs": ulp,
           "extra_pairs_ratio": round(len(new) / max(1, len(old)), 3)}
    print(json.dumps(res, indent=1))
    ok = res["header_equal"] and missing == 0 and mism == 0
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
