#!/usr/bin/env python3
"""EU27+EEA-filtered derived copy of the old window (owner decision 2026-12-01: ROW-only data).

Reads tmp/benchmark/carousel_reward/20261001_20261030_feed/ (read-only) and writes tmp/benchmark/carousel_reward/20261001_20261030_feed_noneu/:
  feed_pairs_all_v2.csv, feed_pairs_all_v2_with_img_url.csv, plan_pairs/pairs_ctr20.csv : drop a pair if either side's country is excluded
  labels_v2_units.csv : drop units whose country is excluded (unit ids unchanged)
  labels_v2_pairs.csv : drop pairs referencing a dropped unit (ua/ub keep the original unit ids)
  noneu_meta.json     : counts before/after
cv_folds_v2.json and features are NOT copied: fold/group ids in the label files stay valid (same campaigns).
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from pull_units import EXCLUDED_COUNTRIES  # noqa: E402

SRC = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
DST = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed_noneu")
EX = set(EXCLUDED_COUNTRIES)
csv.field_size_limit(1 << 30)


def filt(rel, keep):
    src, dst = os.path.join(SRC, rel), os.path.join(DST, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    n = k = 0
    with open(src, newline="", encoding="utf-8-sig") as f, open(dst + ".tmp", "w", newline="", encoding="utf-8") as g:
        rd = csv.DictReader(f)
        w = csv.DictWriter(g, fieldnames=rd.fieldnames)
        w.writeheader()
        for r in rd:
            n += 1
            if keep(r):
                w.writerow(r)
                k += 1
    os.replace(dst + ".tmp", dst)
    return {"in": n, "out": k}


def main():
    os.makedirs(DST, exist_ok=True)
    meta = {"excluded_countries": sorted(EX), "source": os.path.relpath(SRC, REPO)}
    pair_keep = lambda r: r["country_a"] not in EX and r["country_b"] not in EX  # noqa: E731
    for rel in ("feed_pairs_all_v2.csv", "feed_pairs_all_v2_with_img_url.csv", "plan_pairs/pairs_ctr20.csv"):
        meta[rel] = filt(rel, pair_keep)
    dropped = set()
    with open(os.path.join(SRC, "labels_v2_units.csv"), newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["country"] in EX:
                dropped.add(r["unit"])
    meta["labels_v2_units.csv"] = filt("labels_v2_units.csv", lambda r: r["unit"] not in dropped)
    meta["labels_v2_pairs.csv"] = filt("labels_v2_pairs.csv", lambda r: r["ua"] not in dropped and r["ub"] not in dropped)
    json.dump(meta, open(os.path.join(DST, "noneu_meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
