"""Split a pair-level carousel CSV into one JSON object per carousel.

Each row of `feed_pairs_all_v2_with_img_url.csv` contains two carousels
(side a / side b) that form a CTR pair.  For relevance-query generation we
want one record per carousel, keyed by the carousel id (aweme id), with all
carousel-level attributes and the image URLs.

Usage:
  python3 code/data_process/build_carousel_json.py
  python3 code/data_process/build_carousel_json.py --include-daily
  python3 code/data_process/build_carousel_json.py --include-observations

Outputs:
  tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_info/carousels.json
  tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_info/carousels_meta.json
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from datetime import datetime

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CSV = os.path.join(
    REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_all_v2_with_img_url.csv"
)
DEFAULT_OUT = os.path.join(
    REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_info/carousels.json"
)

# side-column -> output key (all carousel-level attributes from the CSV)
SIDE_FIELDS = {
    "query": "query",
    "advertiser_id": "advertiser_id",
    "advertiser_name": "advertiser_name",
    "advertiser_brand_name": "advertiser_brand_name",
    "is_smb_advertiser": "is_smb_advertiser",
    "country": "deliver_country_code",
    "adgroup_text_language": "adgroup_text_language",
    "adgroup_optimize_goal": "adgroup_optimize_goal",
    "creative_id": "creative_id",
    "inventory_type": "inventory_type",
    "l1_vertical_tag": "l1_vertical_tag",
    "l2_vertical_tag": "l2_vertical_tag",
    "l3_vertical_tag": "l3_vertical_tag",
    "l4_vertical_tag": "l4_vertical_tag",
    "title": "title",
    "external_url": "external_url",
    "creative_create_date": "creative_create_date",
}

# fields where a shorter/longer value should win instead of "first non-empty"
PREFER_LONGEST = {"title"}


def clean(value):
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value == "__NULL__" else value


def as_number(value):
    if value is None or str(value).strip() == "":
        return 0
    try:
        f = float(value)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return 0


def parse_images(raw):
    if not raw:
        return []
    try:
        arr = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(arr, list):
        return []
    out, seen = [], set()
    for u in arr:
        u = str(u).strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def parse_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def new_record(aweme, row, side):
    rec = {
        "carousel_id": str(aweme),
        "ad_type": clean(row.get("ad_type")),
        "campaign_id": clean(row.get("campaign_id")),
        "campaign_ids": [],
        "query": "",
        "n_images": 0,
        "image_urls": [],
        "metrics": {
            "n_pairs": 0,
            "n_counterparts": 0,
            "show_total": 0,
            "click_total": 0,
            "ctr": 0.0,
            "date_min": None,
            "date_max": None,
        },
        "daily": [],
        "field_conflicts": {},
    }
    for col, key in SIDE_FIELDS.items():
        rec[key] = clean(row.get(f"{col}_{side}"))
    rec["image_urls"] = parse_images(row.get(f"image_urls_{side}"))
    rec["n_images"] = len(rec["image_urls"])
    rec["_counterparts"] = set()
    rec["_daily"] = defaultdict(lambda: {"show": 0, "click": 0, "n_pairs": 0})
    return rec


def merge_static(rec, row, side, conflicts):
    for col, key in SIDE_FIELDS.items():
        val = clean(row.get(f"{col}_{side}"))
        if not val:
            continue
        old = rec.get(key, "")
        if not old:
            rec[key] = val
            continue
        if val == old:
            continue
        # prefer the longest title; otherwise keep the first non-empty value
        if key in PREFER_LONGEST and len(val) > len(old):
            rec[key] = val
        conflicts[key].add(val)
        conflicts[key].add(old)

    urls = parse_images(row.get(f"image_urls_{side}"))
    if urls:
        have = set(rec["image_urls"])
        for u in urls:
            if u not in have:
                rec["image_urls"].append(u)
                have.add(u)
        rec["n_images"] = len(rec["image_urls"])

    cdate = clean(row.get(f"creative_create_date_{side}"))
    if cdate:
        old = rec.get("creative_create_date", "")
        # keep the earliest create date (most conservative for age)
        if not old or cdate < old:
            rec["creative_create_date"] = cdate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--indent", type=int, default=2)
    ap.add_argument("--include-daily", action="store_true", default=True)
    ap.add_argument("--no-daily", dest="include_daily", action="store_false")
    ap.add_argument("--include-observations", action="store_true",
                    help="include one observation per pair row (larger file)")
    args = ap.parse_args()

    if not os.path.exists(args.pairs_csv):
        raise SystemExit(f"missing input: {args.pairs_csv}")

    records = {}
    conflicts = {}
    n_rows = 0
    n_side = 0

    with open(args.pairs_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            campaign = clean(row.get("campaign_id"))
            for side in ("a", "b"):
                aweme = clean(row.get(f"aweme_{side}"))
                if not aweme:
                    continue
                n_side += 1
                if aweme not in records:
                    records[aweme] = new_record(aweme, row, side)
                    conflicts[aweme] = defaultdict(set)
                rec = records[aweme]
                conf = conflicts[aweme]

                # pair-level campaign id
                if campaign:
                    rec["campaign_ids"].append(campaign)
                    if not rec.get("campaign_id"):
                        rec["campaign_id"] = campaign

                merge_static(rec, row, side, conf)

                show = as_number(row.get(f"show_{side}"))
                click = as_number(row.get(f"click_{side}"))
                date = clean(row.get(f"date_{side}"))
                other = "b" if side == "a" else "a"
                counterpart = clean(row.get(f"aweme_{other}"))

                m = rec["metrics"]
                m["n_pairs"] += 1
                if counterpart:
                    rec["_counterparts"].add(counterpart)
                if date:
                    d = rec["_daily"][date]
                    # the same carousel-day metrics repeat across different
                    # counterparts; take max instead of summing to avoid
                    # over-counting impressions/clicks.
                    d["show"] = max(d["show"], show)
                    d["click"] = max(d["click"], click)
                    d["n_pairs"] += 1
                    if m["date_min"] is None or date < m["date_min"]:
                        m["date_min"] = date
                    if m["date_max"] is None or date > m["date_max"]:
                        m["date_max"] = date

                if args.include_observations:
                    rec.setdefault("observations", []).append({
                        "date": date,
                        "campaign_id": campaign,
                        "show": show,
                        "click": click,
                        "ctr": (click / show) if show else 0.0,
                        "counterpart_id": counterpart,
                        "counterpart_show": as_number(row.get(f"show_{other}")),
                        "counterpart_click": as_number(row.get(f"click_{other}")),
                        "counterpart_ctr": as_number(row.get(f"ctr_{other}")),
                    })

    # finalize
    out = {}
    for aweme, rec in records.items():
        m = rec["metrics"]
        daily_items = sorted(rec.pop("_daily").items())
        show = sum(v["show"] for _, v in daily_items)
        click = sum(v["click"] for _, v in daily_items)
        m["show_total"] = show
        m["click_total"] = click
        m["ctr"] = (click / show) if show else 0.0
        m["n_counterparts"] = len(rec.pop("_counterparts", set()))
        m["campaign_count"] = len(set(rec["campaign_ids"]))
        rec["campaign_ids"] = sorted(set(rec["campaign_ids"]))
        if args.include_daily:
            rec["daily"] = [
                {"date": d, "show": v["show"], "click": v["click"],
                 "ctr": (v["click"] / v["show"]) if v["show"] else 0.0,
                 "n_pairs": v["n_pairs"]}
                for d, v in daily_items
            ]
        # normalize numeric categorical fields
        for key in ("is_smb_advertiser", "adgroup_optimize_goal"):
            v = rec.get(key)
            if isinstance(v, str) and v.strip().lstrip("-").isdigit():
                rec[key] = int(v)
        # keep only real conflicts; drop empty
        rec["field_conflicts"] = {
            k: sorted(v) for k, v in conflicts[aweme].items() if v
        }
        rec["has_conflicts"] = bool(rec["field_conflicts"])
        out[aweme] = rec

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=args.indent)
        f.write("\n")

    field_list = sorted(next(iter(out.values())).keys()) if out else []
    meta = {
        "schema_version": "1.0",
        "source_csv": os.path.abspath(args.pairs_csv),
        "output_json": os.path.abspath(args.out),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": n_rows,
        "side_records": n_side,
        "carousels": len(out),
        "avg_images_per_carousel": round(
            sum(r["n_images"] for r in out.values()) / max(1, len(out)), 4),
        "image_count_hist": dict(Counter(r["n_images"] for r in out.values()).most_common()),
        "carousels_with_conflicts": sum(1 for r in out.values() if r["field_conflicts"]),
        "conflict_fields": dict(Counter(
            k for r in out.values() for k in r["field_conflicts"]).most_common()),
        "field_list": field_list,
        "l1_hist": dict(Counter(r["l1_vertical_tag"] for r in out.values()).most_common()),
        "country_hist": dict(Counter(r["deliver_country_code"] for r in out.values()).most_common()),
    }
    meta_path = os.path.splitext(args.out)[0] + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.out} ({os.path.getsize(args.out)/1024/1024:.1f} MB)")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
