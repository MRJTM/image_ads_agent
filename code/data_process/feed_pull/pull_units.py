#!/usr/bin/env python3
"""Pull feed unit rows from ad_creative_ai.creative_q2c_reward_model_label_d3_v2 (SG Hive) via spark-sql.

One output row = one table row (campaign, aweme_item_id, creative, ... , date partition) with all columns,
written as JSON lines to <out_dir>/raw_units/units_<date>.jsonl (one file per date partition; resume-safe:
a date is skipped when its .done marker exists).

Filters (pushed down in SQL):  ad_type = 'feed'  AND  date in window  AND  show_d3 >= --min-show
  AND deliver_country_code NOT IN EU27+EEA (EXCLUDED_COUNTRIES; null country kept)
  (the existing 20261001_20261030 pairs all have show >= 1000; we pull >= 50 so ctr20-style show>=50 rules
   remain possible, and apply 1000 in build_pairs.py)

Modes:
  --probe   per-day counts only (rows, awemes, campaigns, rows with show_d3>=50/1000, duplicate unit keys)
  default   pull rows

Usage:
  python3 code/data_process/feed_pull/pull_units.py --out-dir tmp/benchmark/carousel_reward/20261101_20261101_feed_pilot \
      --start 20261101 --end 20261101
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TABLE = "ad_creative_ai.creative_q2c_reward_model_label_d3_v2"
SPARKSQL = os.path.join(HERE, "sparksql.sh")
LOG_DIR = os.path.join(REPO, "tmp/logs/feed_pull")

STR_COLS = ["query", "advertiser_name", "advertiser_brand_name", "deliver_country_code", "adgroup_text_language",
            "l1_vertical_tag", "l2_vertical_tag", "l3_vertical_tag", "l4_vertical_tag", "title", "external_url",
            "creative_create_date", "date", "ad_type"]
ID_COLS = ["advertiser_id", "is_smb_advertiser", "adgroup_optimize_goal", "campaign_id", "creative_id",
           "inventory_type", "aweme_item_id"]
NUM_COLS = [f"{m}_d{k}" for m in ("cost", "show", "click", "convert") for k in range(4)]
# Owner decision 2026-12-01: query declared as ROW (non-EU) region data -> exclude EU27 + EEA delivery countries.
EXCLUDED_COUNTRIES = ["AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV",
                      "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE", "IS", "LI", "NO"]
COUNTRY_FILTER = ("coalesce(deliver_country_code, '') NOT IN ("
                  + ",".join(f"'{c}'" for c in EXCLUDED_COUNTRIES) + ")")


def days(start, end):
    d0 = dt.datetime.strptime(start, "%Y%m%d")
    d1 = dt.datetime.strptime(end, "%Y%m%d")
    out = []
    while d0 <= d1:
        out.append(d0.strftime("%Y%m%d"))
        d0 += dt.timedelta(days=1)
    return out


def run_sql(sql, tag):
    os.makedirs(LOG_DIR, exist_ok=True)
    sql_path = os.path.join(LOG_DIR, f"{tag}.sql")
    out_path = os.path.join(LOG_DIR, f"{tag}.out")
    with open(sql_path, "w") as f:
        f.write(sql)
    t0 = time.time()
    rc = subprocess.call(["bash", SPARKSQL, sql_path, out_path])
    secs = time.time() - t0
    err = open(out_path + ".stderr", errors="replace").read()
    if rc != 0:
        denied = [l for l in err.splitlines() if "denied" in l.lower() or "privilege" in l.lower()]
        raise RuntimeError(f"spark-sql rc={rc} ({secs:.0f}s) {tag}: " + (denied[0][:400] if denied else "see " + out_path + ".stderr"))
    return open(out_path, encoding="utf-8", errors="replace").read().split("\n"), secs


def where(dates, min_show):
    ds = ",".join(f"'{d}'" for d in dates)
    return f"ad_type = 'feed' AND date IN ({ds}) AND show_d3 >= {min_show} AND {COUNTRY_FILTER}"


def probe(dates, tag):
    sql = (f"SELECT date, count(*), count(DISTINCT aweme_item_id), count(DISTINCT campaign_id), "
           f"sum(if(show_d3>=50,1,0)), sum(if(show_d3>=1000,1,0)), "
           f"count(*) - count(DISTINCT campaign_id, aweme_item_id) "
           f"FROM {TABLE} WHERE ad_type='feed' AND date IN ({','.join(repr(d) for d in dates)}) AND {COUNTRY_FILTER} "
           f"GROUP BY date ORDER BY date")
    lines, secs = run_sql(sql, tag)
    rows = [l.split("\t") for l in lines if l[:8].isdigit() and "\t" in l]
    print("date\trows\tawemes\tcampaigns\trows_show50\trows_show1000\tdup_unit_rows")
    for r in rows:
        print("\t".join(r))
    print(f"[probe] {len(rows)} days in {secs:.0f}s", flush=True)
    return rows


def du_bytes(path):
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


def check_disk(out_dir, raw_dir, n_total_dates, max_proj_gb, factor):
    """Projected total = raw bytes per pulled date * all dates * factor (downstream pairs/urls/labels)."""
    done = [f for f in os.listdir(raw_dir) if f.endswith(".done")]
    raw = du_bytes(raw_dir)
    proj = raw / max(1, len(done)) * n_total_dates * factor / 1e9
    used = du_bytes(out_dir) / 1e9
    print(f"[disk] dir={used:.2f}GB raw={raw / 1e9:.2f}GB over {len(done)} dates -> projected total "
          f"{proj:.1f}GB (factor {factor}) limit {max_proj_gb}GB", flush=True)
    if proj > max_proj_gb:
        raise SystemExit(f"STOP: projected disk {proj:.1f}GB > {max_proj_gb}GB")


def pull(dates, out_dir, min_show, chunk, max_proj_gb=40.0, proj_factor=3.0, n_total_dates=None):
    raw_dir = os.path.join(out_dir, "raw_units")
    os.makedirs(raw_dir, exist_ok=True)
    todo = [d for d in dates if not os.path.exists(os.path.join(raw_dir, f"units_{d}.done"))]
    print(f"[pull] {len(dates)} dates, todo {len(todo)}", flush=True)
    fields = ", ".join(
        [f"'{c}', `{c}`" for c in STR_COLS]
        + [f"'{c}', cast(`{c}` as string)" for c in ID_COLS]
        + [f"'{c}', `{c}`" for c in NUM_COLS])
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        sql = f"SELECT to_json(named_struct({fields})) FROM {TABLE} WHERE {where(part, min_show)}"
        for attempt in range(4):
            try:
                lines, secs = run_sql(sql, f"pull_{part[0]}_{part[-1]}")
                break
            except RuntimeError as e:
                # transient metastore/HDFS errors (e.g. set_token out of sequence) -> retry; permission denials -> stop
                if "denied" in str(e).lower() or "token unavailable" in str(e).lower() or attempt == 3:
                    raise
                print(f"[pull] retry {attempt + 1} after: {str(e)[:200]}", flush=True)
                time.sleep(60 * (attempt + 1))
        by_date = {d: [] for d in part}
        bad = 0
        for l in lines:
            if not l.startswith("{"):
                continue
            try:
                r = json.loads(l)
            except ValueError:
                bad += 1
                continue
            by_date.setdefault(r.get("date"), []).append(l)
        for d in part:
            path = os.path.join(raw_dir, f"units_{d}.jsonl")
            with open(path + ".tmp", "w") as f:
                f.write("\n".join(by_date.get(d, [])) + ("\n" if by_date.get(d) else ""))
            os.replace(path + ".tmp", path)
            with open(os.path.join(raw_dir, f"units_{d}.done"), "w") as f:
                json.dump({"rows": len(by_date.get(d, [])), "min_show": min_show, "secs": round(secs, 1),
                           "pulled_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        print(f"[pull] {part[0]}..{part[-1]}: " + ", ".join(f"{d}={len(by_date.get(d, []))}" for d in part)
              + f" bad_json={bad} {secs:.0f}s", flush=True)
        del lines, by_date
        check_disk(out_dir, raw_dir, n_total_dates or len(dates), max_proj_gb, proj_factor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--exclude-start", default="", help="skip dates in [exclude-start, exclude-end]")
    ap.add_argument("--exclude-end", default="")
    ap.add_argument("--min-show", type=int, default=50)
    ap.add_argument("--chunk-days", type=int, default=7)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--partitions-file", default="", help="'show partitions' output; keep only dates with ad_type=feed "
                    "(missing partitions make the bytelake/hudi reader fail with 'table not exits')")
    ap.add_argument("--max-proj-gb", type=float, default=40.0, help="stop when projected total disk exceeds this")
    ap.add_argument("--proj-factor", type=float, default=3.0, help="total/raw size ratio used for the projection")
    ap.add_argument("--n-total-dates", type=int, default=0, help="dates of the whole window (when split over processes)")
    a = ap.parse_args()
    ds = days(a.start, a.end)
    if a.exclude_start:
        ds = [d for d in ds if not (a.exclude_start <= d <= a.exclude_end)]
    if a.partitions_file:
        have = {l.split("/")[0].split("=")[1] for l in open(a.partitions_file) if "ad_type=feed" in l}
        miss = [d for d in ds if d not in have]
        if miss:
            print(f"[pull] skip {len(miss)} dates without feed partition: {miss}", flush=True)
        ds = [d for d in ds if d in have]
    if a.probe:
        probe(ds, f"probe_{ds[0]}_{ds[-1]}")
    else:
        pull(ds, os.path.join(REPO, a.out_dir) if not os.path.isabs(a.out_dir) else a.out_dir, a.min_show, a.chunk_days,
             a.max_proj_gb, a.proj_factor, a.n_total_dates or None)


if __name__ == "__main__":
    sys.exit(main())
