#!/usr/bin/env python3
"""CTR RM v3.1: merge several feed windows into one training data dir with JOINT folds and labels.

Inputs (in priority order; a raw pair row present in two windows is kept from the first):
  --windows   data dirs with feed_pairs_all_v2_with_img_url.csv, plan_pairs/pairs_ctr20.csv, carousel_info/
  --feat-dirs matching dirs holding embedding/{vision,text}_emb_l14.npz and ocr/ (default = the window itself;
              the EU/EEA-filtered old copy uses ../20261001_20261030_feed, see its README)
  --carousel-info-dirs matching dirs holding carousel_info/ (default = window, then its feat dir)
Output (--out): the same file names as a single window, so ctr_rm_v3.py / eval_v3.py run unchanged with
CTR_V3_FEED=<out>:
  feed_pairs_all_v2_with_img_url.csv, plan_pairs/pairs_ctr20.csv, carousel_info/carousel_image_urls.json(+.uris.json),
  embedding/{vision,text}_emb_l14.npz, ocr/{ocr_lines.jsonl, ocr_image_stats.npz, ocr_emb_l14.npz},
  then code/data_process/feed_pull/make_labels_folds.py --vision-npz (feature gate) --split S
  -> labels_v2_pairs.csv, labels_v2_units.csv, cv_folds_v2.json (union-find over campaign/aweme/advertiser/URI/title
  ACROSS windows, so a campaign never straddles folds), plus build_meta.json and README.md.
--split: OOT cut (yyyymmdd); default = make_labels_folds default (last date − 13 days).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def rel(p):
    """repo-relative path without resolving symlinks (tmp/benchmark/ is a symlink on this machine)."""
    try:
        return str(Path(os.path.abspath(p)).relative_to(REPO))
    except ValueError:
        return str(p)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def concat_csv(srcs, dst, key_fn):
    seen, n_in, n_out, header = set(), 0, 0, None
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as fo:
        w = None
        for s in srcs:
            with open(s, encoding="utf-8-sig", newline="") as fi:
                rd = csv.DictReader(fi)
                if header is None:
                    header = rd.fieldnames
                    w = csv.DictWriter(fo, fieldnames=header, extrasaction="ignore")
                    w.writeheader()
                missing = set(header) - set(rd.fieldnames)
                if missing:
                    raise ValueError(f"{s}: missing columns {sorted(missing)}")
                for r in rd:
                    n_in += 1
                    k = key_fn(r)
                    if k in seen:
                        continue
                    seen.add(k)
                    w.writerow(r)
                    n_out += 1
    return {"rows_in": n_in, "rows_out": n_out}


def merge_npz(srcs, dst):
    out = {}
    for s in srcs:
        if not Path(s).is_file():
            continue
        with np.load(s, allow_pickle=False) as z:
            for k in z.files:
                if k not in out:
                    out[k] = z[k]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **out)
    return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--feat-dirs", default="")
    ap.add_argument("--carousel-info-dirs", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", type=int, default=0)
    a = ap.parse_args()
    W = [Path(os.path.abspath(x)) for x in a.windows.split(",")]
    F = [Path(os.path.abspath(x)) for x in a.feat_dirs.split(",")] if a.feat_dirs else W
    CI = [Path(os.path.abspath(x)) for x in a.carousel_info_dirs.split(",")] if a.carousel_info_dirs else \
        [w if (w / "carousel_info/carousel_image_urls.json").is_file() else f for w, f in zip(W, F)]
    O = Path(os.path.abspath(a.out))
    O.mkdir(parents=True, exist_ok=True)
    meta = {"windows": [rel(w) for w in W], "feat_dirs": [rel(f) for f in F],
            "carousel_info_dirs": [rel(c) for c in CI], "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    pk = lambda r: (r["campaign_id"], r["aweme_a"].strip(), r["aweme_b"].strip(), r["date_a"], r["date_b"])  # noqa: E731
    meta["raw_pairs"] = concat_csv([w / "feed_pairs_all_v2_with_img_url.csv" for w in W],
                                   O / "feed_pairs_all_v2_with_img_url.csv", pk)
    meta["ctr20_pairs"] = concat_csv([w / "plan_pairs/pairs_ctr20.csv" for w in W], O / "plan_pairs/pairs_ctr20.csv", pk)
    log("csv", meta["raw_pairs"], meta["ctr20_pairs"])
    (O / "carousel_info").mkdir(exist_ok=True)
    for name in ("carousel_image_urls.json", "carousel_image_urls.json.uris.json"):
        m = {}
        for c in CI:
            p = c / "carousel_info" / name
            if p.is_file():
                for k, v in json.load(open(p)).items():
                    m.setdefault(k, v)
        json.dump(m, open(O / "carousel_info" / name, "w"))
        meta[f"n_{name}"] = len(m)
    for relp in ("embedding/vision_emb_l14.npz", "embedding/text_emb_l14.npz", "ocr/ocr_image_stats.npz",
                 "ocr/ocr_emb_l14.npz"):
        meta[f"n_{relp}"] = merge_npz([f / relp for f in F], O / relp)
    seen, n = set(), 0
    with open(O / "ocr/ocr_lines.jsonl", "w") as fo:
        for f in F:
            p = f / "ocr/ocr_lines.jsonl"
            if not p.is_file():
                continue
            for line in open(p):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                k = (str(r["aweme"]), int(r["idx"]))
                if k in seen:
                    continue
                seen.add(k); n += 1
                fo.write(line if line.endswith("\n") else line + "\n")
    meta["n_ocr_images"] = n
    log("features", {k: v for k, v in meta.items() if k.startswith("n_")})
    cmd = [sys.executable, str(REPO / "code/data_process/feed_pull/make_labels_folds.py"), "--data-dir", str(O),
           "--vision-npz", str(O / "embedding/vision_emb_l14.npz")]
    if a.split:
        cmd += ["--split", str(a.split)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(O / "make_labels_folds.log", "w").write(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"make_labels_folds failed: see {O / 'make_labels_folds.log'}")
    units = list(csv.DictReader(open(O / "labels_v2_units.csv")))
    pers = {}
    for u in units:
        pers[u["period"]] = pers.get(u["period"], 0) + 1
    late = [int(u["date"]) for u in units if u["period"] == "L"]
    meta.update(n_units=len(units), units_by_period=pers, split=min(late) if late else None,
                n_label_pairs=sum(1 for _ in open(O / "labels_v2_pairs.csv")) - 1,
                finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(meta, open(O / "build_meta.json", "w"), indent=1)
    open(O / "README.md", "w").write(
        f"# {O.name}: merged feed windows for CTR RM v3.1\n\n"
        f"Built by `code/reward/ctr_v3/build_v31_data.py` at {meta['finished_at']} (Beijing time per worker clock).\n\n"
        f"- windows (priority order): {', '.join(meta['windows'])}\n- feature dirs: {', '.join(meta['feat_dirs'])}\n"
        f"- folds/labels: `code/data_process/feed_pull/make_labels_folds.py --vision-npz` on the merged files "
        f"(joint union-find folds; OOT period L = dates >= {meta['split']})\n"
        f"- counts: see `build_meta.json`\n")
    log("BUILD_DONE", json.dumps({k: meta[k] for k in ("n_units", "units_by_period", "split", "n_label_pairs")}))


if __name__ == "__main__":
    main()
