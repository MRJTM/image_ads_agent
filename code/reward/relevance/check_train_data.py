#!/usr/bin/env python3
"""Validate the generated relevance train set before launching fine-tuning.

Checks carousel/query counts, label/score consistency, image cache coverage,
and URL-disjoint train/val separation.  Prints a JSON summary.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

LEVELS = ["不相关", "低相关", "中相关", "高相关"]
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))), "tmp/benchmark/carousel_reward/20261001_20261030_feed")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-json", default=os.path.join(BASE, "carousel_query/carousel_query_gen_train.json"))
    ap.add_argument("--train-scores", default=os.path.join(BASE, "carousel_query/carousel_query_gen_train_scores.json"))
    ap.add_argument("--val-json", default=os.path.join(BASE, "carousel_query/carousel_query_gen_res.json"))
    ap.add_argument("--val-scores", default=os.path.join(BASE, "carousel_query/carousel_query_gen_scores.json"))
    ap.add_argument("--ids-file", default=os.path.join(BASE, "carousel_query/carousel_query_train_ids_url_disjoint.json"))
    ap.add_argument("--image-dir", default=os.path.join(os.path.dirname(BASE), "../../tmp/cache/data/images"))
    args = ap.parse_args()

    train = load(args.train_json)
    scores = load(args.train_scores)
    val = load(args.val_json)
    val_scores = load(args.val_scores)
    ids = set(load(args.ids_file)) if os.path.exists(args.ids_file) else set()

    label_count = Counter()
    per_car = []
    missing_meta = 0
    label_mismatch = 0
    score_by_label = defaultdict(list)
    dup_queries = 0
    empty = 0
    for cid, buckets in train.items():
        n = 0
        seen = set()
        car_label = Counter()
        for level, qs in buckets.items():
            if level not in LEVELS:
                continue
            for q in qs:
                q = str(q).strip()
                if not q:
                    empty += 1
                    continue
                n += 1
                label_count[level] += 1
                car_label[level] += 1
                if q in seen:
                    dup_queries += 1
                seen.add(q)
                meta = scores.get(cid, {}).get(q)
                if meta is None:
                    missing_meta += 1
                else:
                    score_by_label[level].append(float(meta.get("score", 0.0)))
                    if meta.get("label") != level:
                        label_mismatch += 1
        per_car.append((cid, n, tuple(car_label.get(l, 0) for l in LEVELS)))

    ns = np.array([x[1] for x in per_car])
    full20 = sum(1 for x in per_car if x[1] == 20)
    img_root = os.path.abspath(args.image_dir)
    img_dirs = set(os.listdir(img_root)) if os.path.isdir(img_root) else set()
    train_ids = set(train)
    url_ids = ids or train_ids
    val_ids = set(val)

    score_stats = {}
    for level, arr in score_by_label.items():
        a = np.array(arr)
        score_stats[level] = {
            "n": int(a.size), "min": float(a.min()), "p10": float(np.percentile(a, 10)),
            "mean": float(a.mean()), "p90": float(np.percentile(a, 90)), "max": float(a.max()),
        }

    print(json.dumps({
        "train_carousels": len(train),
        "train_queries": int(ns.sum()),
        "queries_per_carousel": {
            "min": int(ns.min()), "mean": float(ns.mean()), "max": int(ns.max()),
            "full_20": full20,
        },
        "label_counts": dict(label_count),
        "empty_queries": empty,
        "duplicate_queries_within_carousel": dup_queries,
        "missing_score_metadata": missing_meta,
        "label_mismatch": label_mismatch,
        "score_stats_by_label": score_stats,
        "train_ids_url_disjoint": len(ids),
        "train_url_disjoint_present": len(train_ids & url_ids),
        "image_dir_coverage": {
            "root": img_root, "train_with_dir": len(train_ids & img_dirs),
            "url_disjoint_with_dir": len(url_ids & img_dirs),
        },
        "val": {"carousels": len(val), "queries": sum(len(q) for b in val.values() for q in b.values())},
        "train_val_id_overlap": len(train_ids & val_ids),
        "url_disjoint_val_overlap": len(url_ids & val_ids),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
