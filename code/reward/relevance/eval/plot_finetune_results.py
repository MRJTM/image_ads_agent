#!/usr/bin/env python3
"""Regenerate fine-tune figures locally from saved metrics/predictions.

Usage:
  python3 code/reward/relevance/eval/plot_finetune_results.py \
    --metrics-json <run>/metrics.json --predictions-csv <run>/predictions.csv \
    --out-dir <run>/plots
"""
import argparse
import csv
import json
import os

import numpy as np

from code.reward.relevance.trainer import relevance_rm_trainer as t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics-json", required=True)
    ap.add_argument("--predictions-csv", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--use-cv", action="store_true", default=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.metrics_json, encoding="utf-8") as f:
        m = json.load(f)
    cm_key = "confusion_matrix_cv" if args.use_cv and "confusion_matrix_cv" in m else "confusion_matrix"
    t.plot_confusion(np.array(m[cm_key]), os.path.join(args.out_dir, "confusion_matrix.png"))
    t.plot_pairwise(m["pairwise"]["matrix"], m["pairwise"]["counts"],
                    os.path.join(args.out_dir, "pairwise_consistency.png"))
    if args.predictions_csv:
        rows = []
        with open(args.predictions_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append({"gt_level": int(r["gt_level"]), "max_cos": float(r["max_cos"])})
        t.plot_scores(rows, os.path.join(args.out_dir, "score_by_level.png"))
    print("saved to", args.out_dir)


if __name__ == "__main__":
    main()
