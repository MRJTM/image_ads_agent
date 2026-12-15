#!/usr/bin/env python3
"""Paired carousel bootstrap: candidate fine-tune vs baseline on the val set.

Reads two predictions.csv files (same val queries), aligns by
(carousel_id, query), and reports delta in within-carousel pairwise accuracy
and 4-class accuracy, with 95% CI and P(delta <= 0).

Usage:
  python3 code/reward/relevance/eval/bootstrap_compare.py \
    --baseline-csv runs/lora_default/baseline_predictions.csv \
    --candidate-csv runs/best_full/predictions.csv \
    --out-json runs/summary/bootstrap_best.json
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np


def read_csv(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[(r["carousel_id"], r["query"])] = {
                "gt": int(r["gt_level"]),
                "cos": float(r["max_cos"]),
                "pred": int(r["pred_level"]),
            }
    return out


def pair_wins(qs, score_index):
    """Number of correctly ordered cross-level query pairs (ties=0.5)."""
    wins = 0.0
    total = 0
    for i in range(len(qs)):
        gi = qs[i][0]
        for j in range(i):
            gj = qs[j][0]
            if gi == gj:
                continue
            hi, lo = (i, j) if gi > gj else (j, i)
            shi, slo = qs[hi][score_index], qs[lo][score_index]
            total += 1
            if shi > slo:
                wins += 1.0
            elif shi == slo:
                wins += 0.5
    return wins, total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-csv", required=True)
    ap.add_argument("--candidate-csv", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = read_csv(args.baseline_csv)
    cand = read_csv(args.candidate_csv)
    by_car = defaultdict(list)
    for (cid, q), b in base.items():
        c = cand.get((cid, q))
        if c is None or c["gt"] != b["gt"]:
            continue
        by_car[cid].append((b["gt"], b["cos"], b["pred"], c["cos"], c["pred"]))
    cids = sorted(by_car)
    if not cids:
        raise SystemExit("no overlapping rows")

    stats = {}
    for cid in cids:
        qs = by_car[cid]
        bw, pt = pair_wins(qs, 1)
        cw, _ = pair_wins(qs, 3)
        stats[cid] = {
            "base_wins": bw, "cand_wins": cw, "pair_total": pt,
            "base_correct": sum(1 for g, _, p, _, _ in qs if p == g),
            "cand_correct": sum(1 for g, _, _, _, p in qs if p == g),
            "n": len(qs),
        }

    def pool(ids):
        bw = sum(stats[c]["base_wins"] for c in ids)
        cw = sum(stats[c]["cand_wins"] for c in ids)
        pt = sum(stats[c]["pair_total"] for c in ids)
        bc = sum(stats[c]["base_correct"] for c in ids)
        cc = sum(stats[c]["cand_correct"] for c in ids)
        n = sum(stats[c]["n"] for c in ids)
        return (bw / pt if pt else 0.0, cw / pt if pt else 0.0,
                bc / n if n else 0.0, cc / n if n else 0.0)

    base_pair, cand_pair, base_acc, cand_acc = pool(cids)
    rng = np.random.RandomState(args.seed)
    dp, da = [], []
    for _ in range(args.n_boot):
        ids = rng.choice(cids, size=len(cids), replace=True)
        bp, cp, ba, ca = pool(ids)
        dp.append(cp - bp)
        da.append(ca - ba)

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    res = {
        "n_carousels": len(cids),
        "n_pairs": int(sum(stats[c]["pair_total"] for c in cids)),
        "baseline_pairwise": float(base_pair), "candidate_pairwise": float(cand_pair),
        "delta_pairwise": float(cand_pair - base_pair),
        "delta_pairwise_95ci": ci(dp),
        "p_delta_pairwise_le0": float(np.mean(np.array(dp) <= 0)),
        "baseline_accuracy": float(base_acc), "candidate_accuracy": float(cand_acc),
        "delta_accuracy": float(cand_acc - base_acc),
        "delta_accuracy_95ci": ci(da),
        "p_delta_accuracy_le0": float(np.mean(np.array(da) <= 0)),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
