#!/usr/bin/env python3
"""Summarize multi-image fusion runs on the 999-carousel val set.

For each run, report overall / 1-image / 2-image / 3+-image / multi-image
(>=2) 4-class accuracy and within-carousel pairwise accuracy, plus paired
carousel-bootstrap deltas vs a control run (default: max_l14).

Usage:
  python3 summarize_fusion.py --runs-dir <OUT> --control max_l14 \
      --out-json <OUT>/fusion_summary.json
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np


def read_csv(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append({
                "carousel_id": r["carousel_id"],
                "query": r["query"],
                "gt": int(r["gt_level"]),
                "cos": float(r["max_cos"]),
                "pred": int(r["pred_level"]),
                "n_images": int(r.get("n_images") or 1),
            })
    return rows


def pair_wins(qs, cos_index):
    wins = 0.0
    total = 0
    for i in range(len(qs)):
        gi = qs[i][0]
        for j in range(i):
            gj = qs[j][0]
            if gi == gj:
                continue
            hi, lo = (i, j) if gi > gj else (j, i)
            shi, slo = qs[hi][cos_index], qs[lo][cos_index]
            total += 1
            if shi > slo:
                wins += 1.0
            elif shi == slo:
                wins += 0.5
    return wins, total


def carousel_stats(control_rows, cand_rows):
    cmap = {(r["carousel_id"], r["query"]): r for r in control_rows}
    by = defaultdict(list)
    for r in cand_rows:
        c = cmap.get((r["carousel_id"], r["query"]))
        if c is None or c["gt"] != r["gt"]:
            continue
        by[r["carousel_id"]].append(
            (r["gt"], c["cos"], c["pred"], r["cos"], r["pred"], r["n_images"]))
    stats = {}
    for cid, qs in by.items():
        cw, pt = pair_wins(qs, 1)
        rw, _ = pair_wins(qs, 3)
        cc = sum(1 for q in qs if q[2] == q[0])
        rc = sum(1 for q in qs if q[4] == q[0])
        stats[cid] = {"n_images": qs[0][5], "cw": cw, "rw": rw, "pt": pt,
                      "cc": cc, "rc": rc, "n": len(qs)}
    return stats


def pool(stats, cids, subset):
    sel = [c for c in cids if subset(stats[c]["n_images"])]
    cw = sum(stats[c]["cw"] for c in sel)
    rw = sum(stats[c]["rw"] for c in sel)
    pt = sum(stats[c]["pt"] for c in sel)
    cc = sum(stats[c]["cc"] for c in sel)
    rc = sum(stats[c]["rc"] for c in sel)
    n = sum(stats[c]["n"] for c in sel)
    return {
        "n_carousels": len(sel), "n_queries": n, "n_pairs": pt,
        "ctrl_pairwise": cw / pt if pt else 0.0,
        "cand_pairwise": rw / pt if pt else 0.0,
        "ctrl_accuracy": cc / n if n else 0.0,
        "cand_accuracy": rc / n if n else 0.0,
    }


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def bootstrap(stats, cids, subset, n_boot, seed):
    base = pool(stats, cids, subset)
    rng = np.random.RandomState(seed)
    dp, da = [], []
    for _ in range(n_boot):
        ids = rng.choice(cids, size=len(cids), replace=True)
        p = pool(stats, ids, subset)
        dp.append(p["cand_pairwise"] - p["ctrl_pairwise"])
        da.append(p["cand_accuracy"] - p["ctrl_accuracy"])
    return {
        "delta_pairwise": base["cand_pairwise"] - base["ctrl_pairwise"],
        "delta_pairwise_95ci": ci(dp),
        "p_delta_pairwise_le0": float(np.mean(np.array(dp) <= 0)),
        "delta_accuracy": base["cand_accuracy"] - base["ctrl_accuracy"],
        "delta_accuracy_95ci": ci(da),
        "p_delta_accuracy_le0": float(np.mean(np.array(da) <= 0)),
    }


SUBSETS = {
    "all": lambda n: True,
    "single": lambda n: n == 1,
    "two": lambda n: n == 2,
    "three_plus": lambda n: n >= 3,
    "multi": lambda n: n >= 2,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--control", default="max_l14")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    control_path = os.path.join(args.runs_dir, args.control, "predictions.csv")
    control = read_csv(control_path)
    runs = [d for d in sorted(os.listdir(args.runs_dir))
            if not d.startswith("smoke_")
            and os.path.exists(os.path.join(args.runs_dir, d, "predictions.csv"))]
    out = {"control": args.control, "runs": {}, "vs_control": {}}

    for run in runs:
        cand = read_csv(os.path.join(args.runs_dir, run, "predictions.csv"))
        stats = carousel_stats(control, cand)
        cids = sorted(stats)
        row = {}
        for name, subset in SUBSETS.items():
            row[name] = pool(stats, cids, subset)
        mp = os.path.join(args.runs_dir, run, "metrics.json")
        if os.path.exists(mp):
            m = json.load(open(mp, encoding="utf-8"))
            bp = m.get("pairwise", {}).get("by_level_pair", {})
            row["gap1"] = m["pairwise"]["by_gap"]["1"]["accuracy"]
            row["mid_low"] = bp.get("中相关>低相关", {}).get("accuracy")
            row["high_mid"] = bp.get("高相关>中相关", {}).get("accuracy")
        out["runs"][run] = row
        if run == args.control:
            continue
        comp = {}
        for name in ("all", "single", "multi"):
            comp[name] = bootstrap(stats, cids, SUBSETS[name], args.n_boot, args.seed)
        out["vs_control"][run] = comp

    def f4(x):
        return f"{x:.4f}"

    print(f"control={args.control}  n_boot={args.n_boot}")
    print("run,overall_pair,overall_acc,multi_pair,multi_acc,single_pair,two_pair,three_plus_pair,gap1,mid_low,high_mid")
    for run, row in out["runs"].items():
        print(",".join([run,
                        f4(row["all"]["cand_pairwise"]), f4(row["all"]["cand_accuracy"]),
                        f4(row["multi"]["cand_pairwise"]), f4(row["multi"]["cand_accuracy"]),
                        f4(row["single"]["cand_pairwise"]), f4(row["two"]["cand_pairwise"]),
                        f4(row["three_plus"]["cand_pairwise"]),
                        f4(row.get("gap1") or 0.0), f4(row.get("mid_low") or 0.0),
                        f4(row.get("high_mid") or 0.0)]))
    print("\nvs control:")
    for run, comp in out["vs_control"].items():
        c = comp["multi"]
        a = comp["all"]
        print(f"{run}: multi dPair={c['delta_pairwise']*100:+.2f}pp "
              f"[{c['delta_pairwise_95ci'][0]*100:+.2f},{c['delta_pairwise_95ci'][1]*100:+.2f}] "
              f"dAcc={c['delta_accuracy']*100:+.2f}pp "
              f"[{c['delta_accuracy_95ci'][0]*100:+.2f},{c['delta_accuracy_95ci'][1]*100:+.2f}] | "
              f"all dPair={a['delta_pairwise']*100:+.2f}pp "
              f"[{a['delta_pairwise_95ci'][0]*100:+.2f},{a['delta_pairwise_95ci'][1]*100:+.2f}]")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
