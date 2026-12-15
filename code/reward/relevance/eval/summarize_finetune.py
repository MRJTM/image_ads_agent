#!/usr/bin/env python3
"""Summarize CLIP fine-tune runs into a markdown/CSV table.

Usage:
  python3 code/reward/relevance/eval/summarize_finetune.py \
    --runs-dir tmp/output/_runtime_logs/relevance_ft_<RUN_ID>/runs \
    --out-dir  tmp/output/_runtime_logs/relevance_ft_<RUN_ID>/summary
"""
import argparse
import csv
import json
import os
from collections import OrderedDict

PAIRS = ["高相关>中相关", "高相关>低相关", "高相关>不相关",
         "中相关>低相关", "中相关>不相关", "低相关>不相关"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def row_from(run_dir, name, baseline=False):
    mp = os.path.join(run_dir, "baseline_metrics.json" if baseline else "metrics.json")
    ap = os.path.join(run_dir, "args.json")
    if not os.path.exists(mp):
        return None
    m = load(mp)
    a = load(ap) if os.path.exists(ap) else {}
    pw = m.get("pairwise", {})
    gaps = pw.get("by_gap", {})
    r = OrderedDict()
    r["run"] = name + (" (baseline)" if baseline else "")
    r["mode"] = a.get("mode", "-")
    r["lr"] = a.get("lr", "-")
    r["tau"] = m.get("tau", "-")
    r["lambda_pair"] = a.get("lambda_pair", "-")
    r["lambda_list"] = a.get("lambda_list", "-")
    r["max_train_groups"] = a.get("max_train_groups", "-")
    r["accuracy"] = m.get("accuracy", 0.0)
    r["accuracy_cv"] = m.get("accuracy_cv", 0.0)
    r["macro_f1"] = m.get("macro_f1", 0.0)
    r["macro_f1_cv"] = m.get("macro_f1_cv", 0.0)
    r["pairwise"] = pw.get("overall_accuracy", 0.0)
    r["calib_pairwise"] = m.get("calib_pairwise", 0.0)
    for g in ("1", "2", "3"):
        r[f"gap{g}"] = gaps.get(g, {}).get("accuracy", 0.0)
    for p in PAIRS:
        r[p] = pw.get("by_level_pair", {}).get(p, {}).get("accuracy", None)
    return r


def fmt(x, nd=4, col=""):
    if x is None:
        return "-"
    if isinstance(x, float):
        if col in ("lr", "lambda_pair", "lambda_list"):
            return f"{x:g}"
        return f"{x:.{nd}f}"
    return str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.runs_dir, "summary")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    baseline_row = None
    for name in sorted(os.listdir(args.runs_dir)):
        d = os.path.join(args.runs_dir, name)
        if not os.path.isdir(d):
            continue
        b = row_from(d, name, baseline=True)
        if b is not None:
            baseline_row = b
        r = row_from(d, name, baseline=False)
        if r is not None:
            rows.append(r)
    if baseline_row is not None:
        rows.insert(0, baseline_row)
    if not rows:
        raise SystemExit(f"no metrics.json under {args.runs_dir}")

    cols = list(rows[0].keys())
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})

    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r[c], col=c) for c in cols) + " |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)

    # best tuning run (exclude baseline and full-data 'best_full' if present)
    cands = [r for r in rows if "(baseline)" not in r["run"] and r["run"] != "best_full"]
    if cands:
        best = max(cands, key=lambda r: (r["pairwise"], r["accuracy"]))
        print(f"BEST_TUNING {best['run']} pairwise={best['pairwise']:.4f} "
              f"acc={best['accuracy']:.4f} acc_cv={best['accuracy_cv']:.4f}")
    if baseline_row:
        for r in rows:
            if "(baseline)" in r["run"]:
                continue
            print(f"DELTA {r['run']}: acc {r['accuracy']-baseline_row['accuracy']:+.4f}, "
                  f"acc_cv {r['accuracy_cv']-baseline_row['accuracy_cv']:+.4f}, "
                  f"pairwise {r['pairwise']-baseline_row['pairwise']:+.4f}")


if __name__ == "__main__":
    main()
