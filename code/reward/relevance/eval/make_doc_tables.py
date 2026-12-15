#!/usr/bin/env python3
"""Build Feishu DocxXML tables for the relevance fine-tune report.

Usage:
  python3 code/reward/relevance/eval/make_doc_tables.py \
    --runs-dir <OUT> --baseline-run lora_default --best-run best_full \
    --out-xml /tmp/finetune_tables.xml
"""
import argparse
import json
import os
from collections import OrderedDict

LEVELS = ["不相关", "低相关", "中相关", "高相关"]
PAIR_COLS = [("高相关", "中相关"), ("高相关", "低相关"), ("高相关", "不相关"),
             ("中相关", "低相关"), ("中相关", "不相关"), ("低相关", "不相关")]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def row_values(m):
    pw = m.get("pairwise", {})
    by_gap = pw.get("by_gap", {})
    by_pair = pw.get("by_level_pair", {})
    return {
        "acc": m.get("accuracy_cv", m.get("accuracy")),
        "f1": m.get("macro_f1_cv", m.get("macro_f1")),
        "pair": pw.get("overall_accuracy"),
        "gap1": by_gap.get("1", {}).get("accuracy"),
        "gap2": by_gap.get("2", {}).get("accuracy"),
        "gap3": by_gap.get("3", {}).get("accuracy"),
        **{f"{a}>{b}": by_pair.get(f"{a}>{b}", {}).get("accuracy") for a, b in PAIR_COLS},
        "calib_pair": m.get("calib_pairwise"),
        "tau": m.get("tau"),
    }


def table(headers, rows, widths):
    cols = "".join(f'<col width="{w}"/>' for w in widths)
    th = "".join(f'<th background-color="rgba(245,246,247,0.9)" vertical-align="top"><p>{esc(h)}</p></th>'
                 for h in headers)
    body = []
    for r in rows:
        body.append("<tr>" + "".join(
            f'<td vertical-align="top"><p>{esc(v)}</p></td>' for v in r) + "</tr>")
    return (f"<table><colgroup>{cols}</colgroup><thead><tr>{th}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--baseline-run", default="lora_default")
    ap.add_argument("--best-run", default="best_full")
    ap.add_argument("--out-xml", default="/tmp/finetune_tables.xml")
    args = ap.parse_args()

    def m_of(run, metric="metrics.json"):
        p = os.path.join(args.runs_dir, run, metric)
        return load(p) if os.path.exists(p) else None

    base_b = m_of(args.baseline_run, "baseline_metrics.json")
    base = base_b or m_of(args.baseline_run)
    best = m_of(args.best_run)
    if base is None or best is None:
        raise SystemExit("missing baseline or best metrics")

    b, k = row_values(base), row_values(best)
    main_headers = ["模型", "4类 acc (OOF)", "macro F1 (OOF)", "pairwise",
                    "gap1", "gap2", "gap3", "中>低", "高>中", "calib pairwise"]
    main_rows = [
        ["baseline（冻结 CLIP）", f3(b["acc"]), f3(b["f1"]), f3(b["pair"]),
         f3(b["gap1"]), f3(b["gap2"]), f3(b["gap3"]), f3(b["中相关>低相关"]),
         f3(b["高相关>中相关"]), f3(b["calib_pair"])],
        [f"best（{args.best_run}）", f3(k["acc"]), f3(k["f1"]), f3(k["pair"]),
         f3(k["gap1"]), f3(k["gap2"]), f3(k["gap3"]), f3(k["中相关>低相关"]),
         f3(k["高相关>中相关"]), f3(k["calib_pair"])],
    ]
    main_tbl = table(main_headers, main_rows, [150, 100, 100, 90, 70, 70, 70, 80, 80, 100])

    grid_headers = ["run", "mode", "lr", "λ1", "λ2", "acc(OOF)", "pairwise",
                    "gap1", "中>低", "高>中", "calib pair"]
    grid_rows = []
    order = ["lora_reg", "lora_pair", "lora_list", "lora_default", "full_lr1e5", "full_lr2e5"]
    names = [n for n in order if os.path.isdir(os.path.join(args.runs_dir, n))]
    names += [n for n in sorted(os.listdir(args.runs_dir))
              if n not in names and n != args.best_run
              and os.path.isdir(os.path.join(args.runs_dir, n))]
    for name in names:
        m = m_of(name)
        if m is None:
            continue
        a = load(os.path.join(args.runs_dir, name, "args.json"))
        v = row_values(m)
        grid_rows.append([name, a.get("mode", "-"), f"{a.get('lr', 0):g}",
                          f"{a.get('lambda_pair', 0):g}", f"{a.get('lambda_list', 0):g}",
                          f3(v["acc"]), f3(v["pair"]), f3(v["gap1"]),
                          f3(v["中相关>低相关"]), f3(v["高相关>中相关"]), f3(v["calib_pair"])])
    grid_tbl = table(grid_headers, grid_rows, [100, 60, 60, 50, 50, 70, 70, 60, 60, 60, 70])

    per_headers = ["等级", "precision", "recall", "F1", "support"]
    per_rows = []
    for lev in LEVELS:
        x = best.get("per_class_cv", {}).get(lev) or best.get("per_class", {}).get(lev, {})
        per_rows.append([lev, f3(x.get("precision")), f3(x.get("recall")),
                         f3(x.get("f1")), str(x.get("support", "-"))])
    per_tbl = table(per_headers, per_rows, [100, 100, 100, 100, 100])

    xml = "\n".join([main_tbl, "", grid_tbl, "", per_tbl])
    with open(args.out_xml, "w", encoding="utf-8") as f:
        f.write(xml)
    print(xml)


if __name__ == "__main__":
    main()
