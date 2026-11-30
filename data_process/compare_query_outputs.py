#!/usr/bin/env python3
"""对比不同模型生成的 carousel query：结构指标、重叠度、分级一致性。

  python3 data_process/compare_query_outputs.py \
      --ref-json  .../carousel_query_gen_val1000.json \
      --new-json  .../carousel_query_gen_qwen122b_compare500.json \
      --ids-file  .../compare_ids_qwen_vs_api.json \
      --out-md    .../compare_qwen_vs_api.md

支持三方比较：deepseek（从 cache 目录按 id 读）、gemini（val1000 json）、qwen（new-json）。
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict

LEVELS = ["高相关", "中相关", "低相关", "不相关"]


def norm(q):
    q = str(q or "").strip().lower()
    q = re.sub(r"[^a-z0-9%$€£¥ ]+", " ", q)
    return " ".join(q.split())


def load_result(path):
    with open(path) as f:
        return json.load(f)


def load_scores(path):
    with open(path) as f:
        return json.load(f)


def from_cache(cache_dir, ids):
    out, scores = {}, {}
    for cid in ids:
        p = os.path.join(cache_dir, f"{cid}.json")
        if not os.path.exists(p):
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        out[cid] = d.get("result") or {}
        scores[cid] = d.get("scores") or {}
    return out, scores


def structure_stats(results, name):
    n = len(results)
    full = 0
    empty = 0
    lens = []
    uniq_total = 0
    dup_total = 0
    level_counts = Counter()
    for cid, r in results.items():
        ok = all(len(r.get(k) or []) == 5 for k in LEVELS)
        full += ok
        if not any((r.get(k) or []) for k in LEVELS):
            empty += 1
        qs = []
        for k in LEVELS:
            level_counts[k] += len(r.get(k) or [])
            qs.extend(r.get(k) or [])
        normed = [norm(q) for q in qs]
        uniq = set(normed)
        uniq_total += len(uniq)
        dup_total += len(normed) - len(uniq)
        lens.extend(len(q.split()) for q in qs if q)
    return {
        "name": name, "n": n, "full_rate": full / max(1, n), "empty": empty,
        "avg_queries": 20 * full / max(1, n),
        "dup_rate": dup_total / max(1, uniq_total),
        "avg_words": sum(lens) / max(1, len(lens)),
        "level_counts": dict(level_counts),
    }


def overlap(a, b, ids):
    """两个 provider 在每个等级上的 query 集合重叠（Jaccard）与完全相同的 query 比例。"""
    per_level = {}
    for lv in LEVELS:
        inter = union = 0
        for cid in ids:
            sa = {norm(q) for q in (a.get(cid, {}).get(lv) or [])}
            sb = {norm(q) for q in (b.get(cid, {}).get(lv) or [])}
            inter += len(sa & sb)
            union += len(sa | sb)
        per_level[lv] = inter / max(1, union)
    return per_level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-json", required=True, help="gemini 的 val1000 结果")
    ap.add_argument("--new-json", required=True, help="待比较模型的结果")
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--cache-dir", default="", help="deepseek 的 cache（可选）")
    ap.add_argument("--new-name", default="new")
    ap.add_argument("--ref-name", default="gemini")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    ids = [str(x) for x in json.load(open(args.ids_file))]
    gem = load_result(args.ref_json)
    new = load_result(args.new_json)
    common = [c for c in ids if c in new]
    print(f"ids={len(ids)} new={len(new)} common={len(common)}")

    providers = {args.ref_name: {c: gem[c] for c in common if c in gem}, args.new_name: new}
    if args.cache_dir:
        ds, _ = from_cache(args.cache_dir, common)
        providers["deepseek"] = ds

    stats = [structure_stats(r, k) for k, r in providers.items()]

    lines = ["# Query 生成模型对比\n"]
    lines.append("| 模型 | 样本数 | 5×4 完整率 | 平均 query 数 | 重复率 | 平均词数 |")
    lines.append("|---|---|---|---|---|---|")
    for s in stats:
        lines.append(f"| {s['name']} | {s['n']} | {s['full_rate']:.1%} | {s['avg_queries']:.1f} | "
                     f"{s['dup_rate']:.1%} | {s['avg_words']:.1f} |")

    pairs = [(args.ref_name, args.new_name)]
    if "deepseek" in providers:
        pairs.append(("deepseek", args.new_name))
        pairs.append((args.ref_name, "deepseek"))
    lines.append("\n## 等级内 query 重叠（Jaccard，越大越像）\n")
    lines.append("| 对比 | " + " | ".join(LEVELS) + " |")
    lines.append("|---|" + "---|" * len(LEVELS))
    for a, b in pairs:
        if a not in providers or b not in providers:
            continue
        ov = overlap(providers[a], providers[b], common)
        lines.append(f"| {a} vs {b} | " + " | ".join(f"{ov[lv]:.2f}" for lv in LEVELS) + " |")

    # 等级分布
    lines.append("\n## 分级数量分布\n")
    lines.append("| 模型 | " + " | ".join(LEVELS) + " |")
    lines.append("|---|" + "---|" * len(LEVELS))
    for s in stats:
        lines.append(f"| {s['name']} | " + " | ".join(str(s["level_counts"].get(lv, 0)) for lv in LEVELS) + " |")

    # 示例
    lines.append("\n## 同一 carousel 的生成示例\n")
    for cid in common[:3]:
        lines.append(f"\n### {cid}\n")
        for name in providers:
            r = providers[name].get(cid) or {}
            lines.append(f"- **{name}**")
            for lv in LEVELS:
                qs = (r.get(lv) or [])[:3]
                lines.append(f"  - {lv}: " + " / ".join(qs) if qs else f"  - {lv}: （空）")

    md = "\n".join(lines) + "\n"
    print(md)
    if args.out_md:
        with open(args.out_md, "w") as f:
            f.write(md)
        print(f"[saved] {args.out_md}")


if __name__ == "__main__":
    main()
