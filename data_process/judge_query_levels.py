#!/usr/bin/env python3
"""用 gemini-3.6-flash 复核 query 的分级是否正确，输出准确率报告。

  python3 data_process/judge_query_levels.py \
      --results qwen=tmp/qwen_compare/qwen38_vs_deepseek100_v2.json,deepseek=tmp/qwen_compare/deepseek_ref100.json \
      --ids-file tmp/qwen_compare/ids_deepseek100.json \
      --out-md tmp/qwen_compare/judge_report.md
"""

import argparse
import json
import os
import re
import time
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_landing_pages as P  # noqa: E402
from gen_carousel_queries import build_evidence, load_images, load_json  # noqa: E402

LEVELS = ["高相关", "中相关", "低相关", "不相关"]
JUDGE_MODEL = "gemini-3.6-flash"
USE_IMAGES = True


def args_multimodal():
    return USE_IMAGES

JUDGE_PROMPT = """You are a strict auditor for an ad-relevance training set. Judge the TRUE relevance level of each search query against the ad evidence.

AD EVIDENCE (JSON):
{evidence}

Level definitions:
- 高相关: the query has the SAME subject as the ad. Either it only names the subject, or every detail it adds is supported by the evidence.
- 中相关: the query has the SAME subject plus ONE detail that the evidence neither supports nor contradicts (plausible, could be true).
- 低相关: the query has the SAME subject plus a detail that is CONTRADICTED by the evidence (wrong location, size, number, material, color, feature, price, audience...).
- 不相关: the query targets a DIFFERENT product or service category.

Queries to judge (each line: id. query | claimed level):
{items}

Return ONLY a JSON array, one object per query, in the same order:
[{{"id":1,"label":"高相关","reason":"short reason"}}]
Use exactly these labels: 高相关, 中相关, 低相关, 不相关.
"""


def parse_array(text):
    s = (text or "").strip()
    i = s.find("[")
    if i >= 0:
        try:
            return json.loads(s[i:], strict=False)
        except Exception:
            pass
    try:
        return P.parse_json_text(s, "array")
    except Exception:
        objs = re.findall(r"\{[^{}]*\}", s)
        out = [json.loads(o, strict=False) for o in objs]
        if out:
            return out
        raise


def _align(arr, n):
    """优先按 id 对齐；数量一致时按顺序对齐。"""
    labels = [None] * n
    for x in arr:
        try:
            i = int(x.get("id"))
        except (TypeError, ValueError):
            continue
        if 1 <= i <= n and labels[i - 1] is None:
            labels[i - 1] = x
    if all(x is not None for x in labels):
        return labels
    if len(arr) == n:
        return arr
    return None


def _call_judge(car, parsed, items):
    evidence = build_evidence(car, parsed)
    lines = [f"{i}. {q} | claimed: {lv}" for i, (q, lv) in enumerate(items, 1)]
    prompt = JUDGE_PROMPT.format(evidence=json.dumps(evidence, ensure_ascii=False),
                                 items="\n".join(lines))
    if args_multimodal():
        imgs = load_images(car)
        if imgs:
            content = [{"type": "text", "text": prompt + "\n\nThe ad's carousel images are attached below; use them as primary visual evidence."}]
            content += [{"type": "image_url", "image_url": {"url": src}} for src in imgs]
        else:
            content = prompt
    else:
        content = prompt
    last = None
    for _ in range(3):
        try:
            text, _, _ = P.chat(JUDGE_MODEL, [{"role": "user", "content": content}],
                                max_tokens=4000, temperature=0.0)
            arr = parse_array(text)
            aligned = _align(arr, len(items))
            if aligned:
                return aligned
            last = "align_failed"
        except Exception as e:
            last = e
        time.sleep(2)
    raise RuntimeError(f"judge failed: {last}")


def judge_one(car, parsed, items, depth=0):
    """整批判；失败就拆半重判（评委偶尔只返回部分条目）。"""
    try:
        recs = _call_judge(car, parsed, items)
        return [(q, lv, (r or {}).get("label") or "PARSE_FAIL", (r or {}).get("reason", ""))
                for (q, lv), r in zip(items, recs)]
    except Exception:
        if len(items) >= 8 and depth < 2:
            mid = len(items) // 2
            return (judge_one(car, parsed, items[:mid], depth + 1) +
                    judge_one(car, parsed, items[mid:], depth + 1))
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="name=json,name=json")
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--carousels-json", default="data/carousel_reward/20261001_20261030_feed/carousel_info/carousels.json")
    ap.add_argument("--url-parse-json", default="data/carousel_reward/20261001_20261030_feed/url_parse/url_parse_res.json")
    ap.add_argument("--cache-dir", default="", help="按 (模型, carousel) 缓存评审结果，重跑时复用")
    ap.add_argument("--text-only", action="store_true", help="不给评委看图片(默认给图)")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()
    global USE_IMAGES
    USE_IMAGES = not args.text_only

    results = {}
    for part in args.results.split(","):
        name, path = part.split("=", 1)
        results[name] = json.load(open(path))
    ids = [str(x) for x in json.load(open(args.ids_file))]
    cars = load_json(args.carousels_json)
    urlp = load_json(args.url_parse_json)
    um = urlp.get("url_map") or {}
    rm = urlp.get("results") or {}

    report = {}
    for name, res in results.items():
        conf = defaultdict(Counter)   # claimed -> judged
        rows = []
        n = 0
        for cid in ids:
            if cid not in res or cid not in cars:
                continue
            car = cars[cid]
            key = um.get(car.get("external_url") or "")
            parsed = rm.get(key) if key else None
            items = []
            for lv in LEVELS:
                for q in (res[cid].get(lv) or []):
                    items.append((q, lv))
            if not items:
                continue
            cpath = os.path.join(args.cache_dir, name, f"{cid}.json") if args.cache_dir else ""
            judged = None
            if cpath and os.path.exists(cpath):
                try:
                    judged = [(x[0], x[1], x[2], x[3]) for x in json.load(open(cpath))]
                except Exception:
                    judged = None
            if judged is None:
                try:
                    judged = judge_one(car, parsed, items)
                except Exception as e:
                    print(f"[judge] {name} {cid} failed: {type(e).__name__}: {e}")
                    continue
                if cpath:
                    os.makedirs(os.path.dirname(cpath), exist_ok=True)
                    json.dump(judged, open(cpath, "w"), ensure_ascii=False)
            n += 1
            for q, claimed, label, reason in judged:
                conf[claimed][label] += 1
                if label != claimed:
                    rows.append((cid, q, claimed, label, reason))
        report[name] = {"conf": conf, "errors": rows, "n": n}
        print(f"[judge] {name}: {n} carousels")

    lines = ["# Query 分级准确率报告\n", f"评审模型：`{JUDGE_MODEL}`，评判标准见脚本 JUDGE_PROMPT。\n"]
    for name, r in report.items():
        conf = r["conf"]
        total = sum(sum(c.values()) for c in conf.values())
        correct = sum(conf[lv][lv] for lv in LEVELS)
        lines.append(f"\n## {name}\n")
        lines.append(f"- 评审 carousel 数：{r['n']}")
        lines.append(f"- 总体准确率：**{correct/max(1,total):.1%}**（{correct}/{total}）\n")
        lines.append("| 生成档位 | 条数 | 判对 | 准确率 | 被判成 高/中/低/不 |")
        lines.append("|---|---|---|---|---|")
        for lv in LEVELS:
            c = conf[lv]
            t = sum(c.values())
            k = c[lv]
            dist = " / ".join(str(c.get(x, 0)) for x in LEVELS)
            lines.append(f"| {lv} | {t} | {k} | {k/max(1,t):.1%} | {dist} |")
        lines.append("\n### 错误样例（最多 12 条）\n")
        for cid, q, claimed, label, reason in r["errors"][:12]:
            lines.append(f"- `{cid}` **{q}**：判 {claimed} → 实为 {label}（{reason}）")
        lines.append("")
    md = "\n".join(lines) + "\n"
    print(md)
    if args.out_md:
        open(args.out_md, "w").write(md)
        print(f"[saved] {args.out_md}")


if __name__ == "__main__":
    main()
