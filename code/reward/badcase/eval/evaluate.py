#!/usr/bin/env python3
"""Compare Qwen / DeepSeek badcase results against Gemini as the judge.

Metrics per pair (pred vs gemini):
  * type Jaccard   = |intersection| / |union| (both empty -> 1.0)
  * score L1       = |score_pred - score_gemini|
  * precision/recall treating Gemini's types as reference
  * extreme / is_badcase agreement

Usage:
  python3 -m code.reward.badcase.eval.evaluate
  python3 -m code.reward.badcase.eval.evaluate --out-dir .../badcase_eval
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from code.reward.badcase.inference.rubric import normalize_types

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval"
)

PAIR_SPECS = [
    ("qwen", "gemini", "qwen_vs_gemini"),
    ("qwen27b", "gemini", "qwen27b_vs_gemini"),
    ("deepseek", "gemini", "deepseek_vs_gemini"),
    ("qwen", "deepseek", "qwen_vs_deepseek"),
    ("qwen27b", "qwen", "qwen27b_vs_qwen8b"),
]


SOURCES = {
    "qwen": ("qwen.json", "qwen.jsonl", "qwen1280/shard*/qwen.jsonl", "shard*/qwen.jsonl"),
    "qwen27b": ("qwen27b.json", "qwen27b.jsonl", "qwen27b_full.jsonl", "flux2_qwen27b.jsonl"),
    "deepseek": ("deepseek.jsonl", "deepseek.json"),
    "gemini": ("gemini.jsonl", "gemini.json"),
}


def load_backend(out_dir: Path, name: str) -> dict:
    """Merge every result file of one backend; later sources win per key.

    A sharded run writes "<run>/shard*/qwen.jsonl" and a plain run writes
    "<name>.json(l)", while a jsonl grows across retries -- so read all of them
    in oldest-to-newest order and let the newest record for a key survive.
    """
    items: dict[str, dict] = {}
    meta: dict = {}
    used: list[str] = []
    for pattern in SOURCES.get(name, (f"{name}.json", f"{name}.jsonl")):
        for p in sorted(out_dir.glob(pattern)):
            used.append(p.name)
            rows: list[dict] = []
            try:
                if p.suffix == ".json":
                    with open(p, encoding="utf-8") as f:
                        doc = json.load(f)
                    meta = doc.get("meta") or meta
                    rows = doc.get("items") or []
                else:
                    with open(p, encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                rows.append(json.loads(line))
                            except ValueError:
                                continue
            except (OSError, ValueError):
                continue
            for rec in rows:
                key = rec.get("key") or ""
                if not key:
                    cid = str(rec.get("carousel_id") or "")
                    gm = rec.get("gen_model") or ""
                    key = f"{cid}:{gm}" if cid and gm else ""
                if not key or not isinstance(rec.get("score"), (int, float)):
                    continue
                rec["key"] = key
                items[key] = rec
    if not meta:
        meta = {"source": ",".join(used)}
    meta = dict(meta, sources=used)
    return {"meta": meta, "items": list(items.values())}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def safe_div(a: float, b: float, empty: float = 1.0) -> float:
    return a / b if b else empty


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def f3(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def summarize_pair(
    pred_items: dict[str, dict],
    ref_items: dict[str, dict],
) -> dict:
    common = sorted(set(pred_items) & set(ref_items))
    rows = []
    for k in common:
        p, r = pred_items[k], ref_items[k]
        if p.get("score") is None or r.get("score") is None or p.get("error") or r.get("error"):
            continue
        pt = set(p.get("badcase_codes") or normalize_types(p.get("badcase_list") or []))
        rt = set(r.get("badcase_codes") or normalize_types(r.get("badcase_list") or []))
        rows.append({
            "key": k,
            "gen_model": p.get("gen_model"),
            "pt": pt,
            "rt": rt,
            "jac": jaccard(pt, rt),
            "l1": abs(float(p["score"]) - float(r["score"])),
            "pred_score": float(p["score"]),
            "ref_score": float(r["score"]),
            "p_ext": bool(p.get("extreme")),
            "r_ext": bool(r.get("extreme")),
            "p_bad": bool(pt),
            "r_bad": bool(rt),
        })

    def agg(rs: list[dict]) -> dict:
        n = len(rs)
        if not n:
            return {"n": 0}
        l1s = [x["l1"] for x in rs]
        jacs = [x["jac"] for x in rs]
        precs = [safe_div(len(x["pt"] & x["rt"]), len(x["pt"]), 1.0 if not x["pt"] and not x["rt"] else 0.0) for x in rs]
        recs = [safe_div(len(x["pt"] & x["rt"]), len(x["rt"]), 1.0 if not x["pt"] and not x["rt"] else 0.0) for x in rs]
        return {
            "n": n,
            "type_jaccard_mean": round(statistics.mean(jacs), 4),
            "type_jaccard_exact": round(sum(1 for x in jacs if x >= 0.999999) / n, 4),
            "score_l1_mean": round(statistics.mean(l1s), 4),
            "score_l1_median": round(statistics.median(l1s), 4),
            "score_l1_p90": round(sorted(l1s)[min(n - 1, int(0.9 * (n - 1)))], 4),
            "score_l1_max": round(max(l1s), 4),
            "score_rmse": round((sum(x * x for x in l1s) / n) ** 0.5, 4),
            "type_precision_mean": round(statistics.mean(precs), 4),
            "type_recall_mean": round(statistics.mean(recs), 4),
            "both_empty_rate": round(sum(1 for x in rs if not x["pt"] and not x["rt"]) / n, 4),
            "is_badcase_agreement": round(sum(1 for x in rs if x["p_bad"] == x["r_bad"]) / n, 4),
            "extreme_agreement": round(sum(1 for x in rs if x["p_ext"] == x["r_ext"]) / n, 4),
        }

    per_model: dict[str, dict] = {}
    for gm in sorted({x["gen_model"] for x in rows}):
        per_model[gm] = agg([x for x in rows if x["gen_model"] == gm])

    return {"overall": agg(rows), "per_gen_model": per_model}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    data = {
        name: load_backend(out_dir, name)
        for name in ("qwen", "qwen27b", "deepseek", "gemini")
    }
    items = {
        name: {it["key"]: it for it in d.get("items", []) if it.get("key")}
        for name, d in data.items()
    }
    # Map key -> gen_model; keys are "<carousel_id>:<gen_model>".
    for name, m in items.items():
        for k, it in m.items():
            it.setdefault("gen_model", k.split(":")[-1])

    pairs = {}
    for a, b, label in PAIR_SPECS:
        pairs[label] = summarize_pair(items[a], items[b])

    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backends": {
            name: {
                "meta": data[name].get("meta", {}),
                "n_items": len(items[name]),
            }
            for name in data
        },
        "pairs": pairs,
    }

    out = out_dir / "summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"wrote {out}\n")

    # Markdown table for the daily report / README.
    lines = [
        "| 对比（以 Gemini 为参照） | n | badcase 类型 Jaccard | 完全一致率 | score L1 均值 | L1 中位数 | L1 P90 | RMSE | 类型 precision | 类型 recall |",
        "|-|-|-|-|-|-|-|-|-|-|",
    ]
    for label in ("qwen_vs_gemini", "qwen27b_vs_gemini", "deepseek_vs_gemini", "qwen_vs_deepseek", "qwen27b_vs_qwen8b"):
        o = pairs[label]["overall"]
        if not o.get("n"):
            lines.append(f"| {label} | 0 | — | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {label} | {o['n']} | {f3(o['type_jaccard_mean'])} | {pct(o['type_jaccard_exact'])} | "
            f"{f3(o['score_l1_mean'])} | {f3(o['score_l1_median'])} | {f3(o['score_l1_p90'])} | "
            f"{f3(o['score_rmse'])} | {f3(o['type_precision_mean'])} | {f3(o['type_recall_mean'])} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)

    # Per-generation-model breakdown.
    print("Per generation model:")
    for label in ("qwen_vs_gemini", "qwen27b_vs_gemini", "deepseek_vs_gemini"):
        for gm, o in pairs[label]["per_gen_model"].items():
            if not o.get("n"):
                continue
            print(
                f"  {label:22s} {gm:26s} n={o['n']:3d} "
                f"jac={o['type_jaccard_mean']:.3f} l1={o['score_l1_mean']:.3f}"
            )


if __name__ == "__main__":
    main()
