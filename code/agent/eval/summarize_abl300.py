#!/usr/bin/env python
"""Summarize offline G=16 holdout evals + training stability for imgctr abl300.

Lightweight JSON/JSONL analysis (CPU-only, fast).
Usage:
  python code/agent/eval/summarize_abl300.py --eval-dir <eval_dir> --out <summary_dir>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional


def mean(xs: List[Optional[float]]) -> Optional[float]:
    vs = [float(x) for x in xs if x is not None]
    return sum(vs) / len(vs) if vs else None


def median(xs: List[Optional[float]]) -> Optional[float]:
    vs = sorted(float(x) for x in xs if x is not None)
    if not vs:
        return None
    n = len(vs)
    return vs[n // 2] if n % 2 else 0.5 * (vs[n // 2 - 1] + vs[n // 2])


def r4(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 4)


def sign_p(pos: int, neg: int) -> Optional[float]:
    n = pos + neg
    if n == 0:
        return None
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def paired_t_p(deltas: List[float]) -> Optional[float]:
    """Two-sided paired t-test p-value (uses scipy if available, else normal/t approx)."""
    n = len(deltas)
    if n < 2:
        return None
    mu = sum(deltas) / n
    var = sum((x - mu) ** 2 for x in deltas) / (n - 1)
    if var <= 0:
        return 0.0 if abs(mu) > 1e-12 else 1.0
    t_stat = mu / math.sqrt(var / n)
    try:
        from scipy import stats  # type: ignore
        return float(stats.ttest_1samp(deltas, 0.0).pvalue)
    except Exception:  # noqa: BLE001
        # Cornish-Fisher / normal approx (very accurate for df=90)
        df = n - 1
        z = abs(t_stat) * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + (t_stat ** 2) / (2.0 * df))
        return float(math.erfc(z / math.sqrt(2.0)))


def boot_ci(deltas: List[float], B: int = 4000, seed: int = 0) -> Optional[List[float]]:
    if len(deltas) < 3:
        return None
    rnd = random.Random(seed)
    n = len(deltas)
    ms = sorted(sum(rnd.choice(deltas) for _ in range(n)) / n for _ in range(B))
    return [round(ms[int(0.025 * B)], 4), round(ms[int(0.975 * B)], 4)]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa: BLE001
                pass
    return rows


def dedup_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = {}
    for r in rows:
        seen[(str(r["case_id"]), int(r["g"]))] = r
    return list(seen.values())


def tag_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = dedup_rows(rows)
    n = len(rows)
    if n == 0:
        return {"n_samples": 0}
    st_counts = Counter(r.get("status") for r in rows)
    ok = [r for r in rows if r.get("status") == "ok"]
    parsed = [r for r in rows if r.get("parse_ok")]
    comp = [r for r in rows if r.get("complete")]
    rel_judged = [r for r in comp if r.get("rel_pass") is not None]
    n_parse = st_counts.get("parse_fail", 0)
    n_gate = st_counts.get("gate_fail", 0)
    n_render = (st_counts.get("render_fail", 0) + st_counts.get("render_partial", 0)
                + st_counts.get("render_error", 0))
    n_rel = st_counts.get("rel_fail", 0) + st_counts.get("rel_unjudged", 0)
    gate_reasons = Counter(r.get("gate_reason") for r in rows if r.get("status") == "gate_fail")

    # Per-case legit CTR (average of legit samples within each case)
    by_case_legit = defaultdict(list)
    by_case_abs = defaultdict(list)
    for r in rows:
        cid = str(r["case_id"])
        if r.get("raw_ctr_legit") is not None:
            by_case_legit[cid].append(float(r["raw_ctr_legit"]))
        if r.get("reward_abs") is not None:
            by_case_abs[cid].append(float(r["reward_abs"]))

    return {
        "n_samples": n,
        "n_cases_total": len(by_case_abs),
        "n_cases_with_legit": len(by_case_legit),
        "n_ok": len(ok),
        "raw_ctr_legit_sample_mean": r4(mean([r.get("raw_ctr_legit") for r in ok])),
        "raw_ctr_legit_case_mean": r4(mean([sum(v) / len(v) for v in by_case_legit.values()])),
        "val_reward_abs_mean": r4(mean([r.get("reward_abs") for r in rows])),
        "val_reward_abs_case_mean": r4(mean([sum(v) / len(v) for v in by_case_abs.values()])),
        "fail_rate_total": r4(1.0 - len(ok) / n),
        "fail_rate_parse": r4(n_parse / n),
        "fail_rate_gate": r4(n_gate / n),
        "fail_rate_render": r4(n_render / n),
        "fail_rate_rel": r4(n_rel / n),
        "top_gate_reasons": gate_reasons.most_common(5),
        "plan_cjk_mean": r4(mean([r.get("cjk_ratio") for r in parsed])),
        "plan_cjk_p50": r4(median([r.get("cjk_ratio") for r in parsed])),
        "plan_chars_mean": r4(mean([r.get("plan_chars") for r in parsed])),
        "tokens_mean": r4(mean([r.get("tokens") for r in rows])),
        "tokens_p95": r4(sorted([r.get("tokens") or 0 for r in rows])[int(0.95 * (n - 1))]),
        "rel_score_mean": r4(mean([r.get("rel_score") for r in rel_judged])),
        "rel_pass_rate": r4(mean([1.0 if r.get("rel_pass") else 0.0 for r in rel_judged])),
        "rel_high_rate": r4(mean([1.0 if r.get("rel_label") == "高相关" else 0.0 for r in rel_judged])),
        "wants_text_rate": r4(mean([1.0 if r.get("wants_text") else 0.0 for r in comp])),
        "n_imgs_plan_mean": r4(mean([r.get("n_imgs_plan") for r in parsed])),
    }


def per_case_map(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    d = defaultdict(list)
    for r in dedup_rows(rows):
        v = r.get(key)
        if v is not None:
            d[str(r["case_id"])].append(float(v))
    return {k: sum(v) / len(v) for k, v in d.items() if v}


def paired_compare(base_map: Dict[str, float], new_map: Dict[str, float]) -> Dict[str, Any]:
    ids = sorted(k for k in base_map if k in new_map)
    deltas = [new_map[k] - base_map[k] for k in ids]
    pos = sum(1 for x in deltas if x > 1e-9)
    neg = sum(1 for x in deltas if x < -1e-9)
    ties = len(deltas) - pos - neg
    return {
        "n_cases": len(ids),
        "base_mean": r4(mean([base_map[k] for k in ids])),
        "new_mean": r4(mean([new_map[k] for k in ids])),
        "delta_mean": r4(mean(deltas)),
        "delta_median": r4(median(deltas)),
        "delta_sd": r4(statistics.stdev(deltas)) if len(deltas) > 1 else None,
        "delta_ci95": boot_ci(deltas),
        "win_rate": r4(pos / len(ids)) if ids else None,
        "wins": pos, "ties": ties, "losses": neg,
        "sign_p": r4(sign_p(pos, neg)),
        "paired_t_p": r4(paired_t_p(deltas)),
    }


def summarize_training_run(run_dir: str) -> Dict[str, Any]:
    """Extract stability summary from tmp/output/rl/<run>/overlap1_steps300."""
    metrics_path = os.path.join(run_dir, "step_metrics.jsonl")
    rows = load_jsonl(metrics_path)
    # Deduplicate by step keeping latest row per step (in case of resume)
    by_step = {}
    for r in rows:
        if "step" in r:
            by_step[int(r["step"])] = r
    steps = [by_step[s] for s in sorted(by_step)]

    markers = {}
    for mk in ("DEGENERATE_STOP", "INFRA_STOP", "NO_VLLM_STOP"):
        mp = os.path.join(run_dir, mk)
        if os.path.isfile(mp):
            with open(mp, encoding="utf-8") as f:
                markers[mk] = f.read().strip()[:500]
    best_json = None
    bp = os.path.join(run_dir, "adapter_best", "BEST.json")
    if os.path.isfile(bp):
        try:
            best_json = json.load(open(bp, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

    # 50-step blocks
    blocks = []
    for b0 in range(0, 300, 50):
        b = [r for r in steps if b0 <= int(r["step"]) < b0 + 50]
        if not b:
            continue
        blocks.append({
            "steps": f"{b0}-{b0+49}",
            "n": len(b),
            "kl_mean": r4(mean([r.get("kl") for r in b])),
            "kl_max": r4(max([r.get("kl") for r in b if r.get("kl") is not None], default=None)),
            "kl_coef_end": r4(b[-1].get("kl_coef")),
            "cjk_p50_mean": r4(mean([r.get("plan_cjk_p50") for r in b])),
            "cjk_p50_min": r4(min([r.get("plan_cjk_p50") for r in b if r.get("plan_cjk_p50") is not None], default=None)),
            "parse_fail": r4(mean([r.get("parse_fail_rate") for r in b])),
            "gate_fail": r4(mean([r.get("gate_fail_rate") for r in b])),
            "rel_reject": r4(mean([r.get("rel_reject_rate") for r in b])),
            "img_infra_fail": r4(mean([r.get("img_infra_fail_rate") for r in b])),
            "behavior_clip": r4(mean([r.get("behavior_clip_frac") for r in b])),
            "mismatch_kl_p95": r4(mean([r.get("mismatch_kl_p95") for r in b])),
            "step_seconds_med": r4(median([r.get("step_seconds") for r in b])),
        })

    val_points = []
    for r in steps:
        if r.get("val_reward_abs") is not None or r.get("val_reward") is not None:
            val_points.append({
                "step": int(r["step"]),
                "val_reward_abs": r4(r.get("val_reward_abs")),
                "val_raw_ctr_legit_mean": r4(r.get("val_raw_ctr_legit_mean")),
                "val_fail_rate": r4(r.get("val_fail_rate")),
                "val_fail_rate_gate": r4(r.get("val_fail_rate_gate")),
                "val_fail_rate_rel": r4(r.get("val_fail_rate_rel")),
                "val_cjk": r4(r.get("val_cjk")),
                "val_kl": r4(r.get("val_kl")),
            })

    stop_reasons = [r.get("stop_reason") for r in steps if r.get("stop_reason")]
    return {
        "run_dir": run_dir,
        "n_steps": len(steps),
        "last_step": int(steps[-1]["step"]) if steps else None,
        "stop_reasons": stop_reasons,
        "markers": markers,
        "best_json": best_json,
        "kl_max": r4(max([r.get("kl") for r in steps if r.get("kl") is not None], default=None)),
        "cjk_p50_min": r4(min([r.get("plan_cjk_p50") for r in steps if r.get("plan_cjk_p50") is not None], default=None)),
        "total_wall_min": round(sum(float(r.get("wall_s") or r.get("step_seconds") or 0) for r in steps) / 60.0, 1) if steps else None,
        "blocks": blocks,
        "val_points": val_points,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rl-root", default="/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/output/rl")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tags = sorted(d for d in os.listdir(args.eval_dir)
                  if os.path.isfile(os.path.join(args.eval_dir, d, "samples.jsonl")))
    per_tag = {}
    rows_by_tag = {}
    for t in tags:
        rows = load_jsonl(os.path.join(args.eval_dir, t, "samples.jsonl"))
        rows_by_tag[t] = rows
        per_tag[t] = tag_metrics(rows)

    def build_paired_vs(ref_tag: str) -> Dict[str, Any]:
        if ref_tag not in rows_by_tag:
            return {}
        ref_rows = rows_by_tag[ref_tag]
        ref_legit = per_case_map(ref_rows, "raw_ctr_legit")
        ref_abs = per_case_map(ref_rows, "reward_abs")
        ref_rel = per_case_map(ref_rows, "rel_score")
        ref_cjk = per_case_map(ref_rows, "cjk_ratio")
        out = {}
        for t in tags:
            if t == ref_tag:
                continue
            rs = rows_by_tag[t]
            out[t] = {
                "raw_ctr_legit": paired_compare(ref_legit, per_case_map(rs, "raw_ctr_legit")),
                "val_reward_abs": paired_compare(ref_abs, per_case_map(rs, "reward_abs")),
                "rel_score": paired_compare(ref_rel, per_case_map(rs, "rel_score")),
                "plan_cjk": paired_compare(ref_cjk, per_case_map(rs, "cjk_ratio")),
            }
        return out

    paired_vs_base = build_paired_vs("base")
    paired_vs_base_notext = build_paired_vs("base_notext")

    training = {}
    for v in ("A", "B", "C", "D"):
        rdir = os.path.join(args.rl_root, f"imgctr_abl300_{v}_20261201", "overlap1_steps300")
        if os.path.isdir(rdir):
            training[v] = summarize_training_run(rdir)

    res = {
        "generated_at": os.popen("date -u +%Y-%m-%dT%H:%M:%SZ").read().strip(),
        "eval_dir": args.eval_dir,
        "tags": tags,
        "per_tag": per_tag,
        "paired_vs_base": paired_vs_base,
        "paired_vs_base_notext": paired_vs_base_notext,
        "training": training,
    }
    out_json = os.path.join(args.out, "summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out_json} (tags={tags}, training={list(training.keys())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
