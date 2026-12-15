#!/usr/bin/env python3
"""Aggregate a GRPO run's jsonl artifacts into a terminal table + metrics_summary.json.

Usage:
  python3 -m code.agent.eval.summary --run tmp/output/rl/<run>
  python3 -m code.agent.eval.summary --run <run-name>       # resolved under tmp/output/rl

Reads:
  step_metrics.jsonl  per-step rows written by grpo/scheduler + metrics.py
  cases.jsonl         per case x plan rows written by metrics.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_ROOT = os.path.join(REPO_ROOT, "tmp/output", "rl")

STAGES = ("gen_seconds", "logprob_seconds", "flux_seconds", "ctr_seconds",
          "drain_seconds")


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _slope(ys: List[float]) -> Optional[float]:
    """Least-squares slope of y over index (per step)."""
    n = len(ys)
    if n < 2:
        return None
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    vx = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / vx if vx else None


def resolve_run(run: str) -> str:
    if os.path.isdir(run):
        return os.path.abspath(run)
    cand = os.path.join(DEFAULT_ROOT, run)
    if os.path.isdir(cand):
        return cand
    raise SystemExit(f"run directory not found: {run!r} (tried {cand})")


def summarize(run_dir: str) -> Dict[str, Any]:
    steps_raw = _load_jsonl(os.path.join(run_dir, "step_metrics.jsonl"))
    # Later lines win: run() rewrites the last line with LoRA/wall fields.
    by_step: Dict[int, Dict[str, Any]] = {}
    for row in steps_raw:
        try:
            by_step[int(row.get("step"))] = row
        except (TypeError, ValueError):
            continue
    steps = [by_step[k] for k in sorted(by_step)]
    cases = _load_jsonl(os.path.join(run_dir, "cases.jsonl"))

    total_seconds = sum(v for v in (_f(r.get("step_seconds")) for r in steps)
                        if v is not None)
    stage_totals = {s: sum(v for v in (_f(r.get(s)) for r in steps)
                           if v is not None) for s in STAGES}
    stage_total = sum(stage_totals.values())
    other = max(0.0, total_seconds - stage_total) if total_seconds else None
    stage_share = ({k: (v / stage_total if stage_total else None)
                    for k, v in stage_totals.items()})
    if other is not None and total_seconds:
        stage_share["other_seconds"] = other / total_seconds

    rewards = [v for v in (_f(r.get("mean_reward")) for r in steps)
               if v is not None]
    plans = sum(int(r.get("plans") or 0) for r in steps)
    images = sum(int(r.get("images") or 0) for r in steps)
    if not plans and cases:
        plans = len(cases)
    if not images and cases:
        images = sum(int(r.get("images_count") or 0) for r in cases)

    minutes = total_seconds / 60.0 if total_seconds else None
    summary: Dict[str, Any] = {
        "run": os.path.basename(run_dir.rstrip("/")),
        "run_dir": run_dir,
        "step_count": len(steps),
        "cases_count": len({str(r.get("case_id")) for r in cases}) or None,
        "plans": plans,
        "images": images,
        "total_seconds": round(total_seconds, 2) if total_seconds else None,
        "stage_totals_seconds": {k: round(v, 2) for k, v in stage_totals.items()},
        "stage_share": {k: (round(v, 4) if v is not None else None)
                        for k, v in stage_share.items()},
        "reward": {
            "first": round(rewards[0], 4) if rewards else None,
            "last": round(rewards[-1], 4) if rewards else None,
            "min": round(min(rewards), 4) if rewards else None,
            "max": round(max(rewards), 4) if rewards else None,
            "mean": round(_mean(rewards), 4) if rewards else None,
            "slope_per_step": (round(_slope(rewards), 6)
                               if _slope(rewards) is not None else None),
        },
        "throughput": {
            "images_per_min": round(images / minutes, 3) if minutes else None,
            "plans_per_hour": round(plans / (total_seconds / 3600.0), 3)
            if total_seconds else None,
            "steps_per_hour": round(len(steps) / (total_seconds / 3600.0), 3)
            if total_seconds else None,
        },
        "per_step": steps,
    }

    bottleneck = None
    if stage_total:
        k, v = max(stage_totals.items(), key=lambda kv: kv[1])
        if v / stage_total > 0.5:
            bottleneck = {"stage": k, "share": round(v / stage_total, 3),
                          "seconds": round(v, 2)}
    summary["bottleneck"] = bottleneck
    summary["alerts"] = _alerts(steps, cases, stage_totals, stage_total)
    return summary


def _alerts(steps: List[Dict[str, Any]], cases: List[Dict[str, Any]],
            stage_totals: Dict[str, float], stage_total: float) -> List[str]:
    alerts: List[str] = []
    if not steps:
        return ["no step_metrics.jsonl rows"]
    last = steps[-1]
    drain = _f(last.get("drain_seconds"))
    if drain is not None and drain > 60:
        alerts.append(f"drain_seconds={drain:.1f}>60: flux replicas cannot keep up")
    if stage_total and stage_totals.get("flux_seconds", 0) / stage_total > 0.5:
        alerts.append("flux rendering >50% of measured stage time")
    clip = _f(last.get("clip_frac"))
    if clip is not None and clip > 0.2:
        alerts.append(f"clip_frac={clip:.2f}>0.2: policy moved far from old logprobs")
    pf = _f(last.get("parse_fail_rate"))
    if pf is not None and pf > 0.05:
        alerts.append(f"parse_fail_rate={pf:.2%}>5%: sampling/format regression")
    dup = _f(last.get("dup_rate"))
    if dup is not None and dup > 0.5:
        alerts.append(f"dup_rate={dup:.2f}>0.5: samples collapsed inside groups")
    std = _f(last.get("std_reward"))
    if std is not None and std < 1e-6:
        alerts.append("std_reward~0: no within-group signal (advantage collapse)")
    lo = _f(last.get("lora_norm_before"))
    la = _f(last.get("lora_norm_after"))
    if lo is not None and la is not None and abs(la - lo) < 1e-9:
        alerts.append("lora_norm unchanged: policy did not update")
    corr = _f(last.get("corr_reward_vs_tokens"))
    if corr is not None and abs(corr) > 0.9:
        alerts.append(f"reward correlates with length (r={corr:.2f}): reward hacking risk")
    frac = last.get("sm_frac_ge_40") or {}
    if isinstance(frac, dict):
        worst = [g for g, v in frac.items() if _f(v) is not None and float(v) < 0.35]
        if worst:
            alerts.append(f"SM<40% for >65% of the step on gpu(s) {worst}")
    bad = [r for r in cases if not r.get("parse_ok")]
    if cases and len(bad) / len(cases) > 0.05:
        alerts.append(f"{len(bad)}/{len(cases)} plan rows failed to parse")
    return alerts


def _fmt(x: Any, nd: int = 3) -> str:
    v = _f(x)
    return "-" if v is None else f"{v:.{nd}f}"


def print_report(s: Dict[str, Any]) -> None:
    w = 78
    print("=" * w)
    print(f"RL run summary: {s['run']}")
    print(f"dir: {s['run_dir']}")
    print("=" * w)
    print(f"steps={s['step_count']}  cases={s['cases_count']}  "
          f"plans={s['plans']}  images={s['images']}  "
          f"total={_fmt(s['total_seconds'], 1)}s")

    print("\n-- stage time --")
    print(f"{'stage':<20}{'seconds':>12}{'share':>10}")
    for k, v in s["stage_totals_seconds"].items():
        share = s["stage_share"].get(k)
        print(f"{k:<20}{v:>12.1f}"
              f"{(f'{share * 100:>9.1f}%' if share is not None else '        -')}")
    other = s["stage_share"].get("other_seconds")
    if other is not None:
        print(f"{'other/overhead':<20}{'':>12}{other * 100:>9.1f}%")
    bn = s.get("bottleneck")
    if bn:
        print(f"BOTTLENECK: {bn['stage']} = {bn['share'] * 100:.1f}% "
              f"({bn['seconds']:.1f}s)")
    else:
        print("BOTTLENECK: none >50%")

    r = s["reward"]
    print("\n-- reward trend --")
    print(f"first={_fmt(r['first'], 4)} last={_fmt(r['last'], 4)} "
          f"min={_fmt(r['min'], 4)} max={_fmt(r['max'], 4)} "
          f"slope/step={_fmt(r['slope_per_step'], 5)}")

    t = s["throughput"]
    print("\n-- throughput --")
    print(f"images/min={_fmt(t['images_per_min'], 2)}  "
          f"plans/hour={_fmt(t['plans_per_hour'], 1)}  "
          f"steps/hour={_fmt(t['steps_per_hour'], 2)}")

    print("\n-- per step --")
    cols = ("step", "plans", "imgs", "reward", "std", "loss", "ratio",
            "clip", "lora_d", "dup", "pfail")
    print(" ".join(f"{c:>8}" for c in cols))
    for row in s["per_step"]:
        vals = (
            row.get("step"), row.get("plans"), row.get("images"),
            row.get("mean_reward"), row.get("std_reward"), row.get("loss"),
            row.get("ratio_mean"), row.get("clip_frac"), row.get("lora_delta"),
            row.get("dup_rate"), row.get("parse_fail_rate"),
        )
        out = []
        for c, v in zip(cols, vals):
            if c in ("step", "plans", "imgs"):
                out.append(f"{str(v if v is not None else '-'):>8}")
            else:
                out.append(f"{_fmt(v, 4):>8}")
        print(" ".join(out))

    print("\n-- alerts --")
    if s["alerts"]:
        for a in s["alerts"]:
            print(f"  ! {a}")
    else:
        print("  (none)")
    print("=" * w)


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize a GRPO run")
    ap.add_argument("--run", required=True,
                    help="run dir or run name under tmp/output/rl")
    ap.add_argument("--out", default=None,
                    help="output json (default: <run>/metrics_summary.json)")
    args = ap.parse_args()
    run_dir = resolve_run(args.run)
    summary = summarize(run_dir)
    out = args.out or os.path.join(run_dir, "metrics_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print_report(summary)
    print(f"[summary] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())