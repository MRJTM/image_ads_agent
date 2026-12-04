#!/usr/bin/env python3
"""Summarize an agent-baseline run: coverage, three reward distributions, top defects.

    python3 code/agent/summarize_run.py --run baseline_20261116 [--top 5]
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = REPO_ROOT / "tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline/agent_baseline"


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    run_dir = RUNS_ROOT / args.run
    files = sorted(p for p in run_dir.glob("*.json") if p.name not in ("run_meta.json", "summary.json"))
    if not files:
        raise SystemExit(f"no case json under {run_dir}")

    status = collections.Counter()
    n_imgs = collections.Counter()
    bad_scores, ctr_scores, rel_scores = [], [], []
    rel_labels = collections.Counter()
    codes = collections.Counter()
    per_img_defects = 0
    cases_with_defects = 0
    worst: list[tuple[float, str, list[str]]] = []
    missing = collections.Counter()

    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        status[doc.get("status") or "?"] += 1
        imgs = doc.get("imgs") or {}
        items = imgs.values() if isinstance(imgs, dict) else imgs
        items = sorted(items, key=lambda i: str(i.get("key") or ""))
        n_imgs[len(items)] += 1
        rw = doc.get("rewards") or {}
        b = rw.get("badcase") or {}
        c = rw.get("ctr") or {}
        r = rw.get("relevance") or {}
        if b.get("score") is None:
            missing["badcase"] += 1
        else:
            bad_scores.append(float(b["score"]))
            codes.update(b.get("codes") or [])
            ev = []
            for key, defects in (b.get("per_image") or {}).items():
                for d in defects or []:
                    per_img_defects += 1
                    ev.append(f"{key}·{d.get('type')}({d.get('severity')}): {str(d.get('evidence'))[:70]}")
            if ev:
                cases_with_defects += 1
            worst.append((float(b["score"]), path.stem, ev))
        if c.get("score") is None:
            missing["ctr"] += 1
        else:
            ctr_scores.append(float(c["score"]))
        if r.get("score") is None:
            missing["relevance"] += 1
        else:
            rel_scores.append(float(r["score"]))
            rel_labels[r.get("label") or "?"] += 1

    print(f"# run {args.run}")
    print(f"cases {len(files)} | status {dict(status)} | images {sum(k * v for k, v in n_imgs.items())}")
    print(f"images per case {dict(sorted(n_imgs.items()))}")
    print()
    print(f"badcase  n={len(bad_scores)} mean={statistics.mean(bad_scores):.3f}"
          if bad_scores else "badcase  n=0")
    if bad_scores:
        perfect = sum(1 for s in bad_scores if s >= 0.999)
        print(f"         score==1.0 {perfect}/{len(bad_scores)} ({pct(perfect / len(bad_scores))})"
              f" | cases with >=1 per-image defect {cases_with_defects} | defect entries {per_img_defects}")
        print(f"         code hist {dict(codes.most_common(8))}")
    if ctr_scores:
        print(f"ctr      n={len(ctr_scores)} mean={statistics.mean(ctr_scores):.3f} "
              f"min={min(ctr_scores):.3f} max={max(ctr_scores):.3f} (同广告内相对分)")
    if rel_scores:
        print(f"relevance n={len(rel_scores)} mean={statistics.mean(rel_scores):.3f} labels={dict(rel_labels)}")
    if missing:
        print(f"missing  {dict(missing)}")
    print()
    print(f"## worst {args.top} by badcase score")
    for s, cid, ev in sorted(worst)[: args.top]:
        print(f"- {cid} score={s:.2f}")
        for line in ev[:6]:
            print(f"    {line}")


if __name__ == "__main__":
    main()
