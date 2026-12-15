#!/usr/bin/env python3
"""Backfill ctr / relevance rewards into an existing agent-baseline run.

`run_baseline.py --score-only` recomputes badcase as well (~90s/case on the 27B
judge). Once a run already has badcase scores, only the two cheap CLIP-based
rewards need filling, which is ~1-2s/case — this script does exactly that and
leaves `rewards.badcase` untouched.

    python3 code/agent/script/backfill_ctr_rel.py --run baseline_20261116
    python3 code/agent/script/backfill_ctr_rel.py --run <run> --force --case-ids <cid> ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BASE = REPO_ROOT / "tmp/output/20261111_045200_image_gen_baseline_flux-gemini"
CASES_JSON = BASE / "cases.json"
RUNS_ROOT = BASE / "agent_baseline"

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from code.reward import score_carousel  # noqa: E402


def load_cases() -> dict[str, dict]:
    with open(CASES_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, dict] = {}
    for url, c in raw.items():
        cid = str(c.get("carousel_id") or "")
        if cid:
            out[cid] = dict(c, url=url)
    return out


def image_paths(doc: dict) -> list[str]:
    imgs = doc.get("imgs") or {}
    items = imgs.values() if isinstance(imgs, dict) else imgs
    ordered = sorted(items, key=lambda i: str(i.get("key") or ""))
    return [str(i.get("image")) for i in ordered if i.get("ok") and i.get("image")]


def atomic_write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--case-ids", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="recompute even if a score exists")
    ap.add_argument("--device", default=os.environ.get("SCORE_CLIP_DEVICE", "cpu"))
    args = ap.parse_args()

    run_dir = RUNS_ROOT / args.run
    if not run_dir.is_dir():
        sys.exit(f"run dir not found: {run_dir}")
    cases = load_cases()
    todo = sorted(
        p for p in run_dir.glob("*.json") if p.name not in ("run_meta.json", "summary.json")
    )
    if args.case_ids:
        keep = {str(c) for c in args.case_ids}
        todo = [p for p in todo if p.stem in keep]
    if args.limit:
        todo = todo[: args.limit]

    done = skipped = failed = 0
    t_start = time.time()
    for i, path in enumerate(todo, 1):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"[backfill {i}/{len(todo)}] {path.stem} skip: bad json {e!r}", flush=True)
            skipped += 1
            continue
        cid = str(doc.get("carousel_id") or path.stem)
        rewards = doc.get("rewards") or {}
        if not args.force:
            ctr_ok = ((rewards.get("ctr") or {}).get("score")) is not None
            rel_ok = ((rewards.get("relevance") or {}).get("score")) is not None
            if ctr_ok and rel_ok:
                skipped += 1
                continue
        paths = image_paths(doc)
        if not paths:
            print(f"[backfill {i}/{len(todo)}] {cid} skip: no images", flush=True)
            skipped += 1
            continue
        case = cases.get(cid) or {"carousel_id": cid, "query": doc.get("query")}
        t0 = time.time()
        try:
            ctr = score_carousel.score_ctr(case, paths, device=args.device)
            rel = score_carousel.score_relevance(case, paths, device=args.device)
        except Exception as e:  # noqa: BLE001
            print(f"[backfill {i}/{len(todo)}] {cid} FAILED {e!r}", flush=True)
            failed += 1
            continue
        rewards["ctr"] = ctr
        rewards["relevance"] = rel
        doc["rewards"] = rewards
        atomic_write(path, doc)
        done += 1
        print(
            f"[backfill {i}/{len(todo)}] {cid} imgs={len(paths)} "
            f"ctr={ctr.get('score')} rel={rel.get('score')}/{rel.get('label')} "
            f"{time.time() - t0:.1f}s",
            flush=True,
        )
    print(
        f"[backfill] done ok={done} skipped={skipped} failed={failed} "
        f"wall={time.time() - t_start:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
