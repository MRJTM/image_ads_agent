#!/usr/bin/env python3
"""Retry MiniMax H3-Image cases that failed because the relay could not read
AVIF/WebP/GIF or hotlink-protected reference URLs.

It converts the original public reference URL through images.weserv.nl to JPEG
(no local upload), and falls back to a pure-prompt generation if that still
fails. Only missing cases are touched; existing PNGs are skipped by generate().
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from code.image_gen.inference.toapis_image import generate  # noqa: E402
BASE = os.path.join(REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini")
CASES = os.path.join(BASE, "cases.json")
OUT = os.path.join(BASE, "outputs")
MISSING = os.path.join(BASE, "h3_missing.json")
RESULTS = os.path.join(BASE, "h3_retry_results.json")
MODEL = "minimax-h3-image"
SLUG = "minimax_h3_image"


def proxy(url):
    return "https://images.weserv.nl/?url=" + urllib.parse.quote(url, safe="") + "&output=jpg"


def run_one(case):
    cid = case["carousel_id"]
    out = os.path.join(OUT, cid, f"{SLUG}.png")
    t0 = time.time()
    refs = [r["url"] for r in case.get("reference_images") or [] if r.get("url")]
    attempts = []
    # 1) proxy-converted refs; 2) original refs; 3) pure prompt
    for label, use_refs in (
        ("proxy", [proxy(u) for u in refs]),
        ("original", refs),
        ("pure", []),
    ):
        ok, info = generate(
            case["prompt"], out, MODEL, size="768x1344", resolution="1k",
            reference_images=use_refs, poll_interval=5, max_polls=60,
        )
        attempts.append(f"{label}: {info[:220]}")
        if ok:
            return {"carousel_id": cid, "ok": True, "method": label,
                    "seconds": round(time.time() - t0, 1), "attempts": attempts,
                    "out": os.path.relpath(out, REPO_ROOT)}
    return {"carousel_id": cid, "ok": False, "method": "none",
            "seconds": round(time.time() - t0, 1), "attempts": attempts,
            "out": os.path.relpath(out, REPO_ROOT)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    cases = json.load(open(CASES, encoding="utf-8"))
    missing = set(json.load(open(MISSING, encoding="utf-8")))
    items = [c for c in cases.values() if c["carousel_id"] in missing]
    print(f"retrying {len(items)} missing H3 cases")
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, c) for c in items]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            print(f"[{i}/{len(futs)}] {r['carousel_id']} ok={r['ok']} method={r['method']} {r['seconds']}s")
    with open(RESULTS + ".tmp", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    os.replace(RESULTS + ".tmp", RESULTS)
    print(f"done {sum(1 for r in results if r['ok'])}/{len(results)}")


if __name__ == "__main__":
    main()
