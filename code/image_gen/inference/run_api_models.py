#!/usr/bin/env python3
"""Run closed-source ToAPIs image models over the 100-case comparison set."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from code.image_gen.inference.toapis_image import generate  # noqa: E402
BASE = os.path.join(REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini")
CASES = os.path.join(BASE, "cases.json")
OUT = os.path.join(BASE, "outputs")
RESULTS = os.path.join(BASE, "api_results.json")

MODELS = {
    "gpt-image-2.6-sunburst-official": "gpt_image_2_6_sunburst",
    "gemini-nano-banana-2.1": "nano_banana_2_1",
    "minimax-h3-image": "minimax_h3_image",
}

# H3-Image returns ~16MP for "9:16"; pass explicit pixels to force 1K, matching
# the rest of the comparison set (768x1344). Do NOT send `resolution` to H3:
# its API rejects the combined size+resolution params.
SIZE_OVERRIDES = {
    "minimax-h3-image": "768x1344",
}


def run_one(case, model, slug):
    cid = case["carousel_id"]
    out = os.path.join(OUT, cid, f"{slug}.png")
    refs = [r["url"] for r in case.get("reference_images") or [] if r.get("url")]
    size = SIZE_OVERRIDES.get(model, "9:16")
    t0 = time.time()
    ok, info = generate(
        case["prompt"], out, model, size=size, resolution="1k",
        reference_images=refs,
    )
    if not ok:
        # one retry, same task semantics (generate() creates a new task)
        ok, info2 = generate(
            case["prompt"], out, model, size=size, resolution="1k",
            reference_images=refs,
        )
        info = info + " | retry: " + info2
    return {
        "carousel_id": cid, "url": case["url"], "model": model, "slug": slug,
        "ok": ok, "info": info, "seconds": round(time.time() - t0, 1),
        "out": os.path.relpath(out, REPO_ROOT),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cids-file", default=None, help="only run these carousel_ids")
    args = ap.parse_args()
    cases = json.load(open(CASES, encoding="utf-8"))
    items = list(cases.values())
    if args.cids_file:
        keep = set(json.load(open(args.cids_file, encoding="utf-8")))
        items = [c for c in items if c["carousel_id"] in keep]
    if args.limit:
        items = items[: args.limit]
    os.makedirs(OUT, exist_ok=True)
    # Merge with previous results so a partial rerun does not drop old rows.
    results = []
    if os.path.exists(RESULTS):
        try:
            results = json.load(open(RESULTS, encoding="utf-8"))
        except (OSError, ValueError):
            results = []
    by_key = {(r["carousel_id"], r["model"]): r for r in results}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for case in items:
            for model in args.models:
                futs.append(ex.submit(run_one, case, model, MODELS[model]))
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            by_key[(r["carousel_id"], r["model"])] = r
            print(f"[{i}/{len(futs)}] {r['carousel_id']} {r['slug']} ok={r['ok']} {r['seconds']}s {r['info'][:120]}")
    results = list(by_key.values())
    with open(RESULTS + ".tmp", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    os.replace(RESULTS + ".tmp", RESULTS)
    ok = sum(1 for r in results if r["ok"])
    print(f"done: {ok}/{len(results)} ok; wrote {RESULTS}")


if __name__ == "__main__":
    main()
