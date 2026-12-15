#!/usr/bin/env python3
"""Retry DeepSeek prompt generation for fallback cases (parallel).

The first full run used max_tokens=1200; DeepSeek-V4.1 spends ~1.5k tokens on
reasoning, so many JSON objects were truncated. build_cases.py now uses 4000.
This script retries every case whose deepseek_reason is 'heuristic fallback'.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from code.image_gen.inference import build_cases as bc  # noqa: E402

BASE = bc.OUT_DIR
CASES = os.path.join(BASE, "cases.json")
META = os.path.join(BASE, "cases_meta.json")
FALLBACK = os.path.join(BASE, "fallback_cids.json")


def work(cid, cand):
    cache = os.path.join(bc.CACHE_DIR, f"{cid}.json")
    if os.path.exists(cache):
        os.remove(cache)
    t0 = time.time()
    r = bc.run_deepseek(cand)
    if (r.get("reason") or "").startswith("heuristic"):
        # Second chance with deepseek-flash (different reasoning budget).
        old = bc.DEEPSEEK_MODEL
        bc.DEEPSEEK_MODEL = "deepseek-flash"
        if os.path.exists(cache):
            os.remove(cache)
        try:
            r2 = bc.run_deepseek(cand)
            if not (r2.get("reason") or "").startswith("heuristic"):
                r = r2
        finally:
            bc.DEEPSEEK_MODEL = old
    item = bc.build_case(cand, r, do_download=True)
    return cid, item, r, round(time.time() - t0, 1)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    cases = json.load(open(CASES, encoding="utf-8"))
    meta = json.load(open(META, encoding="utf-8"))
    fb = json.load(open(FALLBACK, encoding="utf-8")) if os.path.exists(FALLBACK) else []
    fallback = {v["carousel_id"] for v in cases.values()
                if (v.get("deepseek_reason") or "").startswith("heuristic")}
    fallback.update(fb)
    cands = {c["carousel_id"]: c for c in bc.candidate_cases()}
    targets = [cid for cid in fallback if cid in cands]
    print(f"retrying {len(targets)} fallback cases with {workers} workers", flush=True)
    ok = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, cid, cands[cid]): cid for cid in targets}
        for fut in as_completed(futs):
            cid = futs[fut]
            done += 1
            try:
                cid, item, r, secs = fut.result()
                cases[item["url"]] = item
                good = not (r.get("reason") or "").startswith("heuristic")
                ok += good
                print(f"[{done}/{len(targets)}] {cid} {'ok' if good else 'FALLBACK'} {secs}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{done}/{len(targets)}] {cid} ERR {e!r}", flush=True)
    with open(CASES + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    os.replace(CASES + ".tmp", CASES)
    meta["deepseek_retry_ok"] = ok
    meta["deepseek_retry_total"] = len(targets)
    meta["errors"] = [e for e in meta.get("errors", []) if e.get("carousel_id") not in
                      {v["carousel_id"] for v in cases.values()
                       if not (v.get("deepseek_reason") or "").startswith("heuristic")}]
    json.dump(meta, open(META, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"done: {ok}/{len(targets)} recovered; wrote {CASES}")


if __name__ == "__main__":
    main()
