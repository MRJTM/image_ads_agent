#!/usr/bin/env python3
"""GPU fp16 vs CPU fp32 parity of the v3 scoring entry (RL uses fp16 CLIP on GPU) + lock-contention check.

For each bundle: score the same generated carousels (gen_textabl base, orig + notext, N cases × 2 plans) through
score_carousel.score_ctr with SCORE_CTR_BACKEND=v3 on --gpu and on cpu, then report
  raw score diff (max/median |Δ|, Pearson), within-case ranking agreement (sign agreement of all within-case pairs),
  agreement of the text-removal sign per plan, OCR feature equality (OCR runs on the image file, device-independent),
  per-call latency, and how long another thread waits for score_carousel._CLIP_INFER_LOCK while v3 scores
  (OCR must not hold that lock).
Pass: Pearson ≥ 0.999, within-case pair sign agreement ≥ 0.98, max lock wait < 0.5 s while OCR runs.

  CUDA_VISIBLE_DEVICES=<g> python tests/test_gpu_parity.py --gpu cuda:0 --n-cases 30 --out <json>
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = REPO_ROOT
EVAL = REPO / "tmp/output/20261201_085530_imgctr_step640_vs_base_gpu_eval"
CASES = REPO / "tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json"


def load_items(n_cases, plans):
    rows = [json.loads(l) for l in open(EVAL / "base/samples.jsonl")]
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("abl_complete") and r.get("complete"):
            by[r["case_id"]].append(r)
    items = []
    for cid in sorted(by)[:n_cases]:
        for r in by[cid][:plans]:
            for var, key in (("orig", "images"), ("notext", "abl_images")):
                items.append({"case": cid, "g": r["g"], "variant": var, "images": [str(EVAL / p) for p in r[key]]})
    return items


def run(items, device, cases, contention=False):
    from code.reward import score_carousel as sc
    out, waits = [], []
    stop = threading.Event()

    def prober():
        while not stop.is_set():
            t = time.time()
            with sc._CLIP_INFER_LOCK:
                pass
            waits.append(time.time() - t)
            time.sleep(0.01)

    th = threading.Thread(target=prober, daemon=True) if contention else None
    if th:   # warm-up first (model load / CUDA init would otherwise show up as one long lock wait)
        sc.score_ctr(cases[items[0]["case"]], items[0]["images"], device=device)
        th.start()
    for it in items:
        t = time.time()
        r = sc.score_ctr(cases[it["case"]], it["images"], device=device)
        out.append({**it, "raw": r.get("raw"), "score": r.get("score"), "error": r.get("error"),
                    "text": (r.get("text") or {}).get("per_image_sqrt_area_has_heavy"), "secs": time.time() - t})
    stop.set()
    if th:
        th.join(1)
    return out, waits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--n-cases", type=int, default=30)
    ap.add_argument("--plans", type=int, default=2)
    ap.add_argument("--bundles", default=",".join(str(REPO / f"tmp/output/20261201_220915_ctr_rm_v3_train_c/deploy/{c}/bundle.json")
                                                for c in ("C1", "C3")))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["SCORE_CTR_BACKEND"] = "v3"
    cases = {str(v["carousel_id"]): v for v in json.load(open(CASES)).values()}
    items = load_items(a.n_cases, a.plans)
    res = {"n_items": len(items), "gpu": a.gpu, "bundles": {}}
    for b in a.bundles.split(","):
        os.environ["SCORE_CTR_V3_BUNDLE"] = b
        g, gw = run(items, a.gpu, cases, contention=True)
        c, _ = run(items, "cpu", cases)
        ok = [i for i in range(len(items)) if g[i]["raw"] is not None and c[i]["raw"] is not None]
        x = np.array([g[i]["raw"] for i in ok]); y = np.array([c[i]["raw"] for i in ok])
        # within-case pair sign agreement
        by = collections.defaultdict(list)
        for i in ok:
            by[items[i]["case"]].append(i)
        agree = tot = 0
        for ix in by.values():
            for i, j in itertools.combinations(ix, 2):
                tot += 1
                agree += (np.sign(g[i]["raw"] - g[j]["raw"]) == np.sign(c[i]["raw"] - c[j]["raw"]))
        # text-removal sign per plan
        pl = collections.defaultdict(dict)
        for i in ok:
            pl[(items[i]["case"], items[i]["g"])][items[i]["variant"]] = i
        ts = [(np.sign(g[v["notext"]]["raw"] - g[v["orig"]]["raw"]) == np.sign(c[v["notext"]]["raw"] - c[v["orig"]]["raw"]))
              for v in pl.values() if len(v) == 2]
        ocr_same = float(np.mean([g[i]["text"] == c[i]["text"] for i in ok]))
        r = {"n_ok": len(ok), "errors": [g[i]["error"] or c[i]["error"] for i in range(len(items)) if i not in ok][:5],
             "pearson": float(np.corrcoef(x, y)[0, 1]), "max_abs_diff": float(np.abs(x - y).max()),
             "median_abs_diff": float(np.median(np.abs(x - y))), "raw_sd": float(y.std()),
             "within_case_pair_sign_agree": agree / max(1, tot), "n_pairs": tot,
             "text_removal_sign_agree": float(np.mean(ts)), "ocr_feats_identical": ocr_same,
             "secs_per_call_gpu": float(np.mean([g[i]["secs"] for i in ok[1:]])),
             "secs_per_call_gpu_median": float(np.median([g[i]["secs"] for i in ok[1:]])),
             "secs_per_call_cpu": float(np.mean([c[i]["secs"] for i in ok[1:]])),
             "clip_lock_wait_max_s": float(max(gw)) if gw else None,
             "clip_lock_wait_p99_s": float(np.percentile(gw, 99)) if gw else None}
        r["pass"] = bool(r["pearson"] >= 0.999 and r["within_case_pair_sign_agree"] >= 0.98
                         and (r["clip_lock_wait_max_s"] or 0) < 0.5)
        res["bundles"][b] = r
        print(json.dumps({"bundle": b, **r}), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("PARITY_DONE", all(v["pass"] for v in res["bundles"].values()), flush=True)


if __name__ == "__main__":
    main()
