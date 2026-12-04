#!/usr/bin/env python3
"""CTR RM v3 / step 1: features + OCR for generated carousels of the step640 eval text ablation.

Input : outputs/20261201_085530_imgctr_step640_vs_base_gpu_eval/{base,step640}/samples.jsonl
        (each plan with abl_complete: original images + "_notext" images, same plan/seed/refs).
Output: --out-dir (default tmp/benchmark/carousel_reward/20261001_20261030_feed/ctr_v3/gen_textabl/)
  manifest.json        list of {key, tag, case_id, carousel_id, g, variant(orig|notext), images, rl_ctr}
  vision_l14.npz       key -> (n_img, 768) float32, CLIP-L/14 get_image_features, L2-normalised
                       (same projection as embedding/vision_emb_l14.npz; --device cuda uses fp16 like training)
  case_text_l14.npz    "<carousel_id>|title" / "<carousel_id>|query" -> (768,) like score_carousel.score_ctr
  ocr_lines.jsonl      one row per image, schema of ocr/ocr_lines.jsonl; aweme field = key, idx = image index
CPU friendly (1600+ images): `CUDA_VISIBLE_DEVICES= nice -n 19 python gen_feats.py --threads 16 --ocr-workers 16`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
FEED = REPO / "tmp/benchmark/carousel_reward/20261001_20261030_feed"
EVAL = REPO / "outputs/20261201_085530_imgctr_step640_vs_base_gpu_eval"
sys.path.insert(0, str(REPO / "code/reward"))
sys.path.insert(0, str(REPO / "code/reward/ctr"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_manifest(eval_dir: Path, cases: dict):
    items = []
    for tag in ("base", "step640"):
        f = eval_dir / tag / "samples.jsonl"
        if not f.is_file():
            continue
        for line in open(f):
            r = json.loads(line)
            if not (r.get("complete") and r.get("abl_complete")):
                continue
            imgs, abl = r.get("images") or [], r.get("abl_images") or []
            if not imgs or len(imgs) != len(abl):
                continue
            cid = cases[r["case_id"]]["carousel_id"] if r["case_id"] in cases else r["case_id"]
            for var, lst, ctr in (("orig", imgs, r.get("ctr")), ("notext", abl, r.get("abl_ctr"))):
                items.append({"key": f"{tag}|{r['case_id']}|{r['g']}|{var}", "tag": tag, "case_id": r["case_id"],
                              "carousel_id": cid, "case_idx": r.get("case_idx"), "g": r["g"], "variant": var,
                              "wants_text": r.get("wants_text"),
                              "images": [str(eval_dir / p) for p in lst], "rl_ctr": ctr})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(EVAL))
    ap.add_argument("--cases", default=str(FEED / "image_gen_baseline/cases.json"))
    ap.add_argument("--out-dir", default=str(FEED / "ctr_v3/gen_textabl"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--ocr-workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--items-from", default="", help="render_manifest.json from make_render_manifest.py (use its items)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases_raw = json.load(open(a.cases))
    cases = {k: v for k, v in cases_raw.items()}
    # samples.jsonl case_id is the carousel_id; index cases by carousel_id too
    for v in cases_raw.values():
        cases.setdefault(str(v["carousel_id"]), v)
    if a.items_from:
        items = [it for it in json.load(open(a.items_from))["items"]
                 if all(os.path.isfile(p) and os.path.getsize(p) > 1024 for p in it["images"])]
    else:
        items = build_manifest(Path(a.eval_dir), cases)
    json.dump(items, open(out / "manifest.json", "w"), indent=0)
    log("manifest items", len(items), "images", sum(len(i["images"]) for i in items))

    # ---- OCR first (CPU, multiprocess), reuse prepare_ocr_gpu._ocr_one (same engine + settings)
    if not a.skip_ocr:
        import multiprocessing as mp
        import prepare_ocr_gpu as po
        jobs = [(it["key"], j, p) for it in items for j, p in enumerate(it["images"])]
        done = set()
        of = out / "ocr_lines.jsonl"
        if of.is_file():
            for line in open(of):
                try:
                    r = json.loads(line); done.add((r["aweme"], int(r["idx"])))
                except Exception:
                    pass
        todo = [j for j in jobs if (j[0], j[1]) not in done]
        log("ocr todo", len(todo))
        t0 = time.time()
        with open(of, "a") as fo, mp.Pool(a.ocr_workers, initializer=po._init_worker, initargs=(1,)) as pool:
            for n, rec in enumerate(pool.imap_unordered(po._ocr_one, todo, chunksize=4), 1):
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if n % 200 == 0:
                    fo.flush(); log(f"ocr {n}/{len(todo)} {n/(time.time()-t0):.1f} img/s")
        log("ocr done", f"{time.time()-t0:.0f}s")

    # ---- CLIP features (same code path as score_carousel.score_ctr)
    import torch
    torch.set_num_threads(a.threads)
    import score_carousel as sc
    clip, proc = sc._get_clip(sc.DEFAULT_CTR_CLIP, a.device)
    torch.set_num_threads(a.threads)
    vf = out / "vision_l14.npz"
    vis = {}
    if vf.is_file():
        with np.load(vf) as z:
            vis = {k: z[k] for k in z.files}
    todo = [it for it in items if it["key"] not in vis]
    log("clip todo plans", len(todo), "device", a.device)
    t0 = time.time()
    flat = [(it["key"], p) for it in todo for p in it["images"]]
    feats = {}
    for s in range(0, len(flat), a.batch):
        ch = flat[s:s + a.batch]
        f = sc._clip_image_features(clip, proc, a.device, [p for _, p in ch])
        for (k, _), v in zip(ch, f):
            feats.setdefault(k, []).append(v.astype(np.float32))
        if (s // a.batch) % 10 == 0:
            log(f"clip {s+len(ch)}/{len(flat)} {time.time()-t0:.0f}s")
    for k, v in feats.items():
        vis[k] = np.stack(v)
    np.savez(vf, **vis)
    # case title / query text features (score_ctr: title = case.title or product.name, query = case.query)
    tf = {}
    for cid in sorted({it["carousel_id"] for it in items}):
        if cid not in cases:   # render carousels (not RL eval cases): no case title needed
            continue
        c = cases[cid]
        product = c.get("product") or {}
        if isinstance(product, str):
            product = {}
        title = str(c.get("title") or product.get("name") or "").strip()
        query = str(c.get("query") or "").strip()
        t = sc._clip_text_features(clip, proc, a.device, [title or sc.FEED_QUERY_TOKEN, query or sc.FEED_QUERY_TOKEN])
        tf[f"{cid}|title"], tf[f"{cid}|query"] = t[0], t[1]
    np.savez(out / "case_text_l14.npz", **tf)
    # OCR content features for the rich text head: per image 12-d stats (prepare_ocr_gpu._stats) + CLIP-L/14 text
    # embedding of the OCR text (empty -> zeros), same recipe as ocr/ocr_image_stats.npz + ocr/ocr_emb_l14.npz
    of = out / "ocr_lines.jsonl"
    if of.is_file():
        import prepare_ocr_gpu as po
        recs = {}
        for line in open(of):
            try:
                r = json.loads(line); recs[(r["aweme"], int(r["idx"]))] = r
            except Exception:
                pass
        st, em = {}, {}
        for it in items:
            n = len(it["images"])
            S = np.zeros((n, po.OCR_STATS_DIM), np.float32); E = np.zeros((n, 768), np.float32)
            txt = []
            for j in range(n):
                r = recs.get((it["key"], j))
                if r is not None:
                    S[j] = po._stats(r)
                    if (r.get("text") or "").strip():
                        txt.append((j, r["text"].strip()))
            if txt:
                f = sc._clip_text_features(clip, proc, a.device, [t for _, t in txt])
                for (j, _), v in zip(txt, f):
                    E[j] = v
            st[it["key"]], em[it["key"]] = S, E
        np.savez(out / "ocr_image_stats.npz", **st)
        np.savez(out / "ocr_emb_l14.npz", **em)
        log("ocr feats", len(st))
    json.dump({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_items": len(items), "device": a.device,
               "clip": sc.DEFAULT_CTR_CLIP, "secs_clip": round(time.time() - t0, 1)},
              open(out / "done.json", "w"))
    log("ALL_DONE")


if __name__ == "__main__":
    main()
