#!/usr/bin/env python3
"""CTR RM v3.1: image/text/OCR features for one feed window pulled by code/data_process/feed_pull/.

Same recipe as the old window (tmp/benchmark/carousel_reward/20261001_20261030_feed/{embedding,ocr}/README.md):
  1. images  carousel_info/carousel_image_urls.json -> prepare_data.download_images (≤8 per carousel, max side 448,
             JPEG q92) into --img-dir (node-local disk; FUSE is too slow for ~100k small files)
  2. vision  prepare_data.encode_vision_gpu (CLIP ViT-L/14, fp16 on GPU, L2, float16) -> embedding/vision_emb_l14.npz
             (CPU fallback prepare_data.encode_vision when no GPU)
  3. text    titles of feed_pairs_all_v2_with_img_url.csv + "[FEED]" -> embedding/text_emb_l14.npz
  4. OCR     prepare_ocr_gpu extract (rapidocr PP-OCRv4, CPU pool) -> ocr/ocr_lines.jsonl, then `features`
             -> ocr/ocr_image_stats.npz + ocr/ocr_emb_l14.npz
Resumable: every step skips what is already on disk. Writes <data-dir>/feats_done.json with counts and timings.

  CTR_CLIP_MODEL=<local clip-vit-large-patch14 snapshot> PYTHONPATH=tmp/pylibs/ocr_py311 \
  python extract_window_feats.py --data-dir tmp/benchmark/carousel_reward/<window>_feed --img-dir /mnt/local/localcache00/ctr_v31_imgs/<window>
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CTR = REPO / "code/reward/ctr"
sys.path.insert(0, str(CTR))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--download-workers", type=int, default=32)
    ap.add_argument("--ocr-workers", type=int, default=32)
    ap.add_argument("--exclude-npz", default="", help="vision npz(s) whose awemes already have features (comma list);"
                    " those carousels are not downloaded/encoded/OCRed again (the merge takes them from that window)")
    ap.add_argument("--skip", default="", help="comma list of steps to skip: images,vision,text,ocr,ocrfeat")
    a = ap.parse_args()
    D = Path(a.data_dir).resolve()
    skip = set(filter(None, a.skip.split(",")))
    os.environ.setdefault("CTR_CLIP_MODEL", next(iter(sorted(glob.glob(
        "/mnt/bn/genai-global-apply-ml/zhijie/hf_cache/hub/models--openai--clip-vit-large-patch14/snapshots/*/"))), ""))
    import prepare_data as PD
    t = {}
    urls = json.load(open(D / "carousel_info/carousel_image_urls.json"))
    n_all = len(urls)
    if a.exclude_npz:
        import numpy as np
        have = set()
        for f in a.exclude_npz.split(","):
            with np.load(f) as z:
                have |= set(z.files)
        urls = {k: v for k, v in urls.items() if k not in have}
    log("carousels with urls", n_all, "to extract", len(urls), "clip", os.environ["CTR_CLIP_MODEL"])
    (D / "embedding").mkdir(exist_ok=True)
    (D / "ocr").mkdir(exist_ok=True)
    t0 = time.time()
    if "images" not in skip:
        PD.download_images(urls, a.img_dir, workers=a.download_workers)
    t["images_s"] = round(time.time() - t0, 1); t0 = time.time()
    if "vision" not in skip:
        import torch
        out = str(D / "embedding/vision_emb_l14.npz")
        if torch.cuda.is_available():
            PD.encode_vision_gpu(urls, a.img_dir, out)
        else:
            PD.encode_vision(urls, a.img_dir, out)
    t["vision_s"] = round(time.time() - t0, 1); t0 = time.time()
    if "text" not in skip:
        titles = {"[FEED]"}
        for r in csv.DictReader(open(D / "feed_pairs_all_v2_with_img_url.csv", encoding="utf-8-sig")):
            for s in "ab":
                titles.add((r.get(f"title_{s}") or "").strip() or "[FEED]")
        PD.encode_text(sorted(titles), str(D / "embedding/text_emb_l14.npz"))
    t["text_s"] = round(time.time() - t0, 1); t0 = time.time()
    py = sys.executable
    if "ocr" not in skip:
        subprocess.run([py, str(CTR / "prepare_ocr_gpu.py"), "extract", "--images-dir", a.img_dir,
                        "--out-jsonl", str(D / "ocr/ocr_lines.jsonl"),
                        "--pairs-csv", str(D / "feed_pairs_all_v2_with_img_url.csv"),
                        "--workers", str(a.ocr_workers), "--threads", "1"], check=True)
    t["ocr_s"] = round(time.time() - t0, 1); t0 = time.time()
    if "ocrfeat" not in skip:
        subprocess.run([py, str(CTR / "prepare_ocr_gpu.py"), "features", "--ocr-jsonl", str(D / "ocr/ocr_lines.jsonl"),
                        "--out-dir", str(D / "ocr"), "--model", os.environ["CTR_CLIP_MODEL"],
                        "--images-dir", a.img_dir], check=True)
    t["ocrfeat_s"] = round(time.time() - t0, 1)
    import numpy as np
    n_vis = 0
    if (D / "embedding/vision_emb_l14.npz").is_file():
        with np.load(D / "embedding/vision_emb_l14.npz") as z:
            n_vis = len(z.files)
    n_ocr = sum(1 for _ in open(D / "ocr/ocr_lines.jsonl")) if (D / "ocr/ocr_lines.jsonl").is_file() else 0
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_url_carousels": n_all, "n_extracted": len(urls),
            "excluded_from": a.exclude_npz, "n_vision": n_vis,
            "n_ocr_images": n_ocr, "img_dir": a.img_dir, "clip": os.environ["CTR_CLIP_MODEL"], **t}
    json.dump(done, open(D / "feats_done.json", "w"), indent=1)
    log("FEATS_DONE", json.dumps(done))


if __name__ == "__main__":
    main()
