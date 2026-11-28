"""E2：图内文字 OCR 特征（CPU，离线跑一次，产物供训练直接使用）。

每个 carousel 输出：
  - ocr_stats.npz：2×8 = 16 维数值特征（多图均值 + 首图）
      文本框数量、文本面积占比、最大框高度占比、总字符数、
      数字字符占比、是否含百分号、是否含货币符号、平均置信度
  - ocr_texts.json：{aweme_id: 首图文本}（后续可接文本塔）

用法：
  python3 reward/ctr/prepare_ocr.py --workers 16 [--limit 100]
"""

import argparse
import json
import os
import re

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG_DIR = os.path.join(REPO_ROOT, "tmp/cache/data/images")
OUT_NPZ = os.path.join(REPO_ROOT, "tmp/cache/data/ocr_stats.npz")
OUT_JSON = os.path.join(REPO_ROOT, "tmp/cache/data/ocr_texts.json")
OCR_STATS_DIM = 16

_ENGINE = None


def _engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _ENGINE = RapidOCR()
    return _ENGINE


def _ocr_one(path):
    try:
        res, _ = _engine()(path)
    except Exception:
        return None, []
    if not res:
        return np.zeros(8, dtype=np.float32), []
    texts, boxes, scores = [], [], []
    for item in res:
        box, txt, score = item[0], item[1], item[2]
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
        texts.append(txt or "")
        scores.append(float(score))
    try:
        im = Image.open(path)
        W, H = im.size
    except Exception:
        W, H = 1, 1
    areas = [max(0, b[2] - b[0]) * max(0, b[3] - b[1]) for b in boxes]
    heights = [max(0, b[3] - b[1]) / max(1, H) for b in boxes]
    joined = " ".join(texts)
    chars = len(joined.replace(" ", ""))
    digits = sum(c.isdigit() for c in joined)
    has_pct = 1.0 if re.search(r"\d\s*%", joined) else 0.0
    has_cur = 1.0 if re.search(r"[$€£¥₩]|\b(usd|eur|gbp|aud|nzd)\b", joined.lower()) else 0.0
    vec = np.array([
        len(boxes),
        sum(areas) / max(1, W * H),
        max(heights) if heights else 0.0,
        chars,
        digits / max(1, chars),
        has_pct,
        has_cur,
        float(np.mean(scores)) if scores else 0.0,
    ], dtype=np.float32)
    return vec, texts


def _one(aweme_id):
    d = os.path.join(IMG_DIR, str(aweme_id))
    if not os.path.isdir(d):
        return None
    files = sorted((f for f in os.listdir(d) if f.endswith(".jpg")),
                   key=lambda x: int(x.split(".")[0]))[:8]
    vecs, all_text = [], []
    for f in files:
        v, texts = _ocr_one(os.path.join(d, f))
        if v is not None:
            vecs.append(v)
        if texts and not all_text:
            all_text = texts
    if not vecs:
        return None
    arr = np.stack(vecs)
    return str(aweme_id), np.concatenate([arr.mean(0), arr[0]]).astype(np.float16), " ".join(all_text)


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with np.load(os.path.join(REPO_ROOT, "tmp/cache/data/vision_emb.npz")) as z:
        ids = list(z.files)
    if args.limit:
        ids = ids[: args.limit]
    print(f"[ocr] {len(ids)} carousels", flush=True)

    stats, texts = {}, {}
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, ids, chunksize=16)):
            if r:
                stats[r[0]] = r[1]
                texts[r[0]] = r[2]
            if (i + 1) % 2000 == 0:
                print(f"[ocr] {i + 1}/{len(ids)}", flush=True)
    np.savez(OUT_NPZ, **stats)
    with open(OUT_JSON, "w") as f:
        json.dump(texts, f, ensure_ascii=False)
    print(f"[ocr] saved {len(stats)} -> {OUT_NPZ}", flush=True)


if __name__ == "__main__":
    main()
