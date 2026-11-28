"""E2-lite：用 OpenCV 形态学检测「图内文字区域」，输出布局统计（不需要 OCR 引擎）。

每个 carousel 输出 2×5 = 10 维（多图均值 + 首图）：
  文字框数量、文字面积占比、最大框高度占比、平均框高度占比、是否存在大字（高度占比>8%）

产物：tmp/cache/data/text_layout.npz
"""

import argparse
import os

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG_DIR = os.path.join(REPO_ROOT, "tmp/cache/data/images")
OUT = os.path.join(REPO_ROOT, "tmp/cache/data/text_layout.npz")
TEXT_LAYOUT_DIM = 10
SIZE = 512


def _one_image(path):
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = SIZE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas, heights = [], []
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw < 12 or ch < 6:
            continue
        ar = cw / max(1, ch)
        if ar < 1.2 or ar > 20:      # 文字行通常是扁长形
            continue
        if cw * ch > 0.6 * W * H:    # 整图框不算
            continue
        areas.append(cw * ch)
        heights.append(ch / H)
    if not heights:
        return np.zeros(5, dtype=np.float32)
    return np.array([
        len(heights),
        sum(areas) / (W * H),
        max(heights),
        float(np.mean(heights)),
        1.0 if max(heights) > 0.08 else 0.0,
    ], dtype=np.float32)


def _one(aweme_id):
    d = os.path.join(IMG_DIR, str(aweme_id))
    if not os.path.isdir(d):
        return None
    files = sorted((f for f in os.listdir(d) if f.endswith(".jpg")),
                   key=lambda x: int(x.split(".")[0]))[:8]
    vecs = [v for v in (_one_image(os.path.join(d, f)) for f in files) if v is not None]
    if not vecs:
        return None
    arr = np.stack(vecs)
    return str(aweme_id), np.concatenate([arr.mean(0), arr[0]]).astype(np.float16)


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    with np.load(os.path.join(REPO_ROOT, "tmp/cache/data/vision_emb.npz")) as z:
        ids = list(z.files)
    print(f"[text] {len(ids)} carousels", flush=True)
    out = {}
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, ids, chunksize=64)):
            if r:
                out[r[0]] = r[1]
            if (i + 1) % 5000 == 0:
                print(f"[text] {i+1}/{len(ids)}", flush=True)
    np.savez(OUT, **out)
    print(f"[text] saved {len(out)} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
