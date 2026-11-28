"""E3：离线计算图集的低层图像统计特征（不依赖模型，CPU 即可）。

每个 carousel 输出 2×7 = 14 维：
  多图均值(7) + 首图(7)
统计量：亮度、对比度、饱和度、色彩丰富度、清晰度(拉普拉斯方差)、宽高比、边缘密度

产物：tmp/cache/data/image_stats.npz（key=aweme_id）
"""

import argparse
import os

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG_DIR = os.path.join(REPO_ROOT, "tmp/cache/data/images")
OUT = os.path.join(REPO_ROOT, "tmp/cache/data/image_stats.npz")
SIZE = 256


def _stats(path):
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    im = im.resize((SIZE, SIZE), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / (mx + 1e-6), 0).mean()
    gray = (0.299 * r + 0.587 * g + 0.114 * b)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    lap = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
    rg, yb = r - g, 0.5 * (r + g) - b
    colorfulness = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return np.array([
        float(gray.mean()),          # 亮度
        float(gray.std()),           # 对比度
        float(sat),                  # 饱和度
        float(colorfulness),         # 色彩丰富度
        float(lap.mean()),           # 清晰度
        float(w / max(1, h)),        # 宽高比
        float(gx + gy),              # 边缘密度
    ], dtype=np.float32)


def _one(aweme_id):
    d = os.path.join(IMG_DIR, str(aweme_id))
    if not os.path.isdir(d):
        return None
    files = sorted((f for f in os.listdir(d) if f.endswith(".jpg")),
                   key=lambda x: int(x.split(".")[0]))[:8]
    vecs = [_stats(os.path.join(d, f)) for f in files]
    vecs = [v for v in vecs if v is not None]
    if not vecs:
        return None
    arr = np.stack(vecs)
    return str(aweme_id), np.concatenate([arr.mean(0), arr[0]]).astype(np.float16)


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    with np.load(os.path.join(REPO_ROOT, "tmp/cache/data/vision_emb.npz")) as z:
        ids = list(z.files)
    print(f"[stats] {len(ids)} carousels")
    out = {}
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, ids, chunksize=64)):
            if r:
                out[r[0]] = r[1]
            if (i + 1) % 5000 == 0:
                print(f"[stats] {i + 1}/{len(ids)}")
    np.savez(OUT, **out)
    print(f"[stats] saved {len(out)} -> {OUT}")


if __name__ == "__main__":
    main()
