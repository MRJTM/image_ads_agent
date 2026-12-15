#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「unit -> 图数」缓存（`nimg_units.npy`），供 `seg_auc.py` 分段用。

口径（与冻结视觉包一致，**不是** image_urls 的条数）：
  图数 = 该 unit 的 aweme 在视觉特征 npz 里的行数（`vision_pooled.npz` 的 `(n, 1152)` 第一维，
  已按 `MAX_IMAGES=8` 截断）；视觉 npz 里没有这个 aweme 时回退 `--default 1`。
  这与训练时 `V5Data.n_img = vision.n_slot / max_n` 的槽数来源一致。

实现上不逐个 `npz[key]` 取数组（FUSE 上 79k 次 seek 很慢），而是并行整文件读进内存后
从 zip 中央目录的 `file_size` 直接算行数：`n = (file_size - 128) / (dim * itemsize)`。
实测与历史 `/tmp/nimg_units.npy` **逐位相同**（105,307 个 unit，0 mismatch）。

用法：
  python3 code/reward/ctr/tools/build_nimg_cache.py \
      --out tmp/benchmark/20260809_20261129_feed/feature/20261211_img_siglip384/nimg_units.npy
  python3 code/reward/ctr/tools/build_nimg_cache.py --out /tmp/nimg_units.npy --verify /tmp/nimg_units.npy
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "tmp/benchmark/20260809_20261129_feed")
DEFAULT_UNITS = os.path.join(DATA, "base_data/labels_v2_units.csv")
DEFAULT_VISION = os.path.join(DATA, "feature/20261211_img_siglip384/vision_pooled.npz")
NPY_HEADER = 128          # .npy v1 头长度（(n,dim) float16 固定这个长度）


def read_bytes(path, workers=16, min_bytes=32 << 20):
    """整文件读进内存；大文件按 workers 段并行 pread（bytenas FUSE 单流只有 ~5 MB/s）。"""
    size = os.path.getsize(path)
    if size < min_bytes or workers <= 1:
        with open(path, "rb") as f:
            return f.read()
    k = max(1, min(int(workers), size // (4 << 20)))
    fd = os.open(path, os.O_RDONLY)
    parts = [None] * k

    def rd(i):
        lo, hi = size * i // k, size * (i + 1) // k
        buf = bytearray()
        while len(buf) < hi - lo:
            chunk = os.pread(fd, hi - lo - len(buf), lo + len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return i, bytes(buf)

    try:
        with ThreadPoolExecutor(k) as ex:
            for i, part in ex.map(rd, range(k)):
                parts[i] = part
    finally:
        os.close(fd)
    return b"".join(parts)


def npz_row_counts(path, dim, itemsize, workers=16):
    """{aweme: n_rows}；只读 zip 中央目录，不解压数组。"""
    blob = read_bytes(path, workers)
    zf = zipfile.ZipFile(io.BytesIO(blob))
    rowbytes = int(dim) * int(itemsize)
    out = {}
    for info in zf.infolist():
        name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
        rem = int(info.file_size) - NPY_HEADER
        if rem < 0 or rem % rowbytes:
            raise ValueError(f"{path}:{name} 的 file_size={info.file_size} 不能按 {rowbytes} 字节/行整除；"
                             "确认 dim/itemsize 是否与 npz 一致")
        out[name] = rem // rowbytes
    return out


def load_units(path):
    """[(unit, aweme)]，按 unit 行号排序；images_urls 里有内嵌换行，必须走 csv 解析而不是按行切。"""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append((int(r["unit"]), str(r["aweme"]).strip()))
    out.sort()
    if [u for u, _ in out] != list(range(len(out))):
        raise ValueError(f"{path}: unit 列不是 0..n-1 连续")
    return out


def main():
    ap = argparse.ArgumentParser(description="由视觉特征 npz 生成 unit -> n_img 缓存")
    ap.add_argument("--units", default=DEFAULT_UNITS)
    ap.add_argument("--vision-npz", default=DEFAULT_VISION)
    ap.add_argument("--dim", type=int, default=1152, help="视觉特征宽度（siglip384=1152，clipL14=768）")
    ap.add_argument("--itemsize", type=int, default=2, help="dtype 字节数（fp16=2）")
    ap.add_argument("--default", type=int, default=1, help="视觉 npz 里缺该 aweme 时的回退图数")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", default="", help="与已有 npy 逐位对比（可选）")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    units = load_units(a.units)
    counts = npz_row_counts(a.vision_npz, a.dim, a.itemsize, a.workers)
    out = np.zeros(len(units), np.int16)
    miss = 0
    for i, (_, aweme) in enumerate(units):
        n = counts.get(aweme)
        if n is None:
            miss += 1
            n = int(a.default)
        out[i] = min(int(n), 8)          # n_img 只到 8 槽
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.save(a.out, out)
    dist = np.bincount(out.astype(np.int64), minlength=9)
    print(f"[nimg] units={len(units)} vision_keys={len(counts)} missing_aweme={miss} -> {a.out}")
    print(f"[nimg] n_img 分布 0..8: {dist.tolist()}")
    if a.verify:
        ref = np.load(a.verify)
        eq = ref.shape == out.shape and np.array_equal(ref, out)
        print(f"[nimg] verify {a.verify}: array_equal={eq}"
              + ("" if eq else f" mismatch={int((ref != out).sum()) if ref.shape == out.shape else 'shape'}"))
        if not eq:
            sys.exit(1)


if __name__ == "__main__":
    main()