#!/usr/bin/env python3
"""任务 F 阶段 A：渲染图的 vision_emb_l14，流程与 I0 特征完全相同（直接调用 prepare_data.encode_vision_gpu：
CLIP ViT-L/14、CLIPProcessor 224 resize+center crop、fp16 前向、L2 归一化、float16）。

encode_vision_gpu 按 <img_dir>/<key>/<idx>.jpg 找图；这里给每个 (carousel, render seed) 建一个
<cid>__s<seed_idx>/ 目录，<idx>.jpg 软链到对应 PNG（PIL 按内容识别格式），idx = plan 图序（img1→0）。
另外抽 --check-n 个真实 carousel 重新编码，与 embedding/vision_emb_l14.npz 比余弦，验证流程一致。

  CTR_CLIP_MODEL=<l14 路径> python flux_consist_feat.py --manifest M --render-root R --work W --out NPZ
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
from code.reward.ctr.data import prepare_data as PD  # noqa: E402

FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
REAL_IMG = os.path.join(REPO, "tmp/cache/data/images")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--render-root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-n", type=int, default=64)
    ap.add_argument("--check-out", required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    link_root = os.path.join(a.work, "links")
    keys = {}
    for j in man["jobs"]:
        png = os.path.join(a.render_root, j["carousel_id"], f"{j['key']}_s{j['seed_idx']}.png")
        if not os.path.isfile(png):
            continue
        k = f"{j['carousel_id']}__s{j['seed_idx']}"
        d = os.path.join(link_root, k)
        os.makedirs(d, exist_ok=True)
        idx = int("".join(ch for ch in j["key"] if ch.isdigit())) - 1
        lk = os.path.join(d, f"{idx}.jpg")
        if not os.path.lexists(lk):
            os.symlink(png, lk)
        keys[k] = 1
    print(f"[feat] {len(keys)} render sets", flush=True)
    if os.path.exists(a.out):
        os.remove(a.out)
    PD.encode_vision_gpu(keys, link_root, a.out)

    # 流程一致性校验：真实图重新编码 vs 已存 l14
    vis = np.load(os.path.join(FEED, "feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz"))
    cids = sorted({c for x in man["campaigns"] for c in x["carousels"]})
    cids = [c for c in cids if PD._aweme_image_paths(c, REAL_IMG) and c in vis.files]
    random.Random(0).shuffle(cids)
    cids = cids[:a.check_n]
    chk_npz = os.path.join(a.work, "real_recheck.npz")
    if os.path.exists(chk_npz):
        os.remove(chk_npz)
    got = PD.encode_vision_gpu({c: 1 for c in cids}, REAL_IMG, chk_npz)
    cos = []
    for c in cids:
        if c not in got:
            continue
        x, y = got[c].astype(np.float32), vis[c].astype(np.float32)
        n = min(len(x), len(y))
        cos += list((x[:n] * y[:n]).sum(-1))
    res = {"n_carousels": len(cids), "n_images": len(cos), "cos_mean": float(np.mean(cos)) if cos else None,
           "cos_min": float(np.min(cos)) if cos else None}
    json.dump(res, open(a.check_out, "w"), indent=1)
    print("[check]", res, flush=True)


if __name__ == "__main__":
    main()
