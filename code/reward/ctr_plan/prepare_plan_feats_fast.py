#!/usr/bin/env python3
"""prepare_plan_feats.py 的健壮版：单进程批量编码 + 周期性落盘。

原版的问题（2026-11-24 过夜跑）：
  1) 用 mp.Pool(12) 每进程各自加载 CLIP（CPU 上 torch 线程被 _get_clip 锁成 1），
     每条 carousel 单独过一次前向（<=8 段文本），开销几乎全是 padding/调度；
  2) 结果只存在父进程内存里，最后才 np.savez —— 任何一个 worker 死掉
     imap_unordered 就永久挂住，5 小时白跑且一行都没落盘。

本版：所有 chunk 拼成一个大 batch 序列编码（吞吐高一个量级），
每 --save-every 条增量写一次，被打断也能续跑（--resume 复用已有 key）。

用法：python3 code/reward/ctr_plan/prepare_plan_feats_fast.py --out .../plan_emb.npz --threads 32
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
FEED = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
PLAN_DIR = os.path.join(FEED, "plan_infer")
OUT_NPZ = os.path.join(FEED, "plan_emb.npz")

sys.path.insert(0, os.path.join(REPO_ROOT, "code/reward/ctr_plan"))
from prepare_plan_feats import chunks_of  # noqa: E402  同一套切段规则


def log(msg: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_NPZ)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--batch", type=int, default=256, help="每次前向的文本条数（chunk 级）")
    ap.add_argument("--save-every", type=int, default=3000, help="每编码多少条 carousel 落一次盘")
    args = ap.parse_args()

    import torch
    from prepare_data import _get_clip

    m, p, device = _get_clip()
    if device == "cpu":
        torch.set_num_threads(args.threads)
        log(f"torch threads = {torch.get_num_threads()}")

    have: Dict[str, np.ndarray] = {}
    if os.path.exists(args.out):
        with np.load(args.out, allow_pickle=False) as z:
            have = {k: z[k] for k in z.files}

    files = sorted(glob.glob(os.path.join(PLAN_DIR, "*.json")))
    todo: List[tuple] = []

    def load_one(f: str):
        cid = os.path.basename(f)[:-5]
        try:
            rec = json.load(open(f))
        except Exception:
            return None
        ch = chunks_of(rec)
        return (cid, ch) if ch else None

    # 网络盘上 27k 个小文件的读延迟是瓶颈（单线程 ~5 文件/s），用线程池并发读
    from concurrent.futures import ThreadPoolExecutor
    n_read = 0
    with ThreadPoolExecutor(max_workers=32) as ex:
        for res in ex.map(load_one, files, chunksize=16):
            n_read += 1
            if res is not None and res[0] not in have:
                todo.append(res)
            if n_read % 5000 == 0:
                log(f"  读 plan_infer {n_read}/{len(files)}，待编码 {len(todo)}")
    log(f"plan_infer={len(files)} have={len(have)} todo={len(todo)}")
    if not todo:
        sizes = [v.shape[0] for v in have.values()]
        log(f"已全量完成：{len(have)} 条，chunk mean={np.mean(sizes):.2f}")
        return 0

    # 拍平成 (cid_idx, text) 序列
    flat: List[str] = []
    owner: List[int] = []
    for i, (_cid, ch) in enumerate(todo):
        for t in ch:
            flat.append(t)
            owner.append(i)
    log(f"待编码文本 {len(flat)} 段（mean {(len(flat)/len(todo)):.2f} 段/carousel）")

    buf: Dict[int, List[np.ndarray]] = {}
    done = 0
    t0 = time.time()
    kw = dict(return_tensors="pt", padding=True, truncation=True, max_length=64)
    if "siglip" in os.environ.get("CTR_CLIP_MODEL", "").lower():
        kw["padding"] = "max_length"

    def flush_save(force: bool) -> None:
        nonlocal done
        if not force and done == saved[0]:
            return
        arr = dict(have)
        for idx, parts in buf.items():
            if parts:
                arr[todo[idx][0]] = np.stack(parts).astype(np.float16)
        np.savez_compressed(args.out, **arr)
        saved[0] = done
        log(f"  落盘 {len(arr)} 条（本次新增 {done}）")

    saved = [0]
    for s in range(0, len(flat), args.batch):
        batch = flat[s:s + args.batch]
        inputs = p(text=batch, **kw)
        if device != "cpu":
            inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = m.get_text_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        feats = feats.float().cpu().numpy()
        for j, vec in enumerate(feats):
            buf.setdefault(owner[s + j], []).append(vec)
        done = len(buf)
        if done % 2000 < args.batch // 2 or done >= len(todo):
            el = time.time() - t0
            log(f"  进度 {done}/{len(todo)}  {el:.0f}s  ({el/max(done,1)*1000:.1f} ms/条)")
        if done - saved[0] >= args.save_every:
            flush_save(False)

    flush_save(True)
    sizes = [v.shape[0] for v in have.values()]
    log(f"写入 {args.out}: {len(have)} 条，chunk mean={np.mean(sizes):.2f} min={min(sizes)} max={max(sizes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())