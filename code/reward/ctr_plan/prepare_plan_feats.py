#!/usr/bin/env python3
"""把反推出来的 plan / prompt 编成 feature 序列，供 plan-level CTR reward model 训练。

产物：<FEED>/plan_emb.npz，key = carousel_id，value = float16 (N<=8, 512)
      每个 carousel 切成最多 8 段文本（query / plan 句子 / 每张图的 prompt），
      每段用冻结 CLIP 文本塔编码 —— 形状与原来的 vision_emb（(N<=8, 512) 图像特征）
      完全一致，所以 dataset.py / model.py / train.py 一行都不用改，
      只是把"图"换成了"文本段"，AttentionPool 的语义从"给每张图打权重"变成"给每段描述打权重"。

用法：
  python3 code/reward/ctr_plan/prepare_plan_feats.py            # 全量（已生成的 plan_infer）
  python3 code/reward/ctr_plan/prepare_plan_feats.py --workers 16
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
FEED = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
PLAN_DIR = os.path.join(FEED, "plan_infer")
OUT_NPZ = os.path.join(FEED, "plan_emb.npz")
MAX_CHUNKS = 8

sys.path.insert(0, os.path.join(REPO_ROOT, "code/reward/ctr"))


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
# 英文里不该当句末的缩写（先占位再切，避免 "e.g. Foo" / "9 p.m. Start" 被切开）
_EN_ABBR = ("e.g.", "i.e.", "etc.", "vs.", "Mr.", "Mrs.", "Ms.", "Dr.", "St.", "No.",
            "p.m.", "a.m.", "U.S.", "Inc.", "Ltd.", "Co.")


def _split_plan_en(text: str) -> List[str]:
    """英文 plan 按句切分：先按 "; " 切，再按 句末标点 + 空白 + 大写/数字/引号开头 切。

    只有整段不含中文时才走这里，中文路径的行为完全不变。
    """
    prot = text.replace("\r", "\n")
    for a in _EN_ABBR:
        prot = prot.replace(a, a.replace(".", "\x00"))
    parts = []
    # 中文路径按 。；; 切，英文译文常把 "；" 译成 "; "，这里同样切开，句数才与原文可比
    for seg in re.split(r";\s+", prot):
        parts.extend(re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])", seg))
    parts = [p.replace("\x00", ".").strip().rstrip(";").strip() for p in parts]
    parts = [p for p in parts if p]
    return parts or ([text.strip()] if text.strip() else [])


def split_plan(plan: str) -> List[str]:
    plan = plan or ""
    if plan.strip() and not _CJK_RE.search(plan):
        return _split_plan_en(plan)
    parts = [p.strip() for p in re.split(r"[。；;]\s*", plan) if p.strip()]
    return parts or ([plan.strip()] if plan and plan.strip() else [])


def chunks_of(rec: Dict) -> List[str]:
    """query + plan 句子 + 每张图 prompt，最多 8 段。"""
    out: List[str] = []
    q = (rec.get("query") or "").strip()
    if q:
        out.append("search query: " + q)
    out.extend(split_plan(rec.get("plan") or ""))
    for k in sorted((rec.get("imgs") or {}).keys(), key=lambda s: (len(s), s)):
        p = ((rec.get("imgs") or {})[k] or {}).get("prompt") or ""
        p = str(p).strip()
        if p:
            out.append(p)
    if not out:
        return []
    if len(out) > MAX_CHUNKS:                      # 合并末尾几段，避免丢信息
        head = out[: MAX_CHUNKS - 1]
        tail = " ".join(out[MAX_CHUNKS - 1:])
        out = head + [tail]
    return out


def encode_texts(texts: List[str]) -> np.ndarray:
    """用与训练同一套冻结 CLIP 文本塔编码，返回 (N, 512) float16。"""
    import torch
    from prepare_data import _get_clip

    m, p, device = _get_clip()
    name = os.environ.get("CTR_CLIP_MODEL", "")
    kw = dict(return_tensors="pt", padding=True, truncation=True, max_length=64)
    if "siglip" in name.lower():
        kw["padding"] = "max_length"
    inputs = p(text=texts, **kw)
    if device != "cpu":
        inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        feats = m.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.float().cpu().numpy().astype(np.float16)


def _encode_shard(items):
    """子进程入口：给一批 (cid, chunks) 编码。CLIP 在每个进程里各加载一次。"""
    return {cid: encode_texts(ch) for cid, ch in items}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=OUT_NPZ)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(PLAN_DIR, "*.json")))
    if not files:
        print("没有 plan_infer 产物，先跑 revgen.py", file=sys.stderr)
        return 1

    have: Dict[str, np.ndarray] = {}
    if os.path.exists(args.out):
        with np.load(args.out, allow_pickle=False) as z:
            have = {k: z[k] for k in z.files}

    todo = []
    for f in files:
        cid = os.path.basename(f)[:-5]
        if cid in have:
            continue
        try:
            rec = json.load(open(f))
        except Exception:
            continue
        ch = chunks_of(rec)
        if ch:
            todo.append((cid, ch))
    print(f"plan_infer={len(files)} have={len(have)} todo={len(todo)}")

    if args.workers > 1 and len(todo) > 50:
        import multiprocessing as mp
        shards = [todo[i::args.workers] for i in range(args.workers)]
        shards = [sh for sh in shards if sh]
        print(f"并行编码：{len(shards)} 个进程各 {len(shards[0])} 条左右")
        with mp.Pool(len(shards)) as pool:
            for part in pool.imap_unordered(_encode_shard, shards):
                have.update(part)
                print(f"  进度 {len(have)}/{len(todo)}")
    else:
        for i, (cid, ch) in enumerate(todo, 1):
            have[cid] = encode_texts(ch)
            if i % 200 == 0 or i == len(todo):
                print(f"  [{i}/{len(todo)}] {cid} -> {have[cid].shape}")

    np.savez_compressed(args.out, **have)
    sizes = [v.shape[0] for v in have.values()]
    print(f"写入 {args.out}: {len(have)} 条，chunk 数 mean={np.mean(sizes):.2f} min={min(sizes)} max={max(sizes)} dim={have[next(iter(have))].shape[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())