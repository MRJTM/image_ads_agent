#!/usr/bin/env python3
"""用 plan 粒度 CTR reward model 给「plan + 逐图 prompt」打分（不需要图片）。

默认模型：tmp/output/20261125_022602_plan_ctr20_adapter（严格 holdout 最好的 plan 版）

单条：
  python3 code/reward/ctr/inference/score_plan.py \
      --query "custom dog muzzle" \
      --plan "轮播图共6张，展示口套配色与绑带定制" \
      --prompt "Vertical action shot of a dog wearing an off-white basket muzzle" \
      --prompt "Side angle shot of a pitbull in a khaki basket muzzle"

批量（jsonl，每行 {carousel_id, query, plan, imgs:{img1:{prompt}}, fields:{brand:..}}）：
  python3 code/reward/ctr/inference/score_plan.py --jsonl in.jsonl --out scores.jsonl

输出：logit 分数（同一 campaign/同一广告内比较才有意义；越大越可能 CTR 高）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
DEFAULT_CKPT = os.path.join(REPO, "tmp/output/20261125_022602_plan_ctr20_adapter/ckpt.pt")

from code.reward.ctr.data.dataset import CAT_FIELDS, COL, MAX_IMAGES, FEED_QUERY_TOKEN  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402
from code.reward.ctr.data.prepare_plan_feats import chunks_of, encode_texts  # noqa: E402


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu")
    sd = {k.replace("vision_pool.", "vision_enc.pool.") if k.startswith("vision_pool.") else k: v
          for k, v in ck["model"].items()}
    # 结构参数从 ckpt 推断（早期 run 的 settings 里没有）
    vk = next((k for k in sd if k.startswith("vision_enc.pool.score.0.weight")), None)
    vdim = sd[vk].shape[1] if vk else 512
    tk = "title_proj.weight" if "title_proj.weight" in sd else None
    tdim = sd[tk].shape[1] if tk else vdim
    arch = "transformer" if any(k.startswith("vision_enc.blocks.") for k in sd) else "pool"
    adapter = any(k.startswith(("adapter.", "fusion_adapter.")) for k in sd)
    model = CTRRewardModelV1(struct_dim=ck["struct_dim"], vision_dim=vdim, text_dim=tdim,
                           vision_arch=arch, adapter=adapter)
    miss, unexp = model.load_state_dict(sd, strict=False)
    if miss or unexp:
        raise SystemExit(f"ckpt 结构与代码不匹配: missing={list(miss)[:4]} unexpected={list(unexp)[:4]}")
    model.eval()
    return model, ck["vocab"], ck["struct_dim"], tdim


def struct_vec(rec, vocab, struct_dim):
    vec = []
    fields = rec.get("fields") or {}
    for name, dim in CAT_FIELDS:
        key = str(fields.get(name, "__MISSING__")).strip() or "__MISSING__"
        idx = vocab[name].get(key, 0)
        one = np.zeros(dim, dtype=np.float32)
        one[idx % dim] = 1.0
        vec.append(one)
    n_img = min(len(rec.get("imgs") or {}), MAX_IMAGES) / MAX_IMAGES
    vec.append(np.array([n_img, 0.0], dtype=np.float32))     # [图数占比, 创龄]（新 plan 无创龄）
    v = np.concatenate(vec)
    if v.shape[0] < struct_dim:                               # 兼容 image_stats/ocr 的额外维度
        v = np.concatenate([v, np.zeros(struct_dim - v.shape[0], dtype=np.float32)])
    return v[:struct_dim]


def score_one(model, vocab, struct_dim, tdim, rec):
    chunks = chunks_of(rec)
    if not chunks:
        raise SystemExit(f"{rec.get('carousel_id')}: plan/prompt 全空，无法打分")
    emb = np.asarray(encode_texts(chunks), dtype=np.float32)
    n = min(len(emb), MAX_IMAGES)
    vis = np.zeros((MAX_IMAGES, emb.shape[1]), dtype=np.float32)
    vis[:n] = emb[:n]
    mask = np.zeros(MAX_IMAGES, dtype=bool)
    mask[:n] = True

    def text_of(s):
        s = (s or "").strip()
        if not s:
            return np.zeros(tdim, dtype=np.float32)
        e = np.asarray(encode_texts([s]), dtype=np.float32)[0]
        return e if e.shape[0] == tdim else np.zeros(tdim, dtype=np.float32)

    t = text_of(rec.get("title") or rec.get("query"))
    q = text_of(rec.get("query"))
    st = struct_vec(rec, vocab, struct_dim)
    with torch.no_grad():
        out = model.score(torch.from_numpy(vis[None]), torch.from_numpy(mask[None]),
                          torch.from_numpy(t[None]), torch.from_numpy(q[None]),
                          torch.from_numpy(st[None]))
    return float(out.view(-1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--query", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--prompt", action="append", default=[])
    ap.add_argument("--jsonl", help="批量输入，每行一个 plan 记录")
    ap.add_argument("--out", help="批量输出 jsonl")
    args = ap.parse_args()

    model, vocab, struct_dim, tdim = load_ckpt(args.ckpt)
    print(f"[ckpt] {os.path.relpath(args.ckpt, REPO)} struct_dim={struct_dim}", file=sys.stderr)

    if args.jsonl:
        rows = [json.loads(ln) for ln in open(args.jsonl) if ln.strip()]
        out = []
        for r in rows:
            s = score_one(model, vocab, struct_dim, tdim, r)
            out.append({"carousel_id": r.get("carousel_id"), "score": s})
        if args.out:
            with open(args.out, "w") as f:
                for o in out:
                    f.write(json.dumps(o, ensure_ascii=False) + "\n")
        print(json.dumps({"n": len(out), "score_min": min(o["score"] for o in out),
                          "score_max": max(o["score"] for o in out)}, ensure_ascii=False))
        return

    rec = {"query": args.query, "plan": args.plan,
           "imgs": {f"img{i+1}": {"prompt": p} for i, p in enumerate(args.prompt)}}
    print(f"{score_one(model, vocab, struct_dim, tdim, rec):.4f}")


if __name__ == "__main__":
    main()