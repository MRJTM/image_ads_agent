#!/usr/bin/env python3
"""预计算 plan RM 结构实验（S1/S2/S3）的文本特征：每段文本的 pooled 向量 + token 级 last_hidden_state。

每个 carousel（plan_infer_en，英文）拆成以下文本段，各自独立编码：
  title   : carousel_meta.title（广告标题，原语言）
  query   : revgen 生成的搜索 query
  product : 落地页解析 page.product 的 name / brand / description / selling_points（RL case 用的同一份 url_parse）
  plan    : 整段 plan 文本（S1/S2 都按一段处理）
  prompts : 每张图的 image prompt，按 img 序号，最多 8 个

encoder：
  clip : CLIP-B/32 文本塔，max_len 77；pooled = get_text_features（EOS 投影），token = last_hidden_state（512）
  qwen : Qwen3-Embedding-0.6B，max_len 512；pooled = 末 token（右填充下取 len-1），token = last_hidden_state（1024）
全局按文本去重。产物写节点本地盘（体积大），只有 index/records/meta 这类小文件可以拷回共享盘：
  <out>/<enc>/pooled.npy     (N_text, D) float16，L2 归一化
  <out>/<enc>/tokens.f16     (N_tok, D) float16 memmap（原始 hidden，不归一化）
  <out>/<enc>/offsets.npy    (N_text+1,) int64
  <out>/<enc>/meta.json
  <out>/texts.json           去重文本表（两个 encoder 共用同一 id）
  <out>/index.json           cid -> {title, query, product, plan, prompts:[...]}（文本 id）

  CUDA_VISIBLE_DEVICES=0 python cache_plan_tokens.py --enc clip --out /mnt/local/localcache00/plan_rm_arch_cv/feats
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
FEED = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
CKPT = os.environ.get("PLAN_RM_CKPT", "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models")
ENC = {
    "clip": {"path": os.path.join(CKPT, "openai/clip-vit-base-patch32"), "max_len": 77},
    "qwen": {"path": os.path.join(CKPT, "Qwen/Qwen3-Embedding-0.6B"), "max_len": 512},
}
MAX_PROMPTS = 8
EMPTY = "[none]"


def product_text(rec):
    p = ((rec.get("page") or {}).get("product")) or {}
    parts = []
    if p.get("name"):
        parts.append(f"Product: {p['name']}")
    if p.get("brand"):
        parts.append(f"Brand: {p['brand']}")
    if p.get("description"):
        parts.append(f"Description: {p['description']}")
    sp = [str(s) for s in (p.get("selling_points") or []) if s]
    if sp:
        parts.append("Selling points: " + "; ".join(sp[:6]))
    return ". ".join(parts) if parts else EMPTY


def build_index(plan_dir, out):
    from concurrent.futures import ThreadPoolExecutor
    files = sorted(glob.glob(os.path.join(plan_dir, "*.json")))

    def rd(f):
        try:
            return json.load(open(f))
        except Exception:
            return None

    with ThreadPoolExecutor(32) as ex:
        recs = [r for r in ex.map(rd, files) if r]
    texts, tid = [], {}

    def gid(t):
        t = (t or "").strip() or EMPTY
        if t not in tid:
            tid[t] = len(texts)
            texts.append(t)
        return tid[t]

    index = {}
    n_prod = 0
    for r in recs:
        imgs = r.get("imgs") or {}
        prompts = []
        for k in sorted(imgs, key=lambda s: (len(s), s)):
            p = str((imgs[k] or {}).get("prompt") or "").strip()
            if p:
                prompts.append(p)
        prompts = prompts[:MAX_PROMPTS]
        pt = product_text(r)
        n_prod += pt != EMPTY
        index[str(r["carousel_id"])] = {
            "title": gid((r.get("carousel_meta") or {}).get("title")),
            "query": gid(r.get("query")),
            "product": gid(pt),
            "plan": gid(r.get("plan")),
            "prompts": [gid(p) for p in prompts] or [gid(EMPTY)],
        }
    os.makedirs(out, exist_ok=True)
    json.dump(texts, open(os.path.join(out, "texts.json"), "w"), ensure_ascii=False)
    json.dump(index, open(os.path.join(out, "index.json"), "w"))
    print(f"[index] recs={len(recs)} uniq_texts={len(texts)} with_product={n_prod}", flush=True)
    return texts, index


def encode(enc, texts, out, budget):
    import torch
    from transformers import AutoTokenizer
    sp = ENC[enc]
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(sp["path"])
    tok.padding_side = "right"
    if enc == "clip":
        sys.path.insert(0, HERE)
        from encoders import _load_text_tower
        model, proj = _load_text_tower(sp["path"], "clip")
        model = model.to(dev).half().eval()
        proj = proj.to(dev).half()
        D = model.config.hidden_size
    else:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(sp["path"], dtype=torch.bfloat16).to(dev).eval()
        proj = None
        D = model.config.hidden_size
    ids = tok(texts, truncation=True, max_length=sp["max_len"])["input_ids"]
    lens = np.array([len(x) for x in ids], dtype=np.int64)
    offsets = np.zeros(len(texts) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    d = os.path.join(out, enc)
    os.makedirs(d, exist_ok=True)
    tokmm = np.lib.format.open_memmap(os.path.join(d, "tokens.npy"), mode="w+", dtype=np.float16,
                                      shape=(int(offsets[-1]), D))
    pooled = np.zeros((len(texts), proj.shape[0] if proj is not None else D), dtype=np.float16)
    order = np.argsort(lens, kind="stable")
    t0 = time.time()
    i = 0
    nb = 0
    while i < len(order):
        L = lens[order[i]]
        j = i
        while j < len(order) and lens[order[j]] * (j - i + 1) <= budget:
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        ml = int(lens[idx].max())
        inp = np.full((len(idx), ml), tok.pad_token_id or 0, dtype=np.int64)
        att = np.zeros((len(idx), ml), dtype=np.int64)
        for r, k in enumerate(idx):
            inp[r, : lens[k]] = ids[k]
            att[r, : lens[k]] = 1
        inp_t = torch.from_numpy(inp).to(dev)
        att_t = torch.from_numpy(att).to(dev)
        with torch.inference_mode():
            o = model(input_ids=inp_t, attention_mask=att_t)
            hs = o.last_hidden_state
            if enc == "clip":
                pv = o.pooler_output @ proj.t()
            else:
                pv = hs[torch.arange(len(idx), device=dev), att_t.sum(1) - 1]
            pv = pv.float()
            pv = pv / pv.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        hs = hs.float().cpu().numpy().astype(np.float16)
        pooled[idx] = pv.cpu().numpy().astype(np.float16)
        for r, k in enumerate(idx):
            tokmm[offsets[k]: offsets[k + 1]] = hs[r, : lens[k]]
        i = j
        nb += 1
        if nb % 200 == 0:
            print(f"  [{enc}] {i}/{len(order)} texts  {time.time() - t0:.0f}s", flush=True)
    tokmm.flush()
    del tokmm
    np.save(os.path.join(d, "pooled.npy"), pooled)
    np.save(os.path.join(d, "offsets.npy"), offsets)
    meta = {"enc": enc, "path": sp["path"], "max_len": sp["max_len"], "dim": int(D),
            "pooled_dim": int(pooled.shape[1]), "n_texts": len(texts), "n_tokens": int(offsets[-1]),
            "len_p50_p90_p99_max": [int(np.percentile(lens, q)) for q in (50, 90, 99)] + [int(lens.max())],
            "n_truncated": int((lens >= sp["max_len"]).sum()),
            "pooling": "EOS 投影 (get_text_features)" if enc == "clip" else "last token (right pad, len-1)",
            "token_dtype": "float16", "secs": round(time.time() - t0, 1),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print("ENC_DONE", json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", choices=list(ENC), required=True)
    ap.add_argument("--out", default="/mnt/local/localcache00/plan_rm_arch_cv/feats")
    ap.add_argument("--plan-dir", default=os.path.join(FEED, "plan_infer_en"))
    ap.add_argument("--budget", type=int, default=65536, help="每个 batch 的 max_len×条数 上限")
    a = ap.parse_args()
    ip = os.path.join(a.out, "index.json")
    if os.path.exists(ip):
        texts = json.load(open(os.path.join(a.out, "texts.json")))
        print(f"[index] reuse {len(texts)} texts", flush=True)
    else:
        texts, _ = build_index(a.plan_dir, a.out)
    encode(a.enc, texts, a.out, a.budget)


if __name__ == "__main__":
    main()
