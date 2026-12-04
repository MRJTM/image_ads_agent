#!/usr/bin/env python3
"""plan 消融特征：保持 chunk 数 / n_img / pool mask 不变，只替换「plan 句子」那几段的向量。

变体（每个 encoder 各一份，写到 tmp/benchmark/.../plan_ablation/plan_emb_<id>_abl_<variant>.npz）：
  shufcamp : plan 段换成同一 campaign 内另一个 carousel 的 plan 段（不够就循环取；campaign 内无可用 donor 时退回全局）
  shufglob : plan 段换成全局随机另一个 carousel 的 plan 段
  ph       : plan 每句换成同长度的中性占位句（中文同字数；英文 --suffix _en 时同词数），重新用该 encoder 编码

每段向量与上下文无关（encoder 对每段独立编码），所以「换向量」= 「换文本后重编码」。
落在第 8 段合并尾段里的 plan 句（仅 >8 段的记录）不动，统计里单列。
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
FEED = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
sys.path.insert(0, HERE)
from prepare_plan_feats import MAX_CHUNKS, chunks_of, split_plan  # noqa: E402
from prepare_plan_feats_multi import load_records  # noqa: E402

NEUTRAL = "这是一段内容中性的占位文字仅用于消融实验不含任何信息"
NEUTRAL_EN = "This is a neutral placeholder sentence used only for the ablation study and has no content"


def plan_positions(rec):
    """返回 chunks_of(rec) 中纯 plan 句子段的下标（不含被合并进尾段的）。"""
    q = 1 if (rec.get("query") or "").strip() else 0
    n_plan = len(split_plan(rec.get("plan") or ""))
    n_raw = q + n_plan + sum(1 for v in (rec.get("imgs") or {}).values() if str((v or {}).get("prompt") or "").strip())
    last_clean = MAX_CHUNKS - 1 if n_raw > MAX_CHUNKS else n_raw   # 下标 < last_clean 的段未被合并
    pos = [q + i for i in range(n_plan) if q + i < last_clean]
    return pos, n_plan - len(pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-dir", default="", help="记录来源（英文版用 .../plan_infer_en）")
    ap.add_argument("--suffix", default="", help="特征文件后缀，如 _en -> plan_emb_E0_en.npz")
    a = ap.parse_args()
    e = a.encoder.upper()
    rng = np.random.default_rng(a.seed)
    with np.load(os.path.join(FEED, f"plan_emb_{e}{a.suffix}.npz")) as z:
        base = {k: z[k] for k in z.files}
    recs = dict(load_records(plan_dir=a.plan_dir or None))
    neutral = NEUTRAL_EN if a.suffix == "_en" else NEUTRAL
    camp_of = {}
    for r in csv.DictReader(open(os.path.join(FEED, "feed_pairs_all_v2_with_img_url.csv"))):
        for s in ("a", "b"):
            camp_of.setdefault(r[f"aweme_{s}"].strip(), str(r["campaign_id"]))

    pos, plan_txt, stats = {}, {}, collections.Counter()
    for cid, emb in base.items():
        rec = recs[cid]
        ch = chunks_of(rec)
        assert len(ch) == len(emb), (cid, len(ch), len(emb))
        p, merged = plan_positions(rec)
        pos[cid] = p
        plan_txt[cid] = [ch[i] for i in p]
        stats["carousel"] += 1
        stats["has_plan_chunk"] += bool(p)
        stats["plan_chunks"] += len(p)
        stats["plan_sent_in_merged_tail"] += merged
    donors = [c for c in base if pos[c]]
    by_camp = collections.defaultdict(list)
    for c in donors:
        by_camp[camp_of.get(c, "?")].append(c)

    def swap(cid, d):
        out = base[cid].copy()
        dv = base[d][pos[d]]
        for j, i in enumerate(pos[cid]):
            out[i] = dv[j % len(dv)]
        return out

    shufcamp, shufglob = {}, {}
    for cid in base:
        if not pos[cid]:
            shufcamp[cid] = shufglob[cid] = base[cid]
            continue
        pool = [c for c in by_camp.get(camp_of.get(cid, "?"), []) if c != cid]
        if pool:
            d = pool[rng.integers(len(pool))]
            stats["shufcamp_in_campaign"] += 1
        else:
            d = cid
            while d == cid:
                d = donors[rng.integers(len(donors))]
            stats["shufcamp_global_fallback"] += 1
        shufcamp[cid] = swap(cid, d)
        g = cid
        while g == cid:
            g = donors[rng.integers(len(donors))]
        shufglob[cid] = swap(cid, g)

    # 占位句：同字数
    from encoders import build_encoder
    def placeholder(t):
        if a.suffix == "_en":   # 英文：同词数（按词循环中性句，不在词中间截断）
            w = neutral.split()
            n = max(1, len(t.split()))
            return " ".join(w[i % len(w)] for i in range(n)) + "."
        return (neutral * (len(t) // len(neutral) + 1))[:len(t)]   # 中文：同字数（原行为）

    ph_text = {cid: [placeholder(t) for t in plan_txt[cid]] for cid in base}
    uniq = sorted({t for v in ph_text.values() for t in v})
    enc = build_encoder(e, device=a.device, batch_size=128)
    E = enc.encode(uniq, token_budget=65536).astype(np.float16)
    emb_of = dict(zip(uniq, E))
    ph = {}
    for cid in base:
        out = base[cid].copy()
        for t, i in zip(ph_text[cid], pos[cid]):
            out[i] = emb_of[t]
        ph[cid] = out

    od = os.path.join(FEED, "plan_ablation")
    os.makedirs(od, exist_ok=True)
    for name, d in (("shufcamp", shufcamp), ("shufglob", shufglob), ("ph", ph)):
        p = os.path.join(od, f"plan_emb_{e}{a.suffix}_abl_{name}.npz")
        np.savez(p[:-4] + ".tmp.npz", **d)
        os.replace(p[:-4] + ".tmp.npz", p)
    stats["placeholder_uniq_texts"] = len(uniq)
    json.dump(dict(stats), open(os.path.join(od, f"plan_emb_{e}{a.suffix}_abl.meta.json"), "w"), indent=2)
    print("ABL_DONE", e, json.dumps(dict(stats)), flush=True)


if __name__ == "__main__":
    main()
