#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文本侧 T0-a 现状审计（视觉冻结 `ctr_v5_vision_dual_siglip384`，本轮不训练）。

审计内容（按 train / val / test 分列）：
  1. plan / OCR / title 覆盖率（aweme 级与 unit 级）；OCR 无字图占比；
  2. 长度分布（plan token / OCR token / plan chunk / 有字图数）的分位数与直方图；
  3. 路径 A（frozen Qwen3-VL 表，151936×4096）的词表命中：全表命中率 + train 观测词表对 val/test 的覆盖；
  4. 路径 C（train-only 紧凑词表，min_freq=5）的 OOV 率；
  5. 三个输入臂实际加载的文本分支（直接实例化 `V5Config` 读开关）；
  6. T0-b 长度混杂（调用 `length_confound.py`，输出三段 AUC / Spearman / 长度差分档）。

输出：`--json`（机器可读）+ `--markdown`（报告正文）。单进程 CPU，实测 < 3 分钟。

用法：
  python3 code/reward/ctr/tools/audit_text_v5.py \
      --scores-dir tmp/output/20261212_ctr_v5_vision_best \
      --json   shared_context/code_dev/20261212_HHMMSS_img_text_audit.json \
      --markdown shared_context/code_dev/20261212_HHMMSS_img_text_audit.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                       # .../ctr/tools
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))   # .../image_ads_agent
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from code.reward.ctr.tools.length_confound import (  # noqa: E402
    DATA, DEFAULT_OCR_FEATS, DEFAULT_PLAN_NPZ, DEFAULT_SPLIT_DIR, DEFAULT_TOKENS, DEFAULT_UNITS,
    DEFAULT_VISION_NPZ, analyze, build_unit_features, load_ocr_text_img_counts, load_token_lengths,
    load_units, npz_row_counts, read_bytes, split_unit_sets, to_markdown as length_md,
)

OCR_META = os.path.join(DATA, "feature/20261205_ocr_rapidocr/meta.json")
OCR_LINES = os.path.join(DATA, "feature/20261205_ocr_rapidocr/ocr_lines.jsonl")
TITLE_NPZ = os.path.join(DATA, "feature/20261205_text_embedding_clip-L14/text_emb_l14.npz")
PLAN_DIR = os.path.join(DATA, "feature/20261204_plan_infer_gemini-3.8-flash")
FEED_TITLE = "[FEED]"
MISSING = frozenset(("", "__null__", "__missing__", "null", "none", "nan", "n/a"))


def _pct(x, n):
    return float(x) / float(n) if n else float("nan")


def _q(a, qs=(50, 90, 99)):
    a = np.asarray(a)
    if not len(a):
        return {}
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max())}


def _hist(a, edges):
    a = np.asarray(a)
    cnt, _ = np.histogram(np.clip(a, edges[0], edges[-1]), bins=edges)
    n = max(1, len(a))
    return {"edges": [float(x) for x in edges], "counts": [int(x) for x in cnt],
            "pct": [round(float(x) / n, 4) for x in cnt]}


def build_tok_vocab(cache, rows, min_freq=5):
    """与 `dataset_v5.build_tok_vocab` 逐行等价：只统计 rows 内、长度以内的 token，频次 >= min_freq 入表。"""
    keys = [k for k in ("plan_ids", "ocr_ids") if k in cache]
    max_id = max([int(cache[k].max()) for k in keys if cache[k].size] or [0])
    cnt = np.zeros(max_id + 1, np.int64)
    rows = np.asarray(rows, np.int64)
    for k in keys:
        if not len(rows) or not cache[k].size:
            continue
        sub = cache[k][rows].astype(np.int64)
        ln = np.asarray(cache[k.replace("_ids", "_len")][rows], np.int64)
        m = np.arange(sub.shape[1])[None, :] < ln[:, None]
        cnt += np.bincount(sub[m], minlength=max_id + 1)
    keep = np.flatnonzero(cnt >= max(1, int(min_freq)))
    remap = np.zeros(max_id + 2, np.int64)
    remap[keep] = np.arange(1, len(keep) + 1)
    return remap, int(len(keep))


def token_stats(cache, split_aw_rows):
    """路径 A / C 在 split 上的 token 统计。

    split_aw_rows: {split: np.array(缓存行号)}（已按 aweme 去重）。
    """
    L = int(cache["plan_ids"].shape[1])
    pos = np.arange(L)[None, :]

    def occ(rows):
        """返回 (occurrence mask (R,L), ids (R,L))，mask=长度以内。"""
        if not len(rows):
            return np.zeros((0, L), bool), np.zeros((0, L), np.int64)
        m = pos < np.asarray(cache["plan_len"][rows], np.int64)[:, None]
        m2 = pos < np.asarray(cache["ocr_len"][rows], np.int64)[:, None]
        mask = np.concatenate([m, m2], 0)
        ids = np.concatenate([cache["plan_ids"][rows].astype(np.int64),
                              cache["ocr_ids"][rows].astype(np.int64)], 0)
        return mask, ids

    occs = {s: occ(r) for s, r in split_aw_rows.items()}
    train_mask, train_ids = occs["train"]
    train_vocab = np.unique(train_ids[train_mask]).astype(np.int64) if train_mask.any() else np.array([], np.int64)
    out = {"n_train_vocab_ids": int(len(train_vocab)), "splits": {}}
    for s, (mask, ids) in occs.items():
        flat = ids[mask]
        n_occ = int(flat.size)
        uniq = np.unique(flat) if flat.size else np.array([], np.int64)
        covered = np.isin(uniq, train_vocab) if len(train_vocab) else np.zeros(len(uniq), bool)
        out["splits"][s] = {
            "n_awemes": int(len(split_aw_rows[s])),
            "n_token_occ": n_occ,
            "n_distinct_ids": int(len(uniq)),
            "train_vocab_occ_coverage": _pct(int(np.isin(flat, train_vocab).sum()) if n_occ else 0, n_occ),
            "train_vocab_id_coverage": _pct(int(covered.sum()), len(uniq)),
            "max_token_id": int(flat.max()) if n_occ else None,
        }
    # ---- 路径 C：train-only 紧凑词表
    tr_rows = np.asarray(split_aw_rows["train"], np.int64)
    remap, vocab = build_tok_vocab(cache, tr_rows, min_freq=5)
    out["path_c"] = {"vocab": int(vocab), "min_freq": 5, "splits": {}}
    for s, (mask, ids) in occs.items():
        flat = ids[mask]
        n_occ = int(flat.size)
        oov = int((remap[flat] == 0).sum()) if n_occ else 0
        uniq = np.unique(flat) if flat.size else np.array([], np.int64)
        out["path_c"]["splits"][s] = {
            "oov_occ": oov, "n_occ": n_occ, "oov_occ_rate": _pct(oov, n_occ),
            "oov_distinct": int((remap[uniq] == 0).sum()) if len(uniq) else 0,
            "n_distinct": int(len(uniq)),
            "oov_id_rate": _pct(int((remap[uniq] == 0).sum()) if len(uniq) else 0, len(uniq)),
        }
    return out


def title_coverage(units, title_keys):
    """unit / aweme 级 title 覆盖；`real` = 非空且 embedding 里真有该字符串。"""
    n_units = len(units)
    empty_u = 0
    by_aw = collections.defaultdict(set)
    for u, aw, t, _, _ in units:
        t = (t or "").strip()
        if not t or t.lower() in MISSING:
            empty_u += 1
        else:
            by_aw[aw].add(t)
    n_aw = len({u[1] for u in units})
    empty_aw = sum(1 for aw in {u[1] for u in units} if not by_aw.get(aw))
    conflict = sum(1 for aw, ts in by_aw.items() if len(ts) > 1)
    real_u = 0
    for u, aw, t, _, _ in units:
        t = (t or "").strip()
        if t and t.lower() not in MISSING and t in title_keys:
            real_u += 1
    # 唯一 title 的 embedding 命中
    uniq_titles = {t for ts in by_aw.values() for t in ts}
    hit = sum(1 for t in uniq_titles if t in title_keys)
    return {"n_units": n_units, "n_awemes": n_aw,
            "unit_nonempty": int(n_units - empty_u), "unit_nonempty_rate": _pct(n_units - empty_u, n_units),
            "aweme_nonempty": int(n_aw - empty_aw), "aweme_nonempty_rate": _pct(n_aw - empty_aw, n_aw),
            "unit_real_emb_hit": real_u, "unit_real_emb_hit_rate": _pct(real_u, n_units),
            "unique_titles": len(uniq_titles), "unique_title_hit": int(hit),
            "unique_title_hit_rate": _pct(hit, len(uniq_titles)),
            "awemes_with_multi_title": int(conflict),
            "fallback_key": FEED_TITLE}


def ocr_image_stats(awemes_in_units, ntext):
    """图级 OCR 覆盖：全局（meta 口径）+ 限制到 CTR unit 的 aweme 集合。"""
    with open(OCR_META, encoding="utf-8") as f:
        meta = json.load(f)
    glob = meta.get("counts", {})
    # 从 ocr_features 复算（文件内每 carousel 一行）
    tot_all = text_all = heavy_all = 0
    tot_ctr = text_ctr = 0
    n_aw = 0
    with open(DEFAULT_OCR_FEATS, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            aw = str(r["aweme"]).strip()
            n_img = int(r.get("n_img") or 0)
            n_txt = int(r.get("n_text_img") or 0)
            per = r.get("per_image") or []
            heavy = sum(1 for row in per if len(row) >= 3 and float(row[2]) >= 1.0)
            tot_all += n_img
            text_all += n_txt
            heavy_all += heavy
            if aw in awemes_in_units:
                n_aw += 1
                tot_ctr += n_img
                text_ctr += n_txt
    return {
        "meta_counts": glob,
        "recomputed": {"images": tot_all, "images_with_text": text_all, "images_heavy_text": heavy_all,
                       "no_text_frac": 1.0 - _pct(text_all, tot_all)},
        "restricted_to_ctr_units": {"awemes": n_aw, "images": tot_ctr, "images_with_text": text_ctr,
                                    "no_text_frac": 1.0 - _pct(text_ctr, tot_ctr)},
        "ocr_features_awemes": len(ntext),
    }


def branch_table():
    """三臂 × 文本开关实际启用的分支（直接读 V5Config 的 property）。"""
    from code.reward.ctr.data.dataset_v5 import V5Config
    rows = []
    for inputs in ("both", "img", "plan"):
        for text in ("A+B", "A", "B", "C+B", "C"):
            for ocr in (False, True):
                if inputs != "both" and ocr:
                    continue          # OCR 开关只在 both 臂有效，避免重复行
                c = V5Config(inputs=inputs, text=text, ocr=ocr)
                rows.append({
                    "inputs": inputs, "text": text, "ocr": bool(ocr),
                    "vision": c.use_vision, "plan": c.use_plan, "ocr_branch": c.use_ocr,
                    "sent_B": c.use_sent, "token_AC": c.use_tokens, "title": c.use_title,
                    "num_n_img": c.use_num, "token_scratch_C": c.tok_scratch,
                })
    return rows


def coverage_block(units, split_sets, tok, ntext, chunks, title_info, plan_files):
    """覆盖率主表。"""
    aw_of = {u: aw for u, aw, _, _, _ in units}
    all_aw = {aw for _, aw, _, _, _ in units}
    out = {"units": len(units), "awemes": len(all_aw), "splits": {}}
    for s, us in split_sets.items():
        saw = {aw_of[u] for u in us}
        plan_aw = sum(1 for aw in saw if tok.get(aw, (0, 0))[0] > 0)
        ocr_aw = sum(1 for aw in saw if tok.get(aw, (0, 0))[1] > 0)
        plan_u = sum(1 for u in us if tok.get(aw_of[u], (0, 0))[0] > 0)
        ocr_u = sum(1 for u in us if tok.get(aw_of[u], (0, 0))[1] > 0)
        txt_u = sum(1 for u in us if ntext.get(aw_of[u], 0) > 0)
        title_u = sum(1 for u in us if (units[u][2] or "").strip().lower() not in MISSING
                      and (units[u][2] or "").strip() != "")
        chunk_u = sum(1 for u in us if chunks.get(aw_of[u], 0) > 0)
        out["splits"][s] = {
            "units": len(us), "awemes": len(saw),
            "plan_aweme": plan_aw, "plan_aweme_rate": _pct(plan_aw, len(saw)),
            "plan_unit": plan_u, "plan_unit_rate": _pct(plan_u, len(us)),
            "ocr_aweme": ocr_aw, "ocr_aweme_rate": _pct(ocr_aw, len(saw)),
            "ocr_unit": ocr_u, "ocr_unit_rate": _pct(ocr_u, len(us)),
            "ocr_has_text_image_unit": txt_u, "ocr_has_text_image_unit_rate": _pct(txt_u, len(us)),
            "title_unit": title_u, "title_unit_rate": _pct(title_u, len(us)),
            "plan_chunk_unit": chunk_u, "plan_chunk_unit_rate": _pct(chunk_u, len(us)),
        }
    out["title"] = title_info
    out["plan_json_files"] = plan_files
    return out


def main():
    ap = argparse.ArgumentParser(description="文本侧 T0 现状审计")
    ap.add_argument("--scores-dir", required=True, help="冻结视觉基线 run（含 scores_{split}.npz）")
    ap.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--units", default=DEFAULT_UNITS)
    ap.add_argument("--tokens", default=DEFAULT_TOKENS)
    ap.add_argument("--ocr-feats", default=DEFAULT_OCR_FEATS)
    ap.add_argument("--plan-npz", default=DEFAULT_PLAN_NPZ)
    ap.add_argument("--vision-npz", default=DEFAULT_VISION_NPZ)
    ap.add_argument("--title-npz", default=TITLE_NPZ)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--json", default="")
    ap.add_argument("--markdown", default="")
    a = ap.parse_args()
    t0 = time.time()

    units = load_units(a.units)
    split_sets = split_unit_sets(a.split_dir)
    split_sets = {s: split_sets[s] for s in a.splits}
    tok = load_token_lengths(a.tokens)
    ntext = load_ocr_text_img_counts(a.ocr_feats)
    chunks = npz_row_counts(a.plan_npz, 512, 2)
    plan_files = len([f for f in os.listdir(PLAN_DIR) if f.endswith(".json")])

    # 缓存行号（按 split 的 aweme 去重）
    with np.load(a.tokens, allow_pickle=False) as z:
        cache = {k: np.asarray(z[k]) for k in z.files}
    cache_aw = np.asarray(cache["aweme"]).astype(str)
    pos = {aw: i for i, aw in enumerate(cache_aw)}
    aw_of = {u: aw for u, aw, _, _, _ in units}
    split_rows = {}
    for s, us in split_sets.items():
        aws = sorted({aw_of[u] for u in us})
        split_rows[s] = np.array([pos[x] for x in aws if x in pos], np.int64)

    # title embedding keys
    with np.load(io.BytesIO(read_bytes(a.title_npz))) as z:
        title_keys = set(z.files)
    title_info = title_coverage(units, title_keys)

    # ---- 1 覆盖率
    cov = coverage_block(units, split_sets, tok, ntext, chunks, title_info, plan_files)
    cov["split_overlap"] = {}
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        ux, uy = split_sets[x], split_sets[y]
        ax = {aw_of[u] for u in ux}
        ay = {aw_of[u] for u in uy}
        cov["split_overlap"][f"{x}_{y}"] = {
            "units": len(ux & uy), "awemes": len(ax & ay),
            "aweme_overlap_rate_x": _pct(len(ax & ay), len(ax)),
            "aweme_overlap_rate_y": _pct(len(ax & ay), len(ay)),
        }
    cov["ocr_images"] = ocr_image_stats({aw_of[u] for u in set().union(*split_sets.values())}, ntext)

    # ---- 2 长度分布
    feats, fmeta = build_unit_features(units, a.split_dir, a.tokens, a.ocr_feats, a.plan_npz, a.vision_npz)
    dist = {"per_split": {}, "hist_edges": {
        "plan_len": [0, 10, 20, 30, 40, 50, 60, 80, 100, 128, 200],
        "ocr_len": [0, 1, 20, 40, 60, 90, 127, 128],
        "n_text_img": [0, 1, 2, 3, 4, 5, 8],
        "plan_chunks": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    }}
    for s, us in split_sets.items():
        ii = np.fromiter(us, np.int64, len(us))
        d = {}
        for name in ("plan_len", "ocr_len", "n_text_img", "plan_chunks"):
            d[name] = {"quantiles": _q(feats[name][ii]),
                       "hist": _hist(feats[name][ii], dist["hist_edges"][name]),
                       "n_zero": int((feats[name][ii] == 0).sum())}
        # OCR 截断（token 缓存 128）
        d["ocr_len_truncated_units"] = int((feats["ocr_len"][ii] >= 128).sum())
        d["ocr_len_truncated_rate"] = _pct(int((feats["ocr_len"][ii] >= 128).sum()), len(ii))
        dist["per_split"][s] = d

    # ---- 3/4 路径 A / C
    tokstats = token_stats(cache, split_rows)
    from code.reward.ctr.data.dataset_v5 import st_locate, QWEN_EMBED_TENSOR, default_qwen_dir
    qd = default_qwen_dir()
    _, _, info = st_locate(qd, QWEN_EMBED_TENSOR)
    table_rows = int(info["shape"][0])
    max_id = max(int(cache["plan_ids"].max()), int(cache["ocr_ids"].max()))
    tokstats["path_a"] = {
        "frozen_table_shape": [int(x) for x in info["shape"]],
        "tokenizer_vocab": 151669,
        "max_token_id_in_cache": max_id,
        "table_hit_all_ids": bool(max_id < table_rows),
        "table_hit_rate": 1.0 if max_id < table_rows else float("nan"),
        "note": "frozen 表是全量 Qwen 词表，缓存里所有 id 都能查到；"
                "`train_vocab_*_coverage` 才是「train 见过多少 val/test token」的口径。",
    }

    # ---- 5 分支表
    branches = branch_table()

    # ---- 6 T0-b
    t0b = analyze(a.scores_dir, a.split_dir, units, feats, fmeta, split_sets, tuple(a.splits))
    t0b_md = length_md(t0b)

    res = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "secs": round(time.time() - t0, 1),
           "baseline_scores_dir": os.path.abspath(a.scores_dir),
           "coverage": cov, "length_distributions": dist, "token_stats": tokstats,
           "branches": branches, "length_confound": t0b}

    # ---- markdown
    L = []
    L.append("# 文本侧 T0 现状审计（视觉冻结 `ctr_v5_vision_dual_siglip384`）\n")
    L.append(f"生成时间：{res['generated_at']}；基线分数：`{res['baseline_scores_dir']}`；"
             f"审计耗时 {res['secs']}s。全程 CPU，不训练。\n")
    L.append(f"数据：{cov['units']:,} units / {cov['awemes']:,} awemes；"
             f"切分 unit 互斥（三三交集 0），**aweme 不互斥**（见 1.4）。\n")

    L.append("## 1 覆盖率\n")
    L.append("### 1.1 按 split\n")
    L.append("| split | units | awemes | plan(aweme) | plan(unit) | OCR 有字(aweme) | OCR 有字(unit) | 有字图(unit) | title(unit) | plan chunk(unit) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, r in cov["splits"].items():
        L.append(f"| {s} | {r['units']:,} | {r['awemes']:,} | {r['plan_aweme_rate']:.1%} | {r['plan_unit_rate']:.1%} | "
                 f"{r['ocr_aweme_rate']:.1%} | {r['ocr_unit_rate']:.1%} | {r['ocr_has_text_image_unit_rate']:.1%} | "
                 f"{r['title_unit_rate']:.1%} | {r['plan_chunk_unit_rate']:.1%} |")
    L.append("")
    L.append("### 1.2 OCR 图级覆盖\n")
    oi = cov["ocr_images"]
    L.append(f"- meta 冻结口径：{oi['meta_counts'].get('images', '?'):,} 张图，"
             f"{oi['meta_counts'].get('images_with_text', '?'):,} 张有字（87.5%），"
             f"{oi['meta_counts'].get('images_heavy_text', '?'):,} 张 heavy；missing_ocr_records="
             f"{oi['meta_counts'].get('missing_ocr_records', '?')}")
    rr = oi["recomputed"]
    L.append(f"- 从 ocr_features 复算：{rr['images']:,} 张 / 有字 {rr['images_with_text']:,} / heavy {rr['images_heavy_text']:,}；"
             f"**无字图占比 {rr['no_text_frac']:.1%}**")
    rc = oi["restricted_to_ctr_units"]
    L.append(f"- 限制到 CTR unit 的 aweme：{rc['awemes']:,} aweme / {rc['images']:,} 图，有字 {rc['images_with_text']:,}，"
             f"无字图占比 {rc['no_text_frac']:.1%}")
    L.append("")
    L.append("> 口径提醒：`ocr_lines.jsonl` 非空 text 有 129,696 张（90.4%），比 canonical `has_text`"
             "（area≥0.005 且 alnum≥4）多约 4k 张——后者才是 `ocr_features` / README 里的 87.5%。\n")
    L.append("### 1.3 title\n")
    ti = cov["title"]
    L.append(f"- unit 非空 {ti['unit_nonempty']:,}/{ti['n_units']:,}（{ti['unit_nonempty_rate']:.2%}）；"
             f"真实 embedding 命中 {ti['unit_real_emb_hit_rate']:.2%}（其余走 `{ti['fallback_key']}` 回退，模型仍 100% 有向量）；"
             f"aweme 非空 {ti['aweme_nonempty_rate']:.2%}；唯一 title {ti['unique_titles']:,} 个，embedding 命中 "
             f"{ti['unique_title_hit_rate']:.2%}；一个 aweme 多 title 的 {ti['awemes_with_multi_title']:,} 个。")
    L.append(f"- plan JSON 文件 {cov['plan_json_files']:,} 个；token 缓存 aweme {len(tok):,} 个（与 unit 的 aweme 集合一致）。\n")
    L.append("### 1.4 split 泄漏面（aweme 级，必须知道）\n")
    L.append("| 对 | unit 重叠 | aweme 重叠 | 占前者 | 占后者 |")
    L.append("|---|---:|---:|---:|---:|")
    for k, r in cov["split_overlap"].items():
        x, y = k.split("_")
        L.append(f"| {x}-{y} | {r['units']:,} | {r['awemes']:,} | {r['aweme_overlap_rate_x']:.1%} | {r['aweme_overlap_rate_y']:.1%} |")
    L.append("")
    L.append("> 切分是 **unit 级（campaign,aweme,date）互斥**，不是 aweme 互斥。文本特征按 aweme 存，"
             "所以 val 有 12.2% / test 有 5.5% 的 aweme 文本在 train 出现过——任何文本侧增益都要知道这部分。\n")

    L.append("## 2 长度分布（unit 级，按 split）\n")
    L.append("| split | 特征 | mean | p50 | p90 | p99 | max | =0 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for s, d in dist["per_split"].items():
        for name in ("plan_len", "ocr_len", "n_text_img", "plan_chunks"):
            q = d[name]["quantiles"]
            L.append(f"| {s} | {name} | {q['mean']:.2f} | {q['p50']:.0f} | {q['p90']:.0f} | {q['p99']:.0f} | {q['max']:.0f} | {d[name]['n_zero']:,} |")
        L.append(f"| {s} | OCR len=128（截断） | — | — | — | — | — | {d['ocr_len_truncated_units']:,} ({d['ocr_len_truncated_rate']:.2%}) |")
    L.append("")
    L.append("直方图（unit 数，bin 边界见 JSON `length_distributions.hist_edges`）：\n")
    for s, d in dist["per_split"].items():
        L.append(f"- **{s}**")
        for name in ("plan_len", "ocr_len", "n_text_img", "plan_chunks"):
            h = d[name]["hist"]
            L.append(f"  - {name}: edges={h['edges']} counts={h['counts']}")
    L.append("")

    L.append("## 3 路径 A（frozen Qwen3-VL token 表）\n")
    pa = tokstats["path_a"]
    L.append(f"- 冻结表 `{pa['frozen_table_shape']}`（{pa['frozen_table_shape'][0]:,}×{pa['frozen_table_shape'][1]}，bf16，非持久 buffer）；"
             f"缓存 max token id = {pa['max_token_id_in_cache']:,}；**全表命中率 {pa['table_hit_rate']:.2%}**。")
    L.append(f"- {pa['note']}\n")
    L.append("| split | aweme | token 出现数 | distinct id | train 词表覆盖(出现) | train 词表覆盖(distinct) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for s, r in tokstats["splits"].items():
        L.append(f"| {s} | {r['n_awemes']:,} | {r['n_token_occ']:,} | {r['n_distinct_ids']:,} | "
                 f"{r['train_vocab_occ_coverage']:.2%} | {r['train_vocab_id_coverage']:.2%} |")
    L.append(f"\n（train 观测到的 token id 共 {tokstats['n_train_vocab_ids']:,} 个。）\n")

    L.append("## 4 路径 C（train-only 紧凑词表，min_freq=5）\n")
    pc = tokstats["path_c"]
    L.append(f"词表大小 **{pc['vocab']:,}**（0 = padding / 未入表）。\n")
    L.append("| split | token 出现数 | OOV 出现数 | OOV 率(出现) | distinct id | OOV 率(distinct) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for s, r in pc["splits"].items():
        L.append(f"| {s} | {r['n_occ']:,} | {r['oov_occ']:,} | {r['oov_occ_rate']:.2%} | {r['n_distinct']:,} | {r['oov_id_rate']:.2%} |")
    L.append("")
    L.append("## 5 三个臂实际加载的文本分支\n")
    L.append("| 臂 | text | ocr | vision | plan | OCR 分支 | B 句子 | A/C token | title | n_img | token 表 |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in branches:
        tab = "C(from-scratch)" if r["token_scratch_C"] else "A(frozen Qwen)"
        L.append(f"| {r['inputs']} | {r['text']} | {'on' if r['ocr'] else 'off'} | {int(r['vision'])} | {int(r['plan'])} | "
                 f"{int(r['ocr_branch'])} | {int(r['sent_B'])} | {int(r['token_AC'])} | {int(r['title'])} | {int(r['num_n_img'])} | "
                 f"{tab if r['token_AC'] else '—'} |")
    L.append("")
    L.append("> 关键事实：`img` 臂的 OCR 开关被忽略（`use_ocr` 只对 `both` 生效）；`title` 只在「有视觉 + 有 B」时加载；"
             "`n_img` 只在视觉臂存在。T1-5/6/7 的 OCR 打开只对 `both` 臂有意义。\n")
    L.append("---\n")
    L.append(t0b_md)

    md = "\n".join(L)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f"[audit] json -> {a.json}")
    if a.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(a.markdown)), exist_ok=True)
        with open(a.markdown, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"[audit] markdown -> {a.markdown}")
    print(f"[audit] secs={res['secs']}")


if __name__ == "__main__":
    main()