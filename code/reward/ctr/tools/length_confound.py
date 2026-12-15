#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T0-b：文本长度 / 格式混杂检查（冻结视觉 + 文本 A+B 基线）。

问题：plan token 长度、OCR token 长度、有字图数、plan chunk 数这些「格式量」本身能不能预测 pair 胜负？
如果单独用长度当特征就有可观 AUC，后续任何文本内容增益都要先扣掉长度。

做法：
  1. 每个 unit 取 aweme 侧的四个标量特征（plan_len / ocr_len / n_text_img / plan_chunks）；
  2. pair 内做差 `d = f(ua) - f(ub)`，方向与训练一致（`y_ctr20=1` 表示 a 更好）；
  3. 在 val/test 上报 `1v1` / `multi_same` / `diff` 三段 AUC（与 seg_auc 同 mask 口径）；
  4. 报 Spearman(d, y)、Spearman(|d|, y)，以及 |d|>0 子集上的符号检验；
  5. test 按 |d_plan| 三分位分 3 档，报每档「基线模型」与「长度单特征」的 1v1 / multi_same AUC。

数据口径：
  - plan token 长度 = token 缓存 `plan_len`（Qwen3-VL tokenizer，≤128，plan 无截断）；
  - OCR token 长度 = token 缓存 `ocr_len`（≤128，**有 3,292 个 aweme 被截到 128**，报告里注明）；
  - 有字图数 = `ocr_features.jsonl` 的 `n_text_img`（canonical has_text: area≥0.005 且 alnum≥4）；
  - plan chunk 数 = `plan_emb_E0_en.npz` 中该 aweme 的 `(n,512)` 第一维；
  - 图数 n_img 由视觉 npz 行数得到（同 `build_nimg_cache.py`）。

用法：
  python3 code/reward/ctr/tools/length_confound.py \
      --scores-dir tmp/output/20261212_ctr_v5_vision_best \
      --splits val test --json /tmp/length_confound.json --markdown /tmp/length_confound.md
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                       # .../ctr/tools
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))   # .../image_ads_agent
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from code.reward.ctr.tools.seg_auc import auc, load_pairs  # noqa: E402

DATA = os.path.join(REPO, "tmp/benchmark/20260809_20261129_feed")
DEFAULT_SPLIT_DIR = os.path.join(DATA, "train_val_test/20261208_image_ctr_reward_v5")
DEFAULT_UNITS = os.path.join(DATA, "base_data/labels_v2_units.csv")
DEFAULT_TOKENS = os.path.join(DATA, "feature/20261208_ctr_v5_text_tokens/qwen3vl_tokens.npz")
DEFAULT_OCR_FEATS = os.path.join(DATA, "feature/20261205_ocr_rapidocr/ocr_features.jsonl")
DEFAULT_PLAN_NPZ = os.path.join(DATA, "feature/20261205_plan_emb_e0-en_b32/plan_emb_E0_en.npz")
DEFAULT_VISION_NPZ = os.path.join(DATA, "feature/20261211_img_siglip384/vision_pooled.npz")
NPY_HEADER = 128


# ------------------------------------------------------------------ 低层 IO
def read_bytes(path, workers=16, min_bytes=32 << 20):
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
    """{key: n_rows}，只读 zip 中央目录（不解压）。"""
    zf = zipfile.ZipFile(io.BytesIO(read_bytes(path, workers)))
    rowbytes = int(dim) * int(itemsize)
    out = {}
    for info in zf.infolist():
        name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
        rem = int(info.file_size) - NPY_HEADER
        if rem < 0 or rem % rowbytes:
            raise ValueError(f"{path}:{name} file_size={info.file_size} 不是 {rowbytes} 的整数倍")
        out[name] = rem // rowbytes
    return out


def load_units(path):
    """[(unit, aweme, title, show, click)]，unit 行号 0..n-1。"""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append((int(r["unit"]), str(r["aweme"]).strip(), str(r.get("title") or "").strip(),
                    float(r.get("show") or 0), float(r.get("click") or 0)))
    out.sort()
    return out


def split_unit_sets(split_dir):
    """{split: set(unit)}。切分表是按 unit 行号给的。"""
    out = {}
    for s in ("train", "val", "test"):
        us = set()
        with open(os.path.join(split_dir, f"{s}_pairs.csv"), encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                us.add(int(row["ua"]))
                us.add(int(row["ub"]))
        out[s] = us
    return out


def load_token_lengths(path):
    """{aweme: (plan_len, ocr_len)}（token 缓存是 aweme 级，升序）。"""
    with np.load(path, allow_pickle=False) as z:
        aw = np.asarray(z["aweme"]).astype(str)
        pl = np.asarray(z["plan_len"], np.int64)
        ol = np.asarray(z["ocr_len"], np.int64)
    return {a: (int(p), int(o)) for a, p, o in zip(aw, pl, ol)}


def load_ocr_text_img_counts(path):
    """{aweme: n_text_img}（canonical has_text 口径）。"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r["aweme"]).strip()] = int(r.get("n_text_img") or 0)
    return out


# ------------------------------------------------------------------ 特征
def build_unit_features(units, split_dir, tokens=DEFAULT_TOKENS, ocr_feats=DEFAULT_OCR_FEATS,
                        plan_npz=DEFAULT_PLAN_NPZ, vision_npz=DEFAULT_VISION_NPZ, workers=16):
    """返回 dict：name -> (per_unit float32 array, per_aweme dict)。

    per_unit 直接按 unit 行号索引，pair 表拿来即用。
    """
    tok = load_token_lengths(tokens)
    ntext = load_ocr_text_img_counts(ocr_feats)
    chunks = npz_row_counts(plan_npz, 512, 2, workers)
    nimg = npz_row_counts(vision_npz, 1152, 2, workers)
    n = len(units)
    feats = {k: np.zeros(n, np.float32) for k in ("plan_len", "ocr_len", "n_text_img", "plan_chunks", "n_img")}
    miss = {k: 0 for k in feats}
    for u, aweme, _, _, _ in units:
        p, o = tok.get(aweme, (-1, -1))
        if p < 0:
            miss["plan_len"] += 1
            p = 0
        if o < 0:
            miss["ocr_len"] += 1
            o = 0
        feats["plan_len"][u] = p
        feats["ocr_len"][u] = o
        if aweme in ntext:
            feats["n_text_img"][u] = ntext[aweme]
        else:
            miss["n_text_img"] += 1
        if aweme in chunks:
            feats["plan_chunks"][u] = chunks[aweme]
        else:
            miss["plan_chunks"] += 1
        feats["n_img"][u] = nimg.get(aweme, 1)
    meta = {"n_units": n, "missing_aweme": miss,
            "n_awemes_tokens": len(tok), "n_awemes_ocr_feats": len(ntext),
            "n_awemes_plan": len(chunks), "n_awemes_vision": len(nimg)}
    return feats, meta


# ------------------------------------------------------------------ 相关性
def _rank(x):
    x = np.asarray(x, np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) < 3:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = math.sqrt(float(np.sum(rx * rx)) * float(np.sum(ry * ry)))
    return float(np.sum(rx * ry) / den) if den > 0 else float("nan")


def sign_test(d, y):
    """|d|>0 子集：`(d>0)==y` 的比例 + 正态近似双侧 p。"""
    nz = d != 0
    n = int(nz.sum())
    if n == 0:
        return {"n_nonzero": 0, "sign_acc": float("nan"), "z": float("nan"), "p": float("nan")}
    hit = int(((d[nz] > 0) == y[nz]).sum())
    acc = hit / n
    z = (hit - n / 2.0) / math.sqrt(n / 4.0)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"n_nonzero": n, "sign_acc": float(acc), "z": float(z), "p": float(p)}


def _seg(d, y, na, nb, m):
    one = (na == 1) & (nb == 1)
    multi = (na > 1) & (nb > 1) & (na == nb)
    diff = na != nb
    return {"all": auc(y[m], d[m]), "n": int(m.sum()),
            "1v1": auc(y[m & one], d[m & one]), "n_1v1": int((m & one).sum()),
            "multi_same": auc(y[m & multi], d[m & multi]), "n_multi": int((m & multi).sum()),
            "diff": auc(y[m & diff], d[m & diff]), "n_diff": int((m & diff).sum())}


def _spearman_with_ctr(feat, units, split_units):
    """unit 级：特征 vs 单元 CTR（click/show）的 Spearman。"""
    rows = [(feat[u], units[u][4] / units[u][3]) for u in split_units if units[u][3] > 0]
    if len(rows) < 3:
        return {"n": len(rows), "rho": float("nan")}
    x, c = zip(*rows)
    return {"n": len(rows), "rho": spearman(np.asarray(x), np.asarray(c))}


# ------------------------------------------------------------------ 主分析
FEATURES = (("plan_len", "plan token 长度"), ("ocr_len", "OCR token 长度"),
            ("n_text_img", "有字图数"), ("plan_chunks", "plan chunk 数"))


def analyze(scores_dir, split_dir, units, feats, feats_meta, split_sets, splits=("val", "test"), bins=3):
    out = {"features_meta": feats_meta, "splits": {}, "plan_len_strata": {}}
    for split in splits:
        pairs = load_pairs(split_dir, split)
        sc = np.load(os.path.join(scores_dir, f"scores_{split}.npz"))
        unit = np.asarray(sc["unit"])
        score = np.asarray(sc["score"], np.float32)
        idx = {int(u): i for i, u in enumerate(unit)}
        ia = np.array([idx.get(int(u), -1) for u in pairs["ua"]], np.int64)
        ib = np.array([idx.get(int(u), -1) for u in pairs["ub"]], np.int64)
        have = (ia >= 0) & (ib >= 0)
        ia, ib = ia[have], ib[have]
        y = pairs["y"][have]
        m = pairs["is20"][have] & (pairs["ptype"][have] == "inter")
        ua = unit[ia].astype(np.int64)
        ub = unit[ib].astype(np.int64)
        na = feats["n_img"][ua].astype(np.int64)
        nb = feats["n_img"][ub].astype(np.int64)
        d_model = score[ia] - score[ib]

        rec = {"baseline_model": _seg(d_model, y, na, nb, m), "features": {}}
        for name, label in FEATURES:
            d = feats[name][ua] - feats[name][ub]
            seg = _seg(d, y, na, nb, m)
            seg["spearman_d_y"] = spearman(d[m], y[m].astype(np.float32))
            seg["spearman_absd_y"] = spearman(np.abs(d[m]), y[m].astype(np.float32))
            seg["sign_test"] = sign_test(d[m], y[m])
            seg["unit_ctr_spearman"] = _spearman_with_ctr(feats[name], units, split_sets[split])
            rec["features"][name] = {"label": label, **seg}

        # ---- test：按 |d_plan| 三分位分档
        if split == "test":
            d_plan = feats["plan_len"][ua] - feats["plan_len"][ub]
            absd = np.abs(d_plan[m])
            # 内点百分位分档（≈等频；|d| 有大量 0，边界可能重复，报告里给每档实际范围）
            cuts = np.quantile(absd, [(i + 1) / bins for i in range(bins - 1)])
            b = np.digitize(absd, cuts)
            strata = []
            for k in range(bins):
                mk = b == k
                subset = np.zeros_like(m)
                subset[np.flatnonzero(m)[mk]] = True
                strata.append({
                    "bin": k, "n": int(mk.sum()),
                    "absd_lo": float(absd[mk].min()) if mk.any() else None,
                    "absd_hi": float(absd[mk].max()) if mk.any() else None,
                    "absd_mean": float(absd[mk].mean()) if mk.any() else None,
                    "baseline": _seg(d_model, y, na, nb, subset),
                    "plan_len_only": _seg(d_plan, y, na, nb, subset),
                })
            out["plan_len_strata"][split] = strata
        out["splits"][split] = rec
    return out


def to_markdown(res):
    """把 analyze() 的 dict 渲染成 markdown 表（报告正文用）。"""
    L = []
    L.append("## T0-b 文本长度混杂（冻结视觉 + 文本 A+B 基线）\n")
    fm = res["features_meta"]
    L.append(f"- units={fm['n_units']}；missing aweme: {fm['missing_aweme']}\n")
    for split, rec in res["splits"].items():
        L.append(f"### {split}\n")
        bm = rec["baseline_model"]
        L.append(f"基线模型：all={bm['all']:.4f} 1v1={bm['1v1']:.4f} multi={bm['multi_same']:.4f} "
                 f"diff={bm['diff']:.4f}（n={bm['n']} / 1v1={bm['n_1v1']} / multi={bm['n_multi']} / diff={bm['n_diff']}）\n")
        L.append("| 单特征 | 1v1 | multi_same | diff | Rho(d,y) | Rho(|d|,y) | 符号acc | n_nonzero |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, f in rec["features"].items():
            st = f["sign_test"]
            L.append(f"| {f['label']} | {f['1v1']:.4f} | {f['multi_same']:.4f} | {f['diff']:.4f} | "
                     f"{f['spearman_d_y']:+.4f} | {f['spearman_absd_y']:+.4f} | {st['sign_acc']:.4f} | {st['n_nonzero']} |")
        L.append("")
    for split, strata in res.get("plan_len_strata", {}).items():
        L.append(f"### {split} 按 |plan token 长度差| 分档\n")
        L.append("| 档 | |d| 范围 | n | 基线 1v1 | 基线 multi | 长度 1v1 | 长度 multi |")
        L.append("|---|---|---:|---:|---:|---:|---:|")
        for s in strata:
            L.append(f"| {s['bin']} | [{s['absd_lo']}, {s['absd_hi']}] | {s['n']} | "
                     f"{s['baseline']['1v1']:.4f} | {s['baseline']['multi_same']:.4f} | "
                     f"{s['plan_len_only']['1v1']:.4f} | {s['plan_len_only']['multi_same']:.4f} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="T0-b 文本长度混杂检查")
    ap.add_argument("--scores-dir", required=True, help="含 scores_{split}.npz 的 run 目录")
    ap.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--units", default=DEFAULT_UNITS)
    ap.add_argument("--tokens", default=DEFAULT_TOKENS)
    ap.add_argument("--ocr-feats", default=DEFAULT_OCR_FEATS)
    ap.add_argument("--plan-npz", default=DEFAULT_PLAN_NPZ)
    ap.add_argument("--vision-npz", default=DEFAULT_VISION_NPZ)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--bins", type=int, default=3)
    ap.add_argument("--json", default="")
    ap.add_argument("--markdown", default="")
    a = ap.parse_args()

    units = load_units(a.units)
    split_sets = split_unit_sets(a.split_dir)
    feats, fmeta = build_unit_features(units, a.split_dir, a.tokens, a.ocr_feats, a.plan_npz, a.vision_npz)
    res = analyze(a.scores_dir, a.split_dir, units, feats, fmeta, split_sets, tuple(a.splits), a.bins)
    md = to_markdown(res)
    print(md)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f"[length_confound] -> {a.json}")
    if a.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(a.markdown)), exist_ok=True)
        with open(a.markdown, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"[length_confound] -> {a.markdown}")


if __name__ == "__main__":
    main()