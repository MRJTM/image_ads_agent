#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR v5 分段 AUC 复算工具（/tmp/seg_auc.py + /tmp/seg_resid.py 的入库版）。

输入（三样，缺一不可）：
  1. `scores_{split}.npz`：`unit`（unit 行号）+ `score`（每个 unit 一个分数），训练入口直接落盘；
  2. `<split>_pairs.csv`：冻结切分表，`ua/ub` 是 `labels_v2_units.csv` 行号；
  3. 图数缓存：`unit -> n_img` 的 int16/int64 数组（由 `build_nimg_cache.py` 从视觉特征 npz 生成）。

输出（每个 split 一行 JSON）：
  all        = `is_ctr20=1 & pair_type=inter` 的全局 inter-AUC（**必须逐位复现 `metrics.json` 的 `inter_auc`**）
  1v1        = 两张图都只 1 图
  multi_same = 两张图都 >1 图且图数相同
  diff       = 图数不同（原始）
  diff_resid = 图数不同，先扣掉 (n_img_a, n_img_b) 组均值再算 AUC（跨档要看的残差口径）
  aweme_unseen = pair 两端 unit 的 aweme 都不在 train_pairs 的 ua∪ub 覆盖集合里（冷物料）
  aweme_seen   = 任一端 aweme 在 train 覆盖集合里（互补口径；aweme_seen + aweme_unseen = all）

数值口径与 `train_ctr_rm_v5.py` / `eval_harness_v5.py` 的 `wauc` 一致：用平均秩处理 ties。
分段 mask、`inter` 过滤、`is_ctr20` 过滤都照原脚本，不做任何「改进」。

用法：
  python3 code/reward/ctr/tools/seg_auc.py tmp/output/<run>                       # val/test
  python3 code/reward/ctr/tools/seg_auc.py tmp/output/<run> --splits val test train
  python3 code/reward/ctr/tools/seg_auc.py runA runB --json /tmp/seg.json         # 多个 run
  python3 code/reward/ctr/tools/seg_auc.py <run> --nimg /tmp/nimg_units.npy
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_SPLIT_DIR = os.path.join(
    REPO, "tmp/benchmark/20260809_20261129_feed/train_val_test/20261208_image_ctr_reward_v5")
DEFAULT_NIMG = "/tmp/nimg_units.npy"
DEFAULT_UNITS_CSV = os.path.join(
    REPO, "tmp/benchmark/20260809_20261129_feed/base_data/labels_v2_units.csv")
PAIR_COLS = ("pair_type", "ua", "ub", "is_ctr20", "y_ctr20")


def auc(y, d):
    """二分类 AUC（平均秩处理 ties）。

    与 /tmp/seg_auc.py 逐行等价：`y` bool，`d` 越大越倾向正类；任一类为空返回 nan。
    """
    y = np.asarray(y).astype(bool)
    d = np.asarray(d)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(d, kind="mergesort")
    ds = d[order]
    # 平均秩：同一分数（含 float32 上的精确相等）给同一个秩
    ranks = np.empty(len(d), dtype=np.float64)
    i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and ds[j + 1] == ds[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def load_pairs(split_dir, split):
    """读 `<split>_pairs.csv`，只保留复算需要的列。

    返回 dict：ua/ub (int64), ptype (str array), is20 (bool), y (bool)。
    """
    path = os.path.join(split_dir, f"{split}_pairs.csv")
    ua, ub, ptype, is20, y = [], [], [], [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ua.append(int(row["ua"]))
            ub.append(int(row["ub"]))
            ptype.append(row["pair_type"])
            is20.append(str(row["is_ctr20"]).strip() == "1")
            y.append(str(row["y_ctr20"]).strip() == "1")
    return {"ua": np.asarray(ua, np.int64), "ub": np.asarray(ub, np.int64),
            "ptype": np.asarray(ptype), "is20": np.asarray(is20, bool), "y": np.asarray(y, bool)}


def load_unit_aweme(units_csv, cache=""):
    """`unit`(行号) -> `aweme` 的 int64 数组（`labels_v2_units.csv` 的 unit 列就是行号）。

    89MB csv 每次读要几秒：给了 `cache`（可选的 .npy）就优先读缓存，缺失时才建一次再存。
    """
    if cache and os.path.isfile(cache):
        return np.load(cache)
    aw = []
    with open(units_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            aw.append(int(row["aweme"]))
    arr = np.asarray(aw, np.int64)
    if cache:
        d = os.path.dirname(os.path.abspath(cache))
        os.makedirs(d, exist_ok=True)
        np.save(cache, arr)
    return arr


def train_awemes(split_dir, unit_aweme):
    """`train_pairs.csv` 的 ua∪ub 映射到的 aweme 集合（排序去重，供 `np.isin` 用）。"""
    path = os.path.join(split_dir, "train_pairs.csv")
    us = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            us.append(int(row["ua"]))
            us.append(int(row["ub"]))
    us = np.asarray(us, np.int64)
    if us.size and int(us.max()) >= len(unit_aweme):
        raise ValueError(f"train_pairs 的 unit 行号越界：max={int(us.max())} >= units={len(unit_aweme)}")
    return np.unique(unit_aweme[us])


def _diff_resid(d, na, nb, mask):
    """扣组均值残差：组 = (n_img_a, n_img_b)，只在 mask 内扣（与 /tmp/seg_resid.py 同口径）。

    用显式循环（图数组合最多 8×8）而不是 bincount，保持与原脚本同一种 float32 累减顺序。
    """
    resid = d.copy()
    keys = np.stack([na, nb], 1)
    if not mask.any():
        return resid
    # 只在 diff 子集上按组扣均值
    sub = np.where(mask)[0]
    for a, b in {(int(x), int(y)) for x, y in keys[sub]}:
        m = mask & (na == a) & (nb == b)
        if m.any():
            resid[m] -= d[m].mean()
    return resid


def evaluate(scores, pairs, nimg, split, seg=True, aweme=None):
    """单个 split 的分段 AUC。

    scores: npz 对象或 dict，需含 `unit` + `score`；`all` 严格等于 harness 的 inter_auc。
    seg=False 时只算 `all`（最快的 sanity check，不需要 nimg）。
    aweme: `{unit_aweme, train_awemes}`（见 `load_unit_aweme` / `train_awemes`）；None 时不算冷物料分段。
    """
    unit = np.asarray(scores["unit"])
    score = np.asarray(scores["score"], dtype=np.float32)
    idx = {int(u): i for i, u in enumerate(unit)}

    ua, ub, y, ptype, is20 = pairs["ua"], pairs["ub"], pairs["y"], pairs["ptype"], pairs["is20"]
    ia = np.array([idx.get(int(u), -1) for u in ua], np.int64)
    ib = np.array([idx.get(int(u), -1) for u in ub], np.int64)
    have = (ia >= 0) & (ib >= 0)
    ia, ib = ia[have], ib[have]
    y = y[have]
    is20 = is20[have]
    ptype = ptype[have]

    d = score[ia] - score[ib]
    m = is20 & (ptype == "inter")
    out = {"split": split, "n": int(m.sum()), "all": auc(y[m], d[m])}
    if not seg:
        return out

    ua_units = np.array([int(unit[i]) for i in ia], np.int64)
    ub_units = np.array([int(unit[i]) for i in ib], np.int64)
    nimg = np.asarray(nimg)
    na = nimg[ua_units]
    nb = nimg[ub_units]

    one = (na == 1) & (nb == 1)
    multi = (na > 1) & (nb > 1) & (na == nb)
    diff = na != nb
    out.update({
        "1v1": auc(y[m & one], d[m & one]), "n_1v1": int((m & one).sum()),
        "multi_same": auc(y[m & multi], d[m & multi]), "n_multi": int((m & multi).sum()),
        "diff": auc(y[m & diff], d[m & diff]), "n_diff": int((m & diff).sum()),
    })
    resid = _diff_resid(d, na, nb, m & diff)
    out["diff_resid"] = auc(y[m & diff], resid[m & diff])
    if aweme is not None:
        unit_aweme, train_aw = aweme["unit_aweme"], aweme["train_awemes"]
        if ua_units.size and max(int(ua_units.max()), int(ub_units.max())) >= len(unit_aweme):
            raise ValueError(f"pairs 的 unit 行号越界：>= units={len(unit_aweme)}")
        seen = np.isin(unit_aweme[ua_units], train_aw) | np.isin(unit_aweme[ub_units], train_aw)
        out.update({
            "aweme_unseen": auc(y[m & ~seen], d[m & ~seen]), "n_aweme_unseen": int((m & ~seen).sum()),
            "aweme_seen": auc(y[m & seen], d[m & seen]), "n_aweme_seen": int((m & seen).sum()),
        })
    return out


def _round(o, nd=6):
    return {k: (round(v, nd) if isinstance(v, float) else v) for k, v in o.items()}


def main():
    ap = argparse.ArgumentParser(description="v5 分段 AUC（all / 1v1 / multi_same / diff + diff 残差）")
    ap.add_argument("runs", nargs="+", help="run 目录（含 scores_{split}.npz）")
    ap.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--nimg", default=DEFAULT_NIMG, help="unit -> n_img 缓存（build_nimg_cache.py 生成）")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--no-seg", action="store_true", help="只算 all（不读图数缓存 / 冷物料分段）")
    ap.add_argument("--units-csv", default=DEFAULT_UNITS_CSV, help="labels_v2_units.csv（unit 行号 -> aweme）")
    ap.add_argument("--aweme-cache", default="",
                    help="unit -> aweme 的 .npy 缓存（给路径则优先读、缺失时建一次并存）")
    ap.add_argument("--json", default="", help="把结果另存为 JSON")
    a = ap.parse_args()

    nimg = None if a.no_seg else np.load(a.nimg)
    aweme = None
    if not a.no_seg:
        unit_aweme = load_unit_aweme(a.units_csv, a.aweme_cache)
        aweme = {"unit_aweme": unit_aweme, "train_awemes": train_awemes(a.split_dir, unit_aweme)}
    all_out = {}
    for run in a.runs:
        all_out[run] = {}
        for split in a.splits:
            sc = np.load(os.path.join(run, f"scores_{split}.npz"))
            o = evaluate(sc, load_pairs(a.split_dir, split), nimg, split, seg=not a.no_seg, aweme=aweme)
            all_out[run][split] = o
            print(os.path.basename(os.path.normpath(run)), split, json.dumps(_round(o)))
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(all_out, f, ensure_ascii=False, indent=1)
        print(f"[seg_auc] -> {a.json}")


if __name__ == "__main__":
    main()