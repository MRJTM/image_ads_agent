#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 统一评测 harness（spec: shared_context/code_dev/20261208_1715_ctr_v5_data_split.md §2.3）。

核心作用：
  基于 v5 冻结切分与各模型 seed 产出的 unit 级分数文件，计算四大核心指标——
  `inter_auc`（同 url 内 pair）、`cross_auc`（跨 url pair）、`iso_inter_auc` / `iso_cross_auc`
  （url 未在训练集 `train_urls` 出现）——以及规范化落地页 `strict_iso_*`、natural 对照附表和
  URL 聚类 bootstrap 95% 置信区间（默认 `dyadic`）。各评测脚本清单见 `code/reward/ctr/eval/README.md`。

输入（默认切分路径基于 `code.paths.REPO_ROOT` 解析为 `<repo>/tmp/...`）：
  --split-dir  v5 冻结切分目录（train_pairs.csv / val_pairs.csv / test_pairs.csv / split.json）
  --run-dir    模型 run 目录（自动找 scores*.npz），或 --scores 显式给 npz 列表
               npz 里是 unit 行号 → 分数（键 `unit` + `score`，也接受 `scores`）；多个文件按 seed 合并
               （文件名 `_s42.npz` / `_seed42.npz`，或父目录 `seed42/`，都没有则 seed=0）

输出：
  - `evaluate(...)` 返回结构化 dict（含 `meta` / `split_windows` / `metrics` / `summary`）；
  - CLI 入口落盘 `eval_v5.json` 与 `eval_v5_report.md`，供 `train_ctr_rm_v5.py` 回填各 seed `metrics.json` 与 `arms_summary.md`。

与其他模块的关系：
  - 仅依赖 `code.paths.REPO_ROOT` 与 `numpy`（不依赖 torch）；
  - 被 `train/train_ctr_rm_v5.py`（import 或子进程）、`data/split_v5.py`（复用 `normalize_url`）与 `tests/test_v5_data.py` 调用；
  - 本文件参与 `train_ctr_rm_v5.CODE_FILES` 的 `code_md5` 指纹计算；`evaluate(...)` 签名冻结不变。

4 个 test 指标（都只在 is_ctr20=1 的 pair 上算，AUC = pair 级 pooled AUC，ties 记 0.5）：
  inter_auc      test 全部 inter pair
  cross_auc      test 全部 cross pair
  iso_inter_auc  test 中 url_a == url_b 且该 url ∉ train_urls 的 pair
  iso_cross_auc  test 中 url_a != url_b 且两侧 url 都 ∉ train_urls 的 pair
val 上同样算这 4 个（iso 相对 train_urls）；train 只算 inter/cross（in-sample，作训练监控）。

strict iso 附表（主 4 指标定义不变）：把 URL 规范化（去 query/fragment、host 小写、去 www.、去尾部 /）后
    再判 train_urls 与 same_url，得到 strict_iso_inter_auc / strict_iso_cross_auc。主 iso 口径是「精确 URL 串
    未在训练集出现」（owner 定义），strict 附表用来量化「落地页级未见」与它的差异。

CI：bootstrap B=2000（--B），bootstrap 随机种子 --seed（默认 0）；同一套重采样权重用于所有模型 seed（配对）。
    默认 `--cluster dyadic`：单 URL 池、无 URL 内层重采样。inter pair 权重 = w[u]；cross pair 权重 = w[u_a]×w[u_b]，
    两侧 URL 映射到同一词表，同一 URL 跨 pair 共享权重（保留相关性、严格定向不变）。
    `two_way`（两侧 URL 各自重采样 + 内层）/ `url_a`（单侧，原口径）/ `urlpair`（无序 URL 对）保留为对照。

natural 对照：若 split 目录有 `test_pairs_natural.csv`，额外报 cross_auc_natural / iso_cross_auc_natural
    （同分数、同 mask 定义，只是 pair 集合换成 test 窗口全部 eligible ctr20 cross 的均匀抽样）；主指标不变。

缺分数：train 窗口允许「所有 seed 都没覆盖」时 skipped（训练侧通常只产 val/test 分数）；val/test 缺分或
    NaN/Inf 一律 AssertionError。load_scores 断言 unit>=0 且 score 全有限。

用法：
  python3 code/reward/ctr/eval/eval_harness_v5.py \
    --split-dir tmp/benchmark/20260809_20261129_feed/train_val_test/20261208_image_ctr_reward_v5 \
    --run-dir tmp/output/<ts>_ctr_v5/both/seed42 \
    --out tmp/output/<ts>_ctr_v5/both/seed42/eval_v5.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import re
import sys
import time
import warnings
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)       # <repo>/code/reward/ctr -> <repo>
DEFAULT_SPLIT = "tmp/benchmark/20260809_20261129_feed/train_val_test/20261208_image_ctr_reward_v5"
WIN_NAMES = ("train", "val", "test")
METRICS = {"train": ("inter_auc", "cross_auc"),
           "val": ("inter_auc", "cross_auc", "iso_inter_auc", "iso_cross_auc"),
           "test": ("inter_auc", "cross_auc", "iso_inter_auc", "iso_cross_auc")}
STRICT_METRICS = ("strict_iso_inter_auc", "strict_iso_cross_auc")
COLS = ("pair_type", "ua", "ub", "url_a", "url_b", "campaign_a", "campaign_b", "date_a", "date_b",
        "is_ctr20", "y_ctr20")


def resolve(p):
    """将相对路径解析为基于 `code.paths.REPO_ROOT` 的绝对路径，绝对路径原样返回。"""
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def log(msg):
    """带时间戳打印评测进度并立即刷新。"""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ 读切分
def read_pairs(path):
    """读取单个窗口 pair CSV，校验冻结列与 `is_ctr20=1` 的 `y_ctr20∈{0,1}`，返回列式 numpy 字典。"""
    buf = collections.defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = [c for c in COLS if c not in (rd.fieldnames or ())]
        assert not missing, f"{path}: 缺列 {missing}"
        for r in rd:
            for c in COLS:
                buf[c].append(r[c])
    n = len(buf["ua"])
    bad_y = [i for i in range(n)
             if buf["is_ctr20"][i] == "1" and buf["y_ctr20"][i] not in ("0", "1")]
    assert not bad_y, f"{path}: is_ctr20=1 但 y_ctr20 不是 0/1（行 {bad_y[:5]}，共 {len(bad_y)} 条）"
    return {
        "n": n,
        "type": np.array(buf["pair_type"], dtype=object),
        "ua": np.array(buf["ua"], np.int64),
        "ub": np.array(buf["ub"], np.int64),
        "url_a": np.array(buf["url_a"], dtype=object),
        "url_b": np.array(buf["url_b"], dtype=object),
        "is20": np.array([v == "1" for v in buf["is_ctr20"]], dtype=bool),
        "y": np.array([v == "1" for v in buf["y_ctr20"]], dtype=bool),
    }


def load_split(split_dir):
    """加载 `split.json` 及 train/val/test 三份 pair 表，返回 `(split_dict, train_urls_set, wins_dict)`。"""
    split_dir = resolve(split_dir)
    with open(os.path.join(split_dir, "split.json"), encoding="utf-8") as f:
        sp = json.load(f)
    files = sp.get("files", {})
    wins = {w: read_pairs(os.path.join(split_dir, files.get(w, f"{w}_pairs.csv"))) for w in WIN_NAMES}
    return sp, set(sp["train_urls"]), wins


def normalize_url(u):
    """URL 规范化：去 query/fragment、host 小写、去 `www.`、去尾部 `/`（scheme 保留）。"""
    u = (u or "").strip()
    if not u:
        return ""
    u = u.split("#", 1)[0].split("?", 1)[0]
    m = re.match(r"^([A-Za-z][A-Za-z0-9+.-]*)://([^/]*)(.*)$", u)
    if m:
        scheme, host, path = m.group(1).lower(), m.group(2).lower(), m.group(3)
        prefix = scheme + "://"
    else:
        host, sep, path = u.partition("/")
        host, path, prefix = host.lower(), sep + path, ""
    if host.startswith("www."):
        host = host[4:]
    return (prefix + host + path).rstrip("/")


def metric_masks(win, train_urls):
    """{metric: bool mask}，都已乘上 is_ctr20。

    主 4 指标按精确 URL 串（owner 定义）；strict_iso_* 为附表：URL 规范化后再判 train_urls / same_url。
    """
    is20 = win["is20"]
    inter = win["type"] == "inter"
    cross = win["type"] == "cross"
    nonempty = (win["url_a"] != "") & (win["url_b"] != "")
    seen_a = np.fromiter((u in train_urls for u in win["url_a"]), dtype=bool, count=win["n"])
    seen_b = np.fromiter((u in train_urls for u in win["url_b"]), dtype=bool, count=win["n"])
    same_url = win["url_a"] == win["url_b"]
    train_norm = {normalize_url(u) for u in train_urls}
    na = np.array([normalize_url(u) for u in win["url_a"]], dtype=object)
    nb = np.array([normalize_url(u) for u in win["url_b"]], dtype=object)
    seen_na = np.fromiter((u in train_norm for u in na), dtype=bool, count=win["n"])
    seen_nb = np.fromiter((u in train_norm for u in nb), dtype=bool, count=win["n"])
    same_norm = (na == nb) & (na != "")
    norm_nonempty = (na != "") & (nb != "")
    return {
        "inter_auc": is20 & inter,
        "cross_auc": is20 & cross,
        "iso_inter_auc": is20 & inter & same_url & ~seen_a & nonempty,
        "iso_cross_auc": is20 & cross & ~same_url & ~seen_a & ~seen_b & nonempty,
        "strict_iso_inter_auc": is20 & inter & same_norm & ~seen_na & (na != ""),
        "strict_iso_cross_auc": is20 & cross & ~same_norm & ~seen_na & ~seen_nb & norm_nonempty,
    }


# ------------------------------------------------------------------ 分数
def seed_of(path):
    """从分数文件名（`_s42`/`_seed42`）或父目录名（`seed42`）解析整型 seed，缺省返回 0。"""
    name = os.path.basename(path)
    m = re.search(r"(?:^|[._-])s(?:eed)?(\d+)(?=[._-]|\.npz$|$)", name)
    if m:
        return int(m.group(1))
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    m = re.search(r"seed[_-]?(\d+)", parent)
    return int(m.group(1)) if m else 0


def load_scores(paths):
    """-> {seed: {unit: score}}；同一 unit 在不同文件里分数必须一致。"""
    out = collections.defaultdict(dict)
    for p in paths:
        s = seed_of(p)
        with np.load(p, allow_pickle=False) as z:
            keys = set(z.files)
            assert "unit" in keys, f"{p}: npz 缺 'unit'"
            score_key = "score" if "score" in keys else ("scores" if "scores" in keys else None)
            assert score_key, f"{p}: npz 缺 'score'/'scores'"
            raw_unit = np.asarray(z["unit"])
            assert np.issubdtype(raw_unit.dtype, np.integer) or (
                np.issubdtype(raw_unit.dtype, np.floating)
                and np.isfinite(raw_unit).all()
                and np.array_equal(raw_unit, np.floor(raw_unit))
            ), f"{p}: unit 必须为整数（收到 dtype={raw_unit.dtype}）"
            unit = raw_unit.astype(np.int64).reshape(-1)
            score = np.asarray(z[score_key], np.float64).reshape(-1)
            assert len(unit) == len(score), f"{p}: unit/score 长度不一致"
            assert (unit >= 0).all(), f"{p}: unit 有负值（负索引会静默写到数组末尾）"
            assert np.isfinite(score).all(), f"{p}: score 含 NaN/Inf（模型发散或缺分数请先清理）"
            d = out[s]
            for u, v in zip(unit.tolist(), score.tolist()):
                if u in d and d[u] != v:
                    raise AssertionError(f"{p}: unit {u} 与同一 seed 的其它文件分数不一致")
                d[u] = v
    assert out, "没有读到任何分数文件"
    return dict(out)


def score_array(mapping):
    """将 `{unit: score}` 稠密化为长度 `max(unit)+1` 的 float64 查找表（未出现槽位填 NaN）。"""
    mx = max(mapping)
    a = np.full(mx + 1, np.nan)
    for u, v in mapping.items():
        a[u] = v
    return a


def _gather(a, ix):
    """安全取值：unit id 越界（分数文件只覆盖部分 unit）一律当作缺分数（NaN），不抛 IndexError。"""
    out = np.full(ix.shape, np.nan, np.float64)
    ok = (ix >= 0) & (ix < a.shape[0])
    out[ok] = a[ix[ok]]
    return out


# ------------------------------------------------------------------ AUC / bootstrap
def _prep(y, d):
    """按分数升序排一次，得到加权 AUC 需要的索引。ties = 0.5。"""
    o = np.argsort(d, kind="stable")
    ds = d[o]
    yy = y[o]
    lo = np.searchsorted(ds, ds, "left")
    hi = np.searchsorted(ds, ds, "right")
    pos_ix = np.flatnonzero(yy)
    return {"o": o, "pos_ix": pos_ix, "neg": (~yy).astype(np.float64),
            "lo_p": lo[pos_ix], "hi_p": hi[pos_ix]}


def _auc_rows(W, p):
    """W: (R, n) 每行的 pair 权重（pair 原始顺序）→ 每行加权 AUC。"""
    Ws = W[:, p["o"]]
    cs = np.cumsum(Ws * p["neg"], axis=1)              # cs[r, j] = 前 j 列（含 j）负例权重和
    less = np.where(p["lo_p"] > 0, cs[:, np.maximum(p["lo_p"] - 1, 0)], 0.0)
    eq = cs[:, np.maximum(p["hi_p"] - 1, 0)] - less     # 与正例同分的负例权重
    wp = Ws[:, p["pos_ix"]]
    num = (wp * (less + 0.5 * eq)).sum(1)
    den = wp.sum(1) * (Ws * p["neg"]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _codes(keys):
    """list -> (codes, K)，按首次出现顺序编号。"""
    code = {}
    codes = np.empty(len(keys), np.int64)
    for i, k in enumerate(keys):
        codes[i] = code.setdefault(k, len(code))
    return codes, len(code)


def _cluster_codes(win, mask, cluster="url_a"):
    """pair -> URL 簇码。url_a：每个 pair 归属 A 侧 URL（单聚类）；urlpair：无序 URL 对。"""
    if cluster == "urlpair":
        keys = [tuple(sorted((a, b))) for a, b in zip(win["url_a"][mask].tolist(), win["url_b"][mask].tolist())]
    else:
        keys = win["url_a"][mask].tolist()
    return _codes(keys)


def bootstrap(y, dmap, codes, B, seed, tag, chunk=128, codes_b=None, cross_rows=None):
    """URL 外层 + URL 内 pair 两层有放回重采样。返回 {seed: (B+1,) AUC}（第 0 行 = 点估计）。

    codes_b 不为 None 时做 two-way：cross 行的 pair 权重 = w_a × w_b（两侧 URL 各自重采样），
    inter 行仍只用 A 侧（= 该 pair 的 URL）权重；cross_rows 是长度 n 的 bool。
    """
    n = len(y)
    K = int(codes.max()) + 1 if n else 0
    rng = np.random.default_rng([int(seed), zlib.crc32(tag.encode("utf-8"))])
    outer = np.ones((B + 1, K), np.int32)
    if B > 0 and K > 1:
        outer[1:] = rng.multinomial(K, np.ones(K) / K, size=B)
    outer_b = None
    if codes_b is not None:
        Kb = int(codes_b.max()) + 1 if n else 0
        outer_b = np.ones((B + 1, Kb), np.int32)
        if B > 0 and Kb > 1:
            outer_b[1:] = rng.multinomial(Kb, np.ones(Kb) / Kb, size=B)
    inner = np.ones((B + 1, n), np.int16)
    order = np.argsort(codes, kind="stable")
    cs = codes[order]
    _, starts, counts = np.unique(cs, return_index=True, return_counts=True)
    for s, c in zip(starts.tolist(), counts.tolist()):
        if c > 1:
            inner[1:, order[s:s + c]] = rng.multinomial(c, np.ones(c) / c, size=B)
    res = {s: np.full(B + 1, np.nan) for s in dmap}
    preps = {s: _prep(y, d) for s, d in dmap.items()}
    if B == 0:
        for s in dmap:
            res[s][0] = _auc_rows(np.ones((1, n)), preps[s])[0]
        return res
    for r0 in range(1, B + 1, chunk):
        r1 = min(r0 + chunk, B + 1)
        W = inner[r0:r1].astype(np.float64) * outer[r0:r1][:, codes]
        if outer_b is not None:
            wb = outer_b[r0:r1][:, codes_b]
            W = np.where(cross_rows[None, :], W * wb, W)
        for s, p in preps.items():
            res[s][r0:r1] = _auc_rows(W, p)
    for s in dmap:                                   # 第 0 行：无权重（= 点估计），与重采样同一个估计量家族
        res[s][0] = _auc_rows(np.ones((1, n)), preps[s])[0]
    return res


def _codes_sorted(keys):
    """按 URL 字典序编号（与 pair 定向/出现顺序无关，保证整列翻转后码和 RNG 流一致）。"""
    vocab = sorted(set(keys))
    ix = {k: i for i, k in enumerate(vocab)}
    return np.array([ix[k] for k in keys], np.int64), len(vocab)


def bootstrap_dyadic(y, dmap, codes, B, seed, tag, chunk=128, codes_b=None, cross_rows=None, K=None):
    """单 URL 池 dyadic bootstrap（无 inner 重采样）。返回 {seed: (B+1,) AUC}。

    - inter：W = w[codes]（一个 URL 一个权重）。
    - cross：codes / codes_b 映射到同一 URL 词表，W = w[u_a] × w[u_b]；
      同一 URL 在不同 pair、不同侧共享同一个权重，保留 URL 层面的相关性。
    K = 共享词表大小（cross 时 codes_b 可能含 codes 里没有的 URL，不能只看 codes.max()）。
    第 0 行权重恒 1（= 点估计）。
    """
    n = len(y)
    U = int(K) if K is not None else (int(codes.max()) + 1 if n else 0)
    rng = np.random.default_rng([int(seed), zlib.crc32(tag.encode("utf-8"))])
    w = np.ones((B + 1, U), np.int32)
    if B > 0 and U > 1:
        w[1:] = rng.multinomial(U, np.ones(U) / U, size=B)
    res = {s: np.full(B + 1, np.nan) for s in dmap}
    preps = {s: _prep(y, d) for s, d in dmap.items()}
    if B == 0:
        for s in dmap:
            res[s][0] = _auc_rows(np.ones((1, n)), preps[s])[0]
        return res
    for r0 in range(1, B + 1, chunk):
        r1 = min(r0 + chunk, B + 1)
        W = w[r0:r1][:, codes].astype(np.float64)
        if codes_b is not None:
            W = np.where(cross_rows[None, :], W * w[r0:r1][:, codes_b], W)
        for s, p in preps.items():
            res[s][r0:r1] = _auc_rows(W, p)
    for s in dmap:
        res[s][0] = _auc_rows(np.ones((1, n)), preps[s])[0]
    return res


def _level(R):
    """R: dict seed -> (B+1,)；点估计 = 逐 seed 均值；CI 用同一套重采样下逐 seed 均值（第 0 行 = 点估计）。"""
    seeds = sorted(R)
    pts = np.array([R[s][0] for s in seeds], np.float64)
    with warnings.catch_warnings():                  # 重采样可能出现单类子集（AUC=nan），nanmean 会告警
        warnings.simplefilter("ignore", RuntimeWarning)
        point = float(np.nanmean(pts))
    seed_sd = float(np.nanstd(pts, ddof=1)) if len(pts) > 1 else 0.0
    out = {"point": point, "n_seeds": len(seeds), "seed_sd": seed_sd,
           "per_seed": {str(s): {"point": float(R[s][0])} for s in seeds}}
    B = R[seeds[0]].shape[0] - 1
    if B > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reps = np.nanmean(np.stack([R[s] for s in seeds], 0), axis=0)
            b = reps[1:]
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
        out["ci95"] = [float(lo), float(hi)]
        out["half_width"] = float((hi - lo) / 2)
        out["se_boot"] = float(np.nanstd(b, ddof=1))
        out["n_boot_nan"] = int(np.isnan(b).sum())
        for s in seeds:                              # 逐 seed 的 CI
            bb = R[s][1:]
            l2, h2 = np.nanpercentile(bb, [2.5, 97.5])
            out["per_seed"][str(s)].update({"ci95": [float(l2), float(h2)], "half_width": float((h2 - l2) / 2)})
    else:
        out["ci95"] = None
    return out


def eval_window(win, metric, mask, sa_by_seed, B, seed, cluster, window=""):
    """在单个窗口的单个指标子集上计算多 seed 点估计、URL 聚类 bootstrap CI 与覆盖率校验。

    参数：win=窗口 pair 字典，metric=指标名，mask=`(N,)` bool，sa_by_seed=`{seed: 分数查找表}`，
    B/seed/cluster=bootstrap 参数，window=窗口名（仅 `train` 允许全 seed 完全未覆盖时 skipped）。
    返回含 `n_pairs`/`n_clusters`/`point`/`ci95`/`half_width`/`per_seed` 的字典。
    """
    idx = np.flatnonzero(mask)
    y = win["y"][idx]
    n_pos = int(y.sum())
    info = {"n_pairs": int(len(idx)), "n_pos": n_pos, "n_neg": int(len(idx) - n_pos)}
    if len(idx) == 0 or n_pos == 0 or n_pos == len(idx):
        info.update({"point": None, "ci95": None, "per_seed": {}, "warn": "单类或空子集，AUC 无定义"})
        return info
    codes_b, cross_rows = None, None
    is_cross = (win["type"][idx] == "cross")
    if cluster == "dyadic":
        if is_cross.any():
            cross_rows = is_cross
            keys_a = win["url_a"][idx].tolist()
            keys_b = win["url_b"][idx].tolist()
            vocab = sorted(set(keys_a) | set(keys_b))   # 两侧同一词表；字典序与定向无关
            ix = {k: i for i, k in enumerate(vocab)}
            codes = np.array([ix[k] for k in keys_a], np.int64)
            codes_b = np.array([ix[k] for k in keys_b], np.int64)
            K = len(vocab)
            info["n_clusters_b"] = int(K)
        else:                                            # inter-only：单一 URL 池
            codes, K = _codes_sorted(win["url_a"][idx].tolist())
    elif cluster == "two_way" and is_cross.any():
        cross_rows = is_cross
        # 两侧 URL 取 canonical 顺序（min/max），保证 A/B 随机定向对调后簇码完全不变 → CI 也不变
        ends = [(min(a, b), max(a, b)) for a, b in
                zip(win["url_a"][idx].tolist(), win["url_b"][idx].tolist())]
        codes, K = _codes([e[0] for e in ends])
        codes_b, K_b = _codes([e[1] for e in ends])
        info["n_clusters_b"] = int(K_b)
    else:                                              # inter-only：two_way 退化为单侧 URL 聚类
        codes, K = _cluster_codes(win, mask, "url_a" if cluster == "two_way" else cluster)
    info["n_clusters"] = int(K)
    dmap, missing = {}, {}
    for s, a in sa_by_seed.items():
        ua, ub = _gather(a, win["ua"][idx]), _gather(a, win["ub"][idx])
        d = ua - ub
        n_missing = int((~np.isfinite(d)).sum())
        if n_missing:
            missing[s] = (n_missing, len(d))
            continue
        dmap[s] = d
    if missing:
        # 只有 train 允许「所有 seed 都完全没覆盖」时跳过（训练侧通常只落 val/test 分数）；
        # val/test 缺分、任何窗口的部分缺分、或只剩部分 seed 可用，一律报错，不能静默丢指标。
        all_seeds_gone = len(missing) == len(sa_by_seed) and all(nm == tot for nm, tot in missing.values())
        if window == "train" and all_seeds_gone:
            info.update({"point": None, "ci95": None, "per_seed": {},
                         "skipped": "train 窗口 unit 不在分数文件里（训练侧通常只产出 val/test 分数）"})
            return info
        detail = "；".join(f"seed {s}: {nm}/{tot}" for s, (nm, tot) in sorted(missing.items()))
        raise AssertionError(f"分数覆盖不全（窗口 {window or '?'}, metric {metric}）：{detail}")
    tag = f"{metric}/{cluster}"
    if cluster == "dyadic":
        R = bootstrap_dyadic(y, dmap, codes, B, seed, tag, codes_b=codes_b, cross_rows=cross_rows, K=K)
    else:
        R = bootstrap(y, dmap, codes, B, seed, tag, codes_b=codes_b, cross_rows=cross_rows)
    info.update(_level(R))
    return info


# ------------------------------------------------------------------ 报告 / main
def write_report(path, res, meta, metrics=None):
    """将评测结果字典格式化为 Markdown 表格报告（分 train/val/test 三节，含 AUC、95% CI 与半宽）。"""
    metrics = metrics or METRICS
    lines = ["# CTR RM v5 eval", "",
             f"- split: `{meta['split_dir']}`", f"- scores: {len(meta['score_files'])} 个文件，seeds={meta['seeds']}",
             f"- bootstrap: B={meta['B']}，cluster={meta['cluster']}，bootstrap seed={meta['bootstrap_seed']}"]
    if meta.get("natural_file"):
        lines.append(f"- natural 对照: `{meta['natural_file']}`（{meta.get('n_pairs_natural', 0):,} 条，仅附表）")
    lines.append("")
    for w in WIN_NAMES:
        lines += [f"## {w}", "", "| 指标 | pair 数 | pos | URL 簇 | AUC | 95% CI | 半宽 |",
                  "|---|---:|---:|---:|---:|---|---:|"]
        for m in metrics[w]:
            v = res[w][m]
            if v.get("point") is None:
                note = "skip（无分数）" if v.get("skipped") else "n/a"
                lines.append(f"| {m} | {v['n_pairs']:,} | {v['n_pos']:,} | - | {note} | - | - |")
                continue
            ci = v.get("ci95")
            lines.append(f"| {m} | {v['n_pairs']:,} | {v['n_pos']:,} | {v.get('n_clusters', 0):,} | "
                         f"{v['point']:.4f} | {'' if ci is None else '[%.4f, %.4f]' % tuple(ci)} | "
                         f"{'' if ci is None else '%.4f' % v['half_width']} |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _check_window_coverage(win, sa_by_seed, window):
    """检查窗口内全部 pair 的 ua/ub 是否在每个 seed 的分数里都有有限值。"""
    if win["n"] == 0:
        return
    units = np.unique(np.concatenate([win["ua"], win["ub"]]))
    missing = {}
    for s, a in sa_by_seed.items():
        vals = _gather(a, units)
        n_missing = int((~np.isfinite(vals)).sum())
        if n_missing:
            missing[s] = (n_missing, len(units))
    if missing:
        detail = "；".join(f"seed {s}: {nm}/{tot}" for s, (nm, tot) in sorted(missing.items()))
        raise AssertionError(f"分数覆盖不全（窗口 {window}）：{detail}")


def evaluate(split_dir, score_paths, B=2000, seed=0, cluster="dyadic", quiet=False):
    """核心入口（训练代码可直接 import 调用）。返回 eval_v5.json 的 payload（dict）。"""
    t0 = time.time()
    split_dir = resolve(split_dir)
    score_paths = [resolve(p) for p in score_paths]
    split_json, train_urls, wins = load_split(split_dir)
    sc = load_scores(score_paths)
    seeds = sorted(sc)
    if not quiet:
        log(f"eval_v5: split={split_dir} seeds={seeds} files={len(score_paths)} train_urls={len(train_urls)}")
    sa_by_seed = {s: score_array(m) for s, m in sc.items()}
    n_units = len(set().union(*[set(m) for m in sc.values()])) if sc else 0
    metrics = {w: list(METRICS[w]) for w in WIN_NAMES}
    res = {}
    strict_info = {}
    for w in WIN_NAMES:
        if w in ("val", "test"):
            _check_window_coverage(wins[w], sa_by_seed, w)
        res[w] = {}
        masks = metric_masks(wins[w], train_urls)
        for m in METRICS[w]:
            Bw = 0 if (w == "train" or B <= 0) else B
            res[w][m] = eval_window(wins[w], m, masks[m], sa_by_seed, Bw, seed, cluster, window=w)
            if not quiet:
                log(f"  {w}/{m}: n={res[w][m]['n_pairs']} point={res[w][m].get('point')}")
        if w in ("val", "test"):
            strict_info[w] = {}
            for m in STRICT_METRICS:
                Bw = 0 if B <= 0 else B
                res[w][m] = eval_window(wins[w], m, masks[m], sa_by_seed, Bw, seed, cluster, window=w)
                metrics[w].append(m)
                main_m = "iso_inter_auc" if "inter" in m else "iso_cross_auc"
                strict_info[w][m] = {"n_pairs": res[w][m]["n_pairs"],
                                     "main_metric": main_m, "main_n_pairs": res[w][main_m]["n_pairs"]}
                if not quiet:
                    log(f"  {w}/{m}: n={res[w][m]['n_pairs']} point={res[w][m].get('point')}")
    nat_path = os.path.join(split_dir, "test_pairs_natural.csv")
    nat_meta = {}
    if os.path.exists(nat_path):
        nat = read_pairs(nat_path)
        _check_window_coverage(nat, sa_by_seed, "test_natural")
        nmask = metric_masks(nat, train_urls)
        for name, src in (("cross_auc_natural", "cross_auc"), ("iso_cross_auc_natural", "iso_cross_auc")):
            res["test"][name] = eval_window(nat, name, nmask[src], sa_by_seed,
                                            0 if B <= 0 else B, seed, cluster, window="test")
            metrics["test"].append(name)
            if not quiet:
                log(f"  test/{name}: n={res['test'][name]['n_pairs']} point={res['test'][name].get('point')}")
        nat_meta = {"natural_file": os.path.relpath(nat_path, REPO) if nat_path.startswith(REPO) else nat_path,
                    "n_pairs_natural": nat["n"]}
    meta = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "task": "CTR RM v5 eval harness",
            "spec": "shared_context/code_dev/20261208_1715_ctr_v5_data_split.md",
            "split_dir": split_dir,
            "score_files": [os.path.relpath(p, REPO) if p.startswith(REPO) else p for p in score_paths],
            "seeds": seeds, "B": B, "bootstrap_seed": seed, "cluster": cluster,
            "n_units_scored": int(n_units), "n_train_urls": len(train_urls),
            "strict_iso": strict_info, **nat_meta,
            "numpy": np.__version__, "python": sys.version.split()[0],
            "elapsed_sec": round(time.time() - t0, 1)}
    return {"meta": meta, "split_windows": split_json.get("windows", {}), "metrics": res,
            "summary": {w: {m: res[w][m].get("point") for m in metrics[w]} for w in WIN_NAMES}}


def main():
    """CLI 入口：收集 `--run-dir`/`--scores` 下的全部 `scores*.npz`，调用 `evaluate` 并写入 JSON 与 Markdown 报告。"""
    ap = argparse.ArgumentParser(description="CTR RM v5 eval harness（4 指标 + URL 两层 bootstrap）")
    ap.add_argument("--split-dir", default=DEFAULT_SPLIT)
    ap.add_argument("--run-dir", nargs="+", default=[], help="模型 run 目录（自动找 scores*.npz，支持一层子目录）")
    ap.add_argument("--scores", nargs="+", default=[], help="显式给 npz 列表（与 --run-dir 二选一或混用）")
    ap.add_argument("--out", default="", help="输出 eval_v5.json（默认写到第一个分数文件所在目录）")
    ap.add_argument("--report", default="", help="输出 report.md（默认与 --out 同目录）")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap 随机种子")
    ap.add_argument("--cluster", choices=("dyadic", "two_way", "url_a", "urlpair"), default="dyadic",
                    help="bootstrap 聚类：dyadic（默认，单 URL 池 + 无 inner；cross 权重 w_a×w_b）/ "
                         "two_way（两侧 URL 各自重采样 + inner）/ url_a（单侧，原口径）/ 无序 URL 对")
    a = ap.parse_args()
    paths = [resolve(p) for p in a.scores]
    for d in a.run_dir:
        d = resolve(d)
        found = sorted(glob.glob(os.path.join(d, "scores*.npz")))
        if not found:                                  # 允许给上层目录（<model>/ 下的 seed42/ 等）
            found = sorted(glob.glob(os.path.join(d, "**", "scores*.npz"), recursive=True))
        assert found, f"{d}: 没有 scores*.npz"
        paths.extend(found)
    paths = sorted(set(paths))
    assert paths, "必须给 --run-dir 或 --scores"
    payload = evaluate(a.split_dir, paths, B=a.B, seed=a.seed, cluster=a.cluster)
    out = a.out or os.path.join(os.path.dirname(paths[0]), "eval_v5.json")
    rep = a.report or os.path.join(os.path.dirname(os.path.abspath(out)), "eval_v5_report.md")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    metrics = {w: list(METRICS[w]) for w in WIN_NAMES}
    metrics["val"] += list(STRICT_METRICS)
    metrics["test"] += list(STRICT_METRICS)
    if payload["meta"].get("natural_file"):
        metrics["test"] += ["cross_auc_natural", "iso_cross_auc_natural"]
    write_report(rep, payload["metrics"], payload["meta"], metrics)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=1))
    print(json.dumps({"out": out, "report": rep, "secs": payload["meta"]["elapsed_sec"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()