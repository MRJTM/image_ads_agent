#!/usr/bin/env python3
"""CTR RM v3 / v3.1 模型与训练脚本：视觉去文字子空间投影（INLP/SVD）+ 显式 OCR 文本头 + 生成对照 pair 约束。

核心作用：
  解决 v2 视觉塔（I0）从图片中隐式抓取图内文字导致的文字偏好偏差：先对每张 carousel 图的 CLIP-L/14 向量做
  正交投影 `P = I - U U^T` 抹除文字子空间，再由独立小 MLP `g(t)` 显式学习非单调的图内文字偏好，
  并可选联合生成 tie pair（orig vs notext）及 v3.1 的 clean > garbled 排序损失。
  v1..v5 与 v3/v3.1/v3.2 版本差异见 `code/reward/ctr/model/README.md`。

输入（carousel 图 + OCR 文本特征 + struct，URL 解析得到的图不进 CTR 输入）：
  - 真实样本：复用 `ctr_rm_v2.CTRDataV2("I0")`（`V (B,8,768)`、`M (B,8)`、`title/query (B,768)`、`struct (B,88)`）
    外加 `ocr/ocr_lines.jsonl` 提取的 6 维（或 `ocr_rich` 798 维）carousel 级 OCR 文本特征 `tfeat`；
  - 生成对照集：`--gen-dirs` 指向 `data/gen_feats.py` / `make_overlay_set.py` 产出的 `manifest.json` + `vision_l14.npz` + OCR。

输出：
  - 每个 `<name>/<split>_s<seed>/` 产出 `best.pt`（自包含 `CTRRewardModelV3`，内置 `mu`/`U`/`probe_w`/`probe_b`/`t_max` buffer）、
    `scores.npz`、`all_unit_scores.npy`、`gen_scores.json`、`settings.json`、`metrics.jsonl`、`done.json`；
  - 供 `eval/eval_v3.py`、`eval/eval_v31.py` 以及 `ctr_rm_v3_2.py`（作为锚定模型与基类工具）消费。

与其他模块的关系：
  - 依赖 `ctr_rm_v2`（`CTRDataV2`、`CTRRewardModelV1`、`split_sets`、`epoch_items`）与 `eval/v3common.py`（路径与阈值常量）；
  - 被 `ctr_rm_v3_2.py`、`eval/eval_v3.py`、`eval/eval_v31.py` 导入复用；训练入口见 `train/train_ctr_rm_v3.py`。

CTR RM v3 training: I0 (v2, ctr20 label) + text-null CLIP projection + explicit text head + generated tie pairs.

Score of a carousel (V = CLIP-L/14 image features ≤8×768, M mask, title/query text features, struct):
    s = I0_net(P·V, M, title, query, struct)  +  g(t)
  P     projection removing a text subspace U from every image feature: x − U Uᵀ (x − μ)
        U = [real INLP-k directions (ridge CLIP→has_text from real OCR; no CTR labels)]
            ∪ [top-k PCs of (orig − notext) image-feature diffs of generated tie pairs of the TRAINING cases]
  g     small MLP on carousel text features t (6-d: mean/cover of [√area, has_text, heavy]), fit on real pairs
        → can learn the non-monotone real shape (light > none ≈ heavy). t comes from
        OCR (--text ocr; RL scoring then runs RapidOCR) or from a CLIP probe on the unprojected V (--text probe).
  tie   generated orig/notext pairs (same plan, seed, refs), BCE(s_orig − s_notext, 0.5)·λ (--tie-w),
        only pairs whose case campaign is in the training folds of the split.
Splits as v2 (f0–f4, B, OOT) plus ALL (deploy: all pairs + all tie pairs).
Outputs per run: settings.json, metrics.jsonl, best.pt (self-contained CTRRewardModelV3), scores.npz (test units),
gen_scores.json (every generated carousel, for the case-CV text-shift check), done.json.

  CUDA_VISIBLE_DEVICES=0 python ctr_rm_v3.py --exp tmp/output/<ts>_ctr_rm_v3_train --name A3 \
      --real-k 16 --gen-k 8 --text ocr --tie-w 0
Data dir: CTR_V3_FEED=<tmp/benchmark/<window>_feed> (needs labels_v2_*.csv, cv_folds_v2.json,
embedding/, ocr/ocr_lines.jsonl); generated pairs: --gen-dirs (comma list of gen_feats.py outputs).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C
from code.reward.ctr.model import ctr_rm_v2 as v2

SPLITS = ["f0", "f1", "f2", "f3", "f4", "B", "OOT", "ALL"]
TDIM = 6
RICH_DIM = TDIM + 24 + 768   # + OCR stats12 (mean, cover) + mean CLIP text emb of OCR text


def tdim_of(mode):
    """按 `text_mode` 返回显式文本分支输入维度：`ocr_rich` 为 798，其余为 6。"""
    return RICH_DIM if mode == "ocr_rich" else TDIM


def rich_extra(stats12, emb):
    """将逐图 OCR 12 维统计与 768 维文本向量聚合成 792 维 carousel 特征：`[stats 均值, 封面 stats, emb 均值]`。"""
    s = np.asarray(stats12, np.float32); e = np.asarray(emb, np.float32)
    if len(s) == 0:
        return np.zeros(24 + 768, np.float32)
    return np.concatenate([s.mean(0), s[0], e.mean(0)]).astype(np.float32)
LAM = 10.0


# ------------------------------------------------------------------ text features
def img_text_feats(area, chars):
    """单张图的 3 维 OCR 特征：`[√area, has_text, is_heavy]`（阈值统一取 `v3common.tbc`）。"""
    has = float(area >= C.tbc.NONE_AREA and chars >= C.tbc.NONE_CHARS)
    return [math.sqrt(max(0.0, area)), has, float(has and area >= C.tbc.HEAVY_AREA)]


def carousel_tfeat(per_img):
    """将轮播内逐图 3 维特征 `[√area, has, heavy]` 聚合成 6 维 carousel 向量 `[全图均值(3), 首图(3)]`。"""
    a = np.asarray(per_img, np.float32).reshape(-1, 3)
    if len(a) == 0:
        return np.zeros(TDIM, np.float32)
    return np.concatenate([a.mean(0), a[0]]).astype(np.float32)


def ocr_per_image(path):
    """解析 `ocr_lines.jsonl`，返回 `{aweme: {img_idx: [√area, has, heavy]}}`（过滤低置信度 OCR 行）。"""
    out = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        W, H = float(r.get("w") or 0), float(r.get("h") or 0)
        area, chars = 0.0, 0
        if W > 0 and H > 0:
            for ln in r.get("lines") or []:
                if float(ln.get("c") or 0) < C.tbc.MIN_CONF:
                    continue
                area += C.tbc.poly_area(ln["box"])
                chars += sum(ch.isalnum() for ch in str(ln.get("t") or ""))
            area = min(1.0, area / (W * H))
        out[str(r["aweme"])][int(r["idx"])] = img_text_feats(area, chars)
    return out


def ridge(X, y, lam=LAM):
    """闭式岭回归 `(X^T X + lam·I)^{-1} X^T y`，用于 INLP 与 CLIP 文字线性探针拟合。"""
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def inlp(Xc, y, k, lam=LAM):
    """Iterative Nullspace Projection：迭代拟合 `k` 个正交岭回归方向以剥离线性可预测的文字子空间。

    参数：Xc `(N, D)` 已中心化视觉特征，y `(N,)` has_text 标签，k=移除方向数。
    返回：`(k, D)` float32 正交基矩阵（行向量单位正交）。
    """
    U, Xp = [], Xc.copy()
    for _ in range(k):
        w = ridge(Xp, y - y.mean(), lam)
        # Gram-Schmidt 再正交化，防止数值误差导致后续投影基不严格正交
        for u in U:
            w = w - (w @ u) * u
        w = w / np.linalg.norm(w)
        U.append(w)
        Xp = Xp - np.outer(Xp @ w, w)
    return np.stack(U) if U else np.zeros((0, Xc.shape[1]), np.float32)


# ------------------------------------------------------------------ model
class CTRRewardModelV3(nn.Module):
    """自包含的 v3 打分器：视觉正交投影 `P` + `CTRRewardModelV1` 主干 + 可选显式文本头 `g(t)`。

    持久化 buffer：`mu (D,)`、`U (k, D)`（去字投影子空间）、`probe_w (3, D)` / `probe_b (3,)`（`text_mode='probe'` 用）、
    可选 `t_max (6,)`（v3.1 训练集 99 分位截断上限，防止外推到 100% 满屏文字）。
    """

    def __init__(self, struct_dim, dim=768, text_mode="none", dropout=0.3, t_clip=False):
        tdim = tdim_of(text_mode)
        super().__init__()
        self.t_clip = t_clip
        if t_clip:   # v3.1: clamp text features to the training range (no extrapolation to e.g. 100% text area)
            self.register_buffer("t_max", torch.full((TDIM,), float("inf")))
        self.base = v2.CTRRewardModelV1(struct_dim=struct_dim, vision_dim=dim, text_dim=dim, vision_arch="pool",
                                      fusion="concat", adapter=False)
        for m in self.base.modules():
            if isinstance(m, nn.Dropout):
                m.p = dropout
        self.text_mode = text_mode
        # mu / U / probe_* 均以 buffer 存进 state_dict，使推理侧单靠 best.pt 即可自包含复现投影与探针
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("U", torch.zeros(0, dim))
        self.register_buffer("probe_w", torch.zeros(3, dim))
        self.register_buffer("probe_b", torch.zeros(3))
        if text_mode != "none":
            h = 32 if text_mode == "ocr_rich" else 16
            # 显式文字分支：两层轻量 MLP（tdim → h → 1，post-activation Dropout），学习 light > none ≈ heavy 非单调形状
            self.g = nn.Sequential(nn.Linear(tdim, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, 1))

    def project(self, V):
        """对图像向量 `V (..., D)` 剔除已拟合文字子空间 `U (k, D)`：`V - ((V - mu) U^T) U`。"""
        if self.U.shape[0] == 0:
            return V
        return V - ((V - self.mu) @ self.U.T) @ self.U

    def probe_tfeat(self, V, M):
        """用冻结的 CLIP 线性探针从投影前的 `V (B, N, D)` 预测 6 维文字特征 `[均值(3), 首图(3)]`，不依赖线上 OCR。"""
        p = (V - self.mu) @ self.probe_w.T + self.probe_b             # (B, N, 3): √area, has, heavy
        p = torch.stack([p[..., 0].clamp(0, 1), p[..., 1].clamp(0, 1), p[..., 2].clamp(0, 1)], -1)
        Mf = M.float().unsqueeze(-1)
        mean = (p * Mf).sum(1) / Mf.sum(1).clamp_min(1)
        return torch.cat([mean, p[:, 0]], -1)

    def score(self, V, M, title, query, struct, tfeat=None):
        """前向打分：`base.score(P·V, ...) + g(t)`。返回 `(B,)` float32。

        注意 `project(V)` 之后必须重新乘 `M` 清零填充槽（因 `V - mu` 会把原全零填充槽拉成非零向量）。
        """
        Vp = self.project(V) * M.unsqueeze(-1)
        s = self.base.score(Vp, M, title, query, struct).reshape(-1)
        if self.text_mode == "none":
            return s
        if self.text_mode == "probe" or tfeat is None:
            tfeat = self.probe_tfeat(V, M)
        if self.t_clip:
            # 仅对前 6 维连续面积/存在统计做上限截断，保留 ocr_rich 后续 792 维特征不变
            tfeat = torch.cat([torch.minimum(tfeat[:, :TDIM], self.t_max), tfeat[:, TDIM:]], 1)
        return s + self.g(tfeat).reshape(-1)


# ------------------------------------------------------------------ data
class CTRDataV3:
    """v3/v3.1/v3.2 共用数据容器：包装 `CTRDataV2("I0")`，补充真实图 OCR 矩阵与生成对照集（tie / garble）。"""
    def __init__(self, dev, gen_dirs, text_mode="none"):
        self.dev = dev
        self.text_mode = text_mode
        self.d = v2.CTRDataV2("I0", dev, data_dir=str(C.FEED), folds_path=str(C.FOLDS),
                         vision_emb=str(C.VISION_NPZ), text_emb=str(C.TEXT_NPZ))
        units = C.load_units()
        self.units = units
        self.u_fold = np.array([u["fold"] for u in units])
        aws = sorted(self.d.aw_ix, key=self.d.aw_ix.get)
        ocr = ocr_per_image(C.OCR_LINES)
        n_img = self.d.M.sum(1).cpu().numpy()
        T = np.zeros((len(aws), tdim_of(text_mode)), np.float32)
        if text_mode == "ocr_rich":
            o_st = C.load_npz(C.OCR_STATS)
            o_em = C.load_npz(C.OCR_EMB)
        self.aw_has_ocr = np.zeros(len(aws), bool)
        img_rows, img_lab = [], []
        for i, a in enumerate(aws):
            o = ocr.get(a, {})
            per = [o[j] for j in range(int(n_img[i])) if j in o]
            if len(per) == int(n_img[i]) and per:
                T[i, :TDIM] = carousel_tfeat(per)
                if text_mode == "ocr_rich" and a in o_st:
                    k = int(n_img[i])
                    T[i, TDIM:] = rich_extra(o_st[a][:k], o_em[a][:k])
                self.aw_has_ocr[i] = True
                for j, f in enumerate(per):
                    img_rows.append((i, j)); img_lab.append(f)
        self.T_aw = torch.tensor(T, device=dev)
        # real image matrix for INLP / probe (subsample for speed)
        V = self.d.V.cpu().numpy()
        rows = np.array(img_rows)
        X = V[rows[:, 0], rows[:, 1]]
        self.X_real = X.astype(np.float32)
        self.Y_real = np.asarray(img_lab, np.float32)
        self.img_aw = rows[:, 0]
        self.mu = self.X_real.mean(0)
        u_awi = self.d.u_aw.cpu().numpy()
        self.u_awi = u_awi
        self.aw_max_date = np.zeros(len(aws), np.int64)
        np.maximum.at(self.aw_max_date, u_awi, self.d.u_date)
        # generated tie pairs
        self.gen = self._load_gen(gen_dirs)

    def _load_gen(self, gen_dirs):
        last = {}
        for i, u in enumerate(self.units):
            if u["aweme"] not in last or int(u["date"]) >= int(self.units[last[u["aweme"]]]["date"]):
                last[u["aweme"]] = i
        items = []
        for gd in [g for g in gen_dirs if g]:
            gd = Path(gd)
            man = json.load(open(gd / "manifest.json"))
            vis = C.load_npz(gd / "vision_l14.npz")
            ocr = ocr_per_image(gd / "ocr_lines.jsonl") if (gd / "ocr_lines.jsonl").is_file() else {}
            rich = self.text_mode == "ocr_rich"
            if rich:
                g_st = C.load_npz(gd / "ocr_image_stats.npz"); g_em = C.load_npz(gd / "ocr_emb_l14.npz")
            for it in man:
                k = it["key"]
                if k not in vis or str(it["carousel_id"]) not in last:
                    continue
                v = vis[k][:v2.MAXI]
                o = ocr.get(k, {})
                per = [o.get(j, [0.0, 0.0, 0.0]) for j in range(len(v))]
                t = carousel_tfeat(per)
                if rich:
                    t = np.concatenate([t, rich_extra(g_st[k][:len(v)], g_em[k][:len(v)])])
                items.append({"src": gd.name, "key": k, "pair": k.rsplit("|", 1)[0] + "@" + gd.name,
                              "variant": it["variant"], "case": str(it["carousel_id"]),
                              "uid": last[str(it["carousel_id"])], "V": v.astype(np.float32), "t": t})
        by = collections.defaultdict(dict)
        for it in items:
            by[it["pair"]][it["variant"]] = it
        pairs = [(p["orig"], p["notext"]) for p in by.values() if "orig" in p and "notext" in p]
        # v3.1 synthetic overlay set (make_overlay_set.py): clean vs garbled text at the same area level
        garble = [(p[f"clean_{lv}"], p[f"garbled_{lv}"]) for p in by.values() for lv in ("light", "heavy", "full", "light_edge")
                  if f"clean_{lv}" in p and f"garbled_{lv}" in p]
        return {"items": items, "pairs": pairs, "garble": garble}

    def gen_tensors(self, its):
        """将生成 carousel 条目列表打包为 `CTRRewardModelV3.score` 所需的 6 元张量 `(V, M, title, query, struct, T)`。"""
        n = len(its)
        V = torch.zeros(n, v2.MAXI, 768, device=self.dev); M = torch.zeros(n, v2.MAXI, dtype=torch.bool, device=self.dev)
        uid = torch.tensor([it["uid"] for it in its], device=self.dev)
        for i, it in enumerate(its):
            k = len(it["V"])
            V[i, :k] = torch.from_numpy(it["V"]).to(self.dev); M[i, :k] = True
        st = self.d.struct[uid].clone()
        st[:, v2.STRUCT_DIM - 2] = M.sum(1).float() / v2.MAXI
        T = torch.tensor(np.stack([it["t"] for it in its]), device=self.dev)
        return V, M, self.d.title[uid], self.d.query.unsqueeze(0).expand(n, -1), st, T

    def unit_inputs(self, uids):
        """按 unit 行号 `uids (B,)` 取出真实样本的 6 元输入 `(V, M, title, query, struct, T)`。"""
        aw = self.d.u_aw[uids]
        q = self.d.query.unsqueeze(0).expand(len(uids), -1)
        return self.d.V[aw], self.d.M[aw], self.d.title[uids], q, self.d.struct[uids], self.T_aw[aw]


def split_sets(data, split):
    """按 v2 折定义切分 ctr20 训练 pair 与测试 unit；额外支持 `ALL`（全量部署，无测试集）。返回 `(items, camps, test_u)`。"""
    d = data.d
    if split == "ALL":
        tr_p = np.ones(len(d.p_camp), bool)
        te_u = np.zeros(d.n_units, bool)
    else:
        items, camps, te = v2.split_sets(d, split, "ctr20")
        tr_p = np.zeros(len(d.p_camp), bool); tr_p[items] = True
        te_u = np.zeros(d.n_units, bool); te_u[te] = True
        return items, camps, np.flatnonzero(te_u)
    m = tr_p & d.p_is20
    items = np.flatnonzero(m)
    return items, d.p_camp[items], np.flatnonzero(te_u)


def gen_train_mask(data, split, pairs, date_filter=False):
    """generated pairs usable for training in this split: case fold ≠ test fold (f-splits); fold ≠ B for split B;
    v3.1 (date_filter): for OOT only cases whose carousel has NO unit on/after the cutoff (strictly pre-cutoff)."""
    if split.startswith("f"):
        k = split[1:]
        return np.array([data.u_fold[o["uid"]] != k for o, _ in pairs])
    if split == "OOT" and date_filter:
        return np.array([data.aw_max_date[data.u_awi[o["uid"]]] < C.SPLIT for o, _ in pairs])
    if split == "B" and date_filter:
        return np.array([data.u_fold[o["uid"]] != "B" for o, _ in pairs])
    return np.ones(len(pairs), bool)


def train_unit_mask(data, split):
    """units the model of this split trains on (for split-scoped mu / INLP / probe / t_max fitting)."""
    if split == "ALL":
        return np.ones(data.d.n_units, bool)
    if split == "OOT":
        return data.d.u_date < C.SPLIT
    if split == "B":
        return data.u_fold != "B"
    return data.u_fold != split[1:]


def split_real(data, split, scope):
    """(X_real, Y_real, mu) restricted to images of awemes with a training unit (scope='train') or all (old v3)."""
    if scope != "train":
        return data.X_real, data.Y_real, data.mu
    aw_tr = np.zeros(len(data.aw_max_date), bool)
    aw_tr[data.u_awi[train_unit_mask(data, split)]] = True
    m = aw_tr[data.img_aw]
    X = data.X_real[m]
    return X, data.Y_real[m], X.mean(0)


def fit_projection(data, a, train_pairs, real=None):
    """联合拟合文字剔除正交子空间 `U (k, 768)`：真实图 INLP-`real_k` 方向 ∪ 生成 `(orig-notext)` 差分 SVD 前 `gen_k` 主成分，经 QR 正交化。"""
    X, Y, mu = real if real is not None else (data.X_real, data.Y_real, data.mu)
    U = []
    if a.real_k > 0:
        Xc = X[::a.real_sub] - mu
        U.append(inlp(Xc, Y[::a.real_sub, 1], a.real_k))
    if a.gen_k > 0 and train_pairs:
        Dm = []
        for o, n in train_pairs:
            k = min(len(o["V"]), len(n["V"]))
            Dm.append(o["V"][:k] - n["V"][:k])
        Dm = np.concatenate(Dm)
        _, _, Vt = np.linalg.svd(Dm, full_matrices=False)
        U.append(Vt[:a.gen_k])
    if not U:
        return np.zeros((0, 768), np.float32)
    # 合并 INLP 与 SVD 基后做薄 QR 分解，确保 U 行向量严格单位正交，使 P = I - U^T U 为幂等正交投影
    Q, _ = np.linalg.qr(np.concatenate(U).T)
    return Q.T.astype(np.float32)


def fit_probe(data, real=None):
    """在真实图未投影 CLIP 特征上用岭回归拟合 3 维文字探针（√area / has_text / heavy），返回 `(W (3,768), b (3,))`。"""
    X, Y, mu = real if real is not None else (data.X_real, data.Y_real, data.mu)
    Xc = X[::2] - mu
    W, b = [], []
    for j in range(3):
        y = Y[::2, j]
        W.append(ridge(Xc, y - y.mean())); b.append(y.mean())
    return np.stack(W).astype(np.float32), np.array(b, np.float32)

