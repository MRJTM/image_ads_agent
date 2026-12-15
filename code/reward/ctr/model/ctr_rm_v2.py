#!/usr/bin/env python3
"""CTR RM v2 训练与数据容器模块（任务 D：多标签 × 多采样 × 5 折/B/OOT 切分）。

核心作用：
  在 v1 `CTRRewardModelV1` 与 `S1Pooled` 结构之上，扩展为 unit 级统一打分框架（`CTRDataV2`），
  支持三种训练目标（within-ad pairwise `ctr20`、条件二项 `bt`、带 campaign 固定效应的 `pt`）
  与两种均衡采样策略（`cap` / `isq`）。同时作为 v3 / v4 / v1-noattr 的底层数据基类与工具库。
  v1..v5 架构与训练差异见 `code/reward/ctr/model/README.md` 与 `code/reward/ctr/trainer/README.md`。

输入（默认数据/输出根来自 `code.paths.REPO_ROOT` 下的 `<repo>/tmp/...`）：
  - `labels_v2_units.csv`、`labels_v2_pairs.csv`、`cv_folds_v2.json`（由 `data/make_labels_folds_v2.py` 生成）；
  - I0：carousel 图 `vision_emb_l14.npz`（≤8×768）+ `text_emb_l14.npz`（title，`[FEED]` 兜底）+ struct（88d）；
  - S0：反推生成的 plan 文本 `plan_emb_E0_en.npz`（≤8×512）+ B/32 title + struct（URL 解析得到的图不进 CTR 输入）；
  - S1：CLIP-B/32 pooled 缓存（`FEATS` 目录下 `index.json` + `clip/pooled.npy`）。

输出：
  - 每个 `<model>_<label>_<samp>/<split>_s<seed>/` 产出 `settings.json`、`metrics.jsonl`、`best.pt`（含持久化词表与字段顺序）、
    `scores.npz`（测试集 `unit` → `score`）与 `done.json`，供 `eval/ctr_rm_v2_eval.py` / `eval_harness_v2.py` 消费。

与其他模块的关系：
  - 复用 `ctr_rm_v1.CTRRewardModelV1`、`plan_rm_xattn.S1Pooled`、`data/dataset.py`（`CAT_FIELDS`/`STRUCT_DIM`）；
  - 被 `ctr_rm_v3.py`、`ctr_rm_v4.py`、`train_ctr_rm_v1_noattr.py`、`eval/eval_harness_v2.py` 导入复用；训练入口见 `train/train_ctr_rm_v2.py`。

任务 D：CTR RM v2 训练（新采样 × 新标签 × 新折），I0 / S0 / S1_clip 统一框架。

数据：tmp/benchmark/.../labels_v2_pairs.csv、labels_v2_units.csv、cv_folds_v2.json（make_labels_folds_v2.py 生成）。
每个 carousel 观测（unit = campaign×aweme×date）由 f(x) 打分；模型只看 carousel 特征 + struct：
  I0      vision_emb_l14（≤8×768）+ text_emb_l14 title/[FEED] + struct → CTRRewardModelV1(pool)
  S0      plan_emb_E0_en（≤8×512）+ B/32 title + struct → CTRRewardModelV1(adapter)
  S1      CLIP-B/32 pooled：[plan; mean prompts; title; query; struct] → S1Pooled
标签：
  ctr20   is_ctr20 pair，BCE(f_a − f_b, y_ctr20)                                     （对照）
  bt      全部 pair，权重 bt_n=c_a+c_b：BCE(f_a − f_b + log(s_a/s_b), c_a/(c_a+c_b))      （条件二项 / BT，FE 差分消掉）
  pt      units：click ~ Binomial(show, σ(α_campaign + f))，α 显式 campaign 固定效应（训练 campaign）
采样：cap = 每 epoch 每 campaign ≤200（pair 或 unit）；isq = 全部样本，权重 ∝ 1/√n_campaign（均值 1）。
split：f0..f4（小 campaign 5 折，训练 = 其他所有折含 B）、B（3 个巨型 campaign 所在分量，训练 = 全部小折）、
  OOT（训练 = period E 的 pair / date<1024 的 unit，全部折；测试 = date≥1024 的 unit）。
超参：AdamW lr 1e-4 + cosine（5% warmup），wd 0.1，dropout 0.3，3 epoch（或 --total-steps 固定步数），
  batch 128，固定训练预算取最终模型（无早停）。
产物：<exp>/runs/<model>_<label>_<samp>/<split>_s<seed>/{settings.json, metrics.jsonl, best.pt, scores.npz, done.json}
  scores.npz：unit（测试 unit id）、score。
  best.pt：state_dict + model_kind + dim + struct_dim + **vocab / cat_fields / vocab_source**（P0-4）。

修复项（review §5）：
  P0-3 主配置 = ctr20_isq；--total-steps 让 scheduler / 循环 /「早停预算」统一按步数；
       --bt-weight {raw,log1p,norm}（默认 log1p）写进 settings。
       raw   : w = bt_n = c_a + c_b（线性，大样本对主导）
       log1p : w = log1p(bt_n)（压缩长尾；默认）
       norm  : w = bt_n / Σ_campaign bt_n（每个 campaign 的 BT 权重总和归一，消除大 campaign 权重主导）
       ctr20 / pt 的损失完全不变。
  P0-4 词表与字段顺序随 best.pt 持久化，下次（或 --vocab-from 指定）自动复用；
       词表/字段顺序不一致 → 直接拒绝，除非 --allow-vocab-mismatch；
       B/32 title 路径改为 --title-emb；title 回退 [FEED] 比例 >5% 时大声 WARN 并给精确覆盖率。
  P2-1 --data-dir / --split / --folds 全部可配，默认值 = 旧窗口，保证无参数时行为不变。
  P1-1 S0 的 plan emb 改为 --plan-emb / CTR_V2_PLAN_EMB / 按 data-dir 自动发现
       （20261205_plan_emb_e0-en_b32 → 20261201_plan_emb_e0）；S0 的 B/32 title emb 同理
       （20261205_text_embedding_b32 → tmp/cache/data/text_emb.npz）。

  CUDA_VISIBLE_DEVICES=6 python ctr_rm_v2.py --model I0 --label bt --samp cap --exp <tmp/output/..._ctr_rm_data_label_v2>
  python ctr_rm_v2.py --model I0 --label ctr20 --samp isq --splits f0 --seeds 42 --total-steps 2 \
      --device cpu --exp <exp> --data-dir <data> --split 20261116 --folds <data>/cv_folds_v3.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
from code.reward.ctr.data.dataset import CAT_FIELDS, STRUCT_DIM, _date_ord  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402
from code.reward.ctr.model.plan_rm_xattn import S1Pooled  # noqa: E402

FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
PAIRS = os.path.join(FEED, "labels_v2_pairs.csv")
UNITS = os.path.join(FEED, "labels_v2_units.csv")
FOLDS = os.path.join(FEED, "train_val_test/20261201_image_ctr_reward/cv_folds_v2.json")
FEATS = os.environ.get("S1_FEATS", os.path.join(REPO, "tmp/ctr_rm_v2/feats_clip"))
SPLIT = 20261024
CAP = 200
MAXI = 8
SPLITS = ["f0", "f1", "f2", "f3", "f4", "B", "OOT"]
TITLE_EMB_B32 = os.path.join(REPO, "tmp/cache/data/text_emb.npz")   # S0/B-32 旧默认路径


def _default_folds(data_dir):
    """Latest train_val_test/*/cv_folds_v2.json under the data dir (30d keeps its 20261201 dir)."""
    fs = sorted(glob.glob(os.path.join(data_dir, "train_val_test", "*", "cv_folds_v2.json")))
    return fs[-1] if fs else os.path.join(data_dir, "train_val_test/20261201_image_ctr_reward/cv_folds_v2.json")


def _feature_file(data_dir, rels, env):
    """Feature path for a data dir: explicit env > new 20261205 dir > 30d dir.

    I0 no longer hardcodes the 30d embedding directory, so an 83d data dir with
    feature/20261205_image_embedding_clip-L14/ + feature/20261205_text_embedding_clip-L14/
    is picked up automatically; CTR_V2_VISION_EMB / CTR_V2_TEXT_EMB override either.
    """
    if os.environ.get(env):
        return os.environ[env]
    for rel in rels:
        p = os.path.join(data_dir, rel)
        if os.path.isfile(p):
            return p
    return os.path.join(data_dir, rels[-1])


def _data_file(data_dir, name):
    """labels_v2_*.csv 可能在 dataset 根，也可能在 base_data/（item 42 目录重整后）。"""
    p = os.path.join(data_dir, name)
    if os.path.isfile(p):
        return p
    p2 = os.path.join(data_dir, "base_data", name)
    return p2 if os.path.isfile(p2) else p


def _s0_title_emb(data_dir):
    """S0 的 B/32 title embedding：显式环境变量 > <data-dir>/feature/20261205_text_embedding_b32/
    text_emb_b32.npz > 旧缓存 tmp/cache/data/text_emb.npz（30d 默认，行为不变）。"""
    env = os.environ.get("CTR_V2_TITLE_EMB")
    if env:
        return env
    cand = os.path.join(data_dir, "feature/20261205_text_embedding_b32/text_emb_b32.npz")
    return cand if os.path.isfile(cand) else TITLE_EMB_B32


def load_npz(p):
    """安全加载 npz（`allow_pickle=False`）为 `{key: ndarray}` 字典。"""
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def norm_bt_weights(btn, camps, mode):
    """计算 Bradley-Terry（BT）pair 权重（P0-3）：支持 `raw` / `log1p` / `norm`（campaign 内总和归一）。

    参数：btn `(N,)` 两侧总点击数 `c_a + c_b`；camps `(N,)` campaign ID；mode∈{raw, log1p, norm}。
    返回：`(N,)` float32（损失端再按 `w.sum()` 归一，因此仅相对比例起作用）。
    """
    btn = np.asarray(btn, np.float64)
    if mode == "raw":
        w = btn.copy()
    elif mode == "norm":
        by = collections.defaultdict(float)
        for c, v in zip(camps, btn):
            by[c] += float(v)
        w = np.array([v / max(1e-9, by[c]) for c, v in zip(camps, btn)], np.float64)
    else:  # log1p
        w = np.log1p(btn)
    return np.asarray(w, np.float32)


class CTRDataV2:
    """v2 统一数据容器：一次性装载 unit/pair 表、struct 词表及按模型（I0/S0/S1）对应的常驻设备特征张量。

    参数：model∈{I0, S0, S1}；dev=`torch.device`；data_dir/folds_path/split 指定数据窗口与 OOT 日期；
    vision_emb/text_emb/plan_emb/title_emb 允许覆写默认特征路径；vocab 用于复用已有 ckpt 词表并防漂移（P0-4）。
    也被 `CTRDataV3` 组合与 `CTRDataV4` 继承。
    """

    def __init__(self, model, dev, data_dir=FEED, folds_path=None, title_emb=None,
                 vision_emb=None, text_emb=None, plan_emb=None,
                 vocab=None, allow_vocab_mismatch=False, split=SPLIT):
        self.model, self.dev = model, dev
        self.data_dir = data_dir
        self.folds_path = folds_path or _default_folds(data_dir)
        self.split = int(split)
        self.units_path = _data_file(data_dir, "labels_v2_units.csv")
        self.pairs_path = _data_file(data_dir, "labels_v2_pairs.csv")
        units = list(csv.DictReader(open(self.units_path)))
        pairs = list(csv.DictReader(open(self.pairs_path)))
        self.n_units = len(units)
        assert all(int(u["unit"]) == i for i, u in enumerate(units))
        self.u_camp = np.array([u["campaign_id"] for u in units])
        self.u_fold = np.array([u["fold"] for u in units])
        self.u_date = np.array([int(u["date"]) for u in units])
        self.u_show = np.array([float(u["show"]) for u in units], np.float32)
        self.u_click = np.array([float(u["click"]) for u in units], np.float32)
        aws = sorted({u["aweme"] for u in units})
        self.aw_ix = {a: i for i, a in enumerate(aws)}
        self.u_aw = torch.tensor([self.aw_ix[u["aweme"]] for u in units], device=dev)
        P = {k: np.array([p[k] for p in pairs]) for k in ("campaign_id", "fold", "period")}
        self.p_camp, self.p_fold, self.p_period = P["campaign_id"], P["fold"], P["period"]
        self.p_ua = np.array([int(p["ua"]) for p in pairs])
        self.p_ub = np.array([int(p["ub"]) for p in pairs])
        self.p_is20 = np.array([p["is_ctr20"] == "1" for p in pairs])
        self.p_y20 = np.array([float(p["y_ctr20"]) for p in pairs], np.float32)
        self.p_btn = np.array([float(p["bt_n"]) for p in pairs], np.float32)
        self.p_btt = np.array([float(p["bt_t"]) for p in pairs], np.float32)
        self.p_lsr = np.array([float(p["log_show_ratio"]) for p in pairs], np.float32)
        # struct（unit 级）：词表与字段顺序随 best.pt 持久化/复用（P0-4）
        self.cat_fields = [name for name, _ in CAT_FIELDS]
        fresh = {}
        for name in self.cat_fields:
            c = collections.Counter((u.get(name) or "__MISSING__").strip() for u in units)
            fresh[name] = {k: i + 1 for i, (k, n) in enumerate(c.most_common()) if n >= 5}
        self.vocab, self.vocab_source = self._resolve_vocab(fresh, vocab, allow_vocab_mismatch)
        st = np.zeros((len(units), STRUCT_DIM), np.float32)
        for i, u in enumerate(units):
            o = 0
            for name, dim in CAT_FIELDS:
                st[i, o + self.vocab[name].get((u.get(name) or "__MISSING__").strip(), 0) % dim] = 1.0
                o += dim
            d0, d1 = _date_ord(u["date"]), _date_ord(u.get("creative_create_date"))
            age = max(0, d0 - d1) if d0 and d1 else 0
            st[i, o + 1] = min(1.0, np.log1p(age) / np.log1p(90))
        titles = [(u.get("title") or "").strip() or "[FEED]" for u in units]
        self.title_coverage = None
        if model in ("I0", "S0"):
            vis_path = (vision_emb or _feature_file(
                            data_dir,
                            ["feature/20261205_image_embedding_clip-L14/vision_emb_l14.npz",
                             "feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz"],
                            "CTR_V2_VISION_EMB")
                        if model == "I0"
                        else (plan_emb or _feature_file(
                            data_dir,
                            ["feature/20261205_plan_emb_e0-en_b32/plan_emb_E0_en.npz",
                             "feature/20261201_plan_emb_e0/plan_emb_E0_en.npz"],
                            "CTR_V2_PLAN_EMB")))
            self.vis_path = vis_path
            vis = load_npz(vis_path)
            dim = 768 if model == "I0" else 512
            V = np.zeros((len(aws), MAXI, dim), np.float32)
            # valid_chunk mask：只有前 len(v) 个槽是真实向量；其余 0 行只是 batch 对齐用的
            # padding，任何 pooling/attention 前都必须用 M 排除（禁止把 0 向量当有效 chunk）。
            M = np.zeros((len(aws), MAXI), bool)
            for i, a in enumerate(aws):
                v = np.asarray(vis[a], np.float32)[:MAXI]
                V[i, :len(v)] = v
                M[i, :len(v)] = True
            _l2 = np.linalg.norm(V, axis=-1)
            assert not (M & (_l2 == 0)).any(), "valid_chunk 里出现零向量（数据异常）"
            assert not ((~M) & (_l2 > 0)).any(), "padding 槽出现非零向量（mask 与数据不一致）"
            te_path = text_emb or title_emb or (_feature_file(
                            data_dir,
                            ["feature/20261205_text_embedding_clip-L14/text_emb_l14.npz",
                             "feature/20261104_image_embedding_clip-L14/text_emb_l14.npz"],
                            "CTR_V2_TEXT_EMB")
                        if model == "I0" else _s0_title_emb(data_dir))
            te = load_npz(te_path)
            feed = te["[FEED]"].astype(np.float32)
            miss = sum(1 for t in titles if t not in te)
            self.title_coverage = 1.0 - miss / max(1, len(titles))
            self.title_emb_path = te_path
            if miss / max(1, len(titles)) > 0.05:
                print(f"WARN [title-emb] {te_path} 覆盖率仅 {self.title_coverage:.2%}："
                      f"{miss}/{len(titles)} 个 unit 的 title 缺失 → 回退 [FEED]（阈值 5%）", flush=True)
            elif miss:
                print(f"[title-emb] {te_path} 覆盖率 {self.title_coverage:.4%}，"
                      f"{miss}/{len(titles)} 个 unit 回退 [FEED]", flush=True)
            self.title = torch.tensor(np.stack([te.get(t, feed) for t in titles]), device=dev).float()
            self.query = torch.tensor(feed, device=dev).float()
            self.V, self.M = torch.tensor(V, device=dev), torch.tensor(M, device=dev)
            nimg = M.sum(1) / MAXI
            self.dim = dim
        else:
            idx = json.load(open(os.path.join(FEATS, "index.json")))
            ent = [idx[a] for a in aws]
            self.pooled = torch.tensor(np.load(os.path.join(FEATS, "clip/pooled.npy")), device=dev).float()
            self.t_title = torch.tensor([e["title"] for e in ent], device=dev)
            self.t_query = torch.tensor([e["query"] for e in ent], device=dev)
            self.t_plan = torch.tensor([e["plan"] for e in ent], device=dev)
            Pr = np.full((len(aws), MAXI), -1, np.int64)
            for i, e in enumerate(ent):
                Pr[i, :len(e["prompts"][:MAXI])] = e["prompts"][:MAXI]
            self.t_pr = torch.tensor(Pr, device=dev)
            nimg = (Pr >= 0).sum(1) / MAXI
            self.dim = self.pooled.shape[1]
        st[:, STRUCT_DIM - 2] = nimg[self.u_aw.cpu().numpy()]
        self.struct = torch.tensor(st, device=dev)

    def _resolve_vocab(self, fresh, vocab, allow):
        """P0-4：best.pt 里有词表就复用；词表/字段顺序不一致直接拒绝（除非 allow）。"""
        if not vocab:
            return fresh, "built_from_units"
        old_fields = vocab.get("cat_fields")
        if old_fields is not None and list(old_fields) != self.cat_fields:
            msg = (f"[vocab] CAT_FIELDS 字段顺序不一致: saved={list(old_fields)} current={self.cat_fields}")
            if not allow:
                raise SystemExit(msg + "\n拒绝在字段顺序不一致下训练/评估；确认无误可加 --allow-vocab-mismatch")
            print("WARN " + msg + " → 退回本次重建词表", flush=True)
            return fresh, "built_from_units(allow_mismatch)"
        old = vocab.get("vocab", {})
        diffs = []
        for name in self.cat_fields:
            a, b = old.get(name, {}), fresh[name]
            if a != b:
                # 兼容两种历史形状：{取值: id}（当前写法）与 [取值, ...]（按位置即 id）
                only_old = len(set(a) - set(b))
                only_new = len(set(b) - set(a))
                if isinstance(a, dict) and isinstance(b, dict):
                    renum = sum(1 for k in (set(a) & set(b)) if a[k] != b[k])
                else:
                    pb = {k: i for i, k in enumerate(b)}
                    renum = sum(1 for i, k in enumerate(a) if k in pb and pb[k] != i)
                diffs.append(f"{name}: saved={len(a)} current={len(b)} "
                             f"only_saved={only_old} only_current={only_new} reindexed={renum}")
        if diffs:
            msg = "[vocab] 词表与 best.pt 不一致 → " + "; ".join(diffs)
            if not allow:
                raise SystemExit(msg + "\n拒绝在词表不一致下训练/评估；确认无误可加 --allow-vocab-mismatch")
            print("WARN " + msg + " → 退回本次重建词表", flush=True)
            return fresh, "built_from_units(allow_mismatch)"
        print(f"[vocab] 复用已有词表（{len(old)} 个字段，来源={vocab.get('source')}）", flush=True)
        return old, "reloaded_from_checkpoint"

    def score(self, model, uids):
        """按 unit 行号张量 `uids (B,)` 查表并调用对应模型打分，返回 `(B,)` float32。"""
        aw = self.u_aw[uids]
        if self.model in ("I0", "S0"):
            q = self.query.unsqueeze(0).expand(len(uids), -1)
            return model.score(self.V[aw], self.M[aw], self.title[uids], q, self.struct[uids])
        pr = self.t_pr[aw]
        return model(self.pooled[self.t_plan[aw]], self.pooled[pr.clamp(min=0)], pr >= 0,
                     self.pooled[self.t_title[aw]], self.pooled[self.t_query[aw]], self.struct[uids])


def build_net(model, data, dropout):
    """构造 v2 模型（I0/S0 走 `CTRRewardModelV1`，S1 走 `S1Pooled`），并统一覆写所有 `nn.Dropout.p`。"""
    if model == "S1":
        net = S1Pooled(data.dim, STRUCT_DIM)
    else:
        net = CTRRewardModelV1(struct_dim=STRUCT_DIM, vision_dim=data.dim, text_dim=data.dim,
                             vision_arch="pool", fusion="concat", adapter=(model == "S0"))
    # 覆写模块内全部 Dropout（v1 默认 0.1 → v2 默认 0.3）；依赖 v1/S1 构造时已放好 post-activation Dropout
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = dropout
    return net


def split_sets(data, split, label):
    """返回 (train item 索引, 训练 campaign 数组, 测试 unit 索引)。item 是 pair（ctr20/bt）或 unit（pt）。"""
    small = data.u_fold != "B"
    if split == "OOT":
        tr_u = data.u_date < data.split
        te_u = data.u_date >= data.split
        tr_p = data.p_period == "E"
    elif split == "B":
        tr_u, te_u = small, ~small
        tr_p = data.p_fold != "B"
    else:
        k = split[1:]
        tr_u, te_u = data.u_fold != k, data.u_fold == k
        tr_p = data.p_fold != k
    if label == "pt":
        items = np.flatnonzero(tr_u & (data.u_show > 0))
        camps = data.u_camp[items]
    else:
        m = tr_p & (data.p_is20 if label == "ctr20" else data.p_btn > 0)
        items = np.flatnonzero(m)
        camps = data.p_camp[items]
    return items, camps, np.flatnonzero(te_u)


def epoch_items(items, camps, samp, rng):
    """生成一个 epoch 的训练下标排列：`isq` 全量打乱，`cap` 按每个 campaign 上限 `CAP=200` 无放回抽样后打乱。"""
    if samp == "isq":
        return rng.permutation(len(items))
    by = collections.defaultdict(list)
    for i, c in enumerate(camps):
        by[c].append(i)
    sel = []
    for ix in by.values():
        sel.extend(ix if len(ix) <= CAP else rng.choice(ix, CAP, replace=False).tolist())
    return rng.permutation(np.array(sel))

