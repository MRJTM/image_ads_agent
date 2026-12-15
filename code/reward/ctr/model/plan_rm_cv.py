#!/usr/bin/env python3
"""plan-only CTR RM 架构对比与 K 折交叉拟合脚本（S0 / S1 / S2 / S3 × L0 / L1）。

核心作用：
  在仅使用 plan 文本与结构特征的口径下（plan 由 carousel 图 + URL 解析反推生成，URL 解析得到的图不进 CTR 输入），
  通过 5 折交叉验证对比 S0（v1 adapter 基线）、S1（分段 pooled）、S2/S3（商品侧 Q 对 plan/prompt KV 做 cross-attention），
  并同步输出 campaign 内打乱 plan 后的反事实打分（`sa_shuf`/`sb_shuf`）以检验模型对 plan 内容的真实依赖。
  与主线及其他版本的差异见 `code/reward/ctr/model/README.md`。

输入（默认数据/输出根来自 `code.paths.REPO_ROOT` 下的 `<repo>/tmp/...`）：
  - `pairs_ctr20.csv`、`labels_l1.csv`、`cv_folds_v1.json`：within-ad pairwise 样本、L0/L1 过滤标签与 campaign 分组折；
  - S0：`plan_emb_E0_en.npz`（及 `*_shufcamp.npz`）+ `text_emb.npz`；
  - S1/S2/S3：本地缓存目录 `FEATS` 下由 `cache_plan_tokens.py` 生成的 `index.json` + `{pooled,tokens,offsets}.npy`。

输出：
  - 每个 `(cfg, label, fold, seed)` 运行目录产出 `settings.json`、`metrics.jsonl`、`best.pt`、`scores.npz`、`done.json`；
  - `scores.npz` 含 `row`、`sa`/`sb`、`sa_shuf`/`sb_shuf`，供 `eval/plan_rm_cv_eval.py` 汇总 OOF camp-eq AUC 与打乱退化幅度。

与其他模块的关系：
  - 复用 `ctr_rm_v1.CTRRewardModelV1`（S0）、`plan_rm_xattn.S1Pooled`（S1）、`plan_rm_xattn.S2XAttn`（S2/S3）
    以及 `data/dataset.py` 的 `CAT_FIELDS`/`STRUCT_DIM`/`build_vocab`；训练入口见 `train/train_plan_rm_cv.py`。

一个进程跑一个 (cfg, label)，循环 seeds × folds，特征只加载一次（token 缓存常驻 GPU）。
cfg：
  S0_clip            现有 EN-E0：plan_emb_E0_en.npz 的 ≤8 段 chunk + CTRRewardModelV1(adapter)（结构/超参同英文重训）
  S1_{clip,qwen}     pooled：[plan ; mean prompts ; title ; query ; struct] -> MLP
  S2_{clip,qwen}_L{1,2}  cross-attention（商品 token 作 Q，plan / 每个 prompt token 作 KV），mean 聚合 prompt
  S3_{clip,qwen}_L{1,2}  同 S2，prompt 用图序位置 attention pool
每个 run（fold×seed）目录：settings.json / metrics.jsonl / best.pt / scores.npz / done.json / run.log(汇总在进程日志)
scores.npz：row（labels_l1.csv 的行号）、sa/sb（原始）、sa_shuf/sb_shuf（plan 在 campaign 内打乱，chunk/段数不变）。

  CUDA_VISIBLE_DEVICES=0 python plan_rm_cv.py --cfg S2_qwen_L1 --label L0 --exp <tmp/output/..._plan_rm_arch_cv>
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
from code.reward.ctr.data.dataset import CAT_FIELDS, COL, STRUCT_DIM, _date_ord, build_vocab  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402
from code.reward.ctr.model.plan_rm_xattn import S1Pooled, S2XAttn  # noqa: E402

FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
PAIRS = os.path.join(FEED, "feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs/pairs_ctr20.csv")
FOLDS = os.path.join(FEED, "train_val_test/20261201_plan_ctr_reward/cv_folds_v1.json")
LABELS = os.path.join(FEED, "labels_l1.csv")
FEATS = "/mnt/local/localcache00/plan_rm_arch_cv/feats"
S0_EMB = os.path.join(FEED, "feature/20261201_plan_emb_e0/plan_emb_E0_en.npz")
S0_SHUF = os.path.join(FEED, "feature/20261201_plan_emb_ablation_e0-e4/plan_emb_E0_en_abl_shufcamp.npz")
TEXT_EMB = os.path.join(REPO, "tmp/cache/data/text_emb.npz")
MIN_CAMP_PAIRS = 5


def _rankdata(x):
    """平均秩（并列取平均），等价 scipy.stats.rankdata；worker venv 没有 scipy。"""
    x = np.asarray(x, dtype=np.float64)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    return ((end - cnt + 1 + end) / 2.0)[inv]
CAPS = {"clip": {"title": 32, "query": 16, "product": 77, "plan": 77, "prompt": 77},
        "qwen": {"title": 32, "query": 16, "product": 192, "plan": 256, "prompt": 160}}


# ---------------------------------------------------------------- 指标
def auc(y, s):
    """计算二分类秩统计 AUC（并列取平均秩，等价 ties=0.5）；单类子集返回 NaN。

    参数：y `(N,)` 标签，s `(N,)` 预测分（通常为 `s_a - s_b`）。返回 float。
    """
    y = np.asarray(y) > 0.5
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def camp_eq(y, s, camp):
    """campaign 等权 AUC：筛选有效 campaign（pair 数 >= MIN_CAMP_PAIRS 且正负类齐全）后等权平均。

    参数：y/s/camp 均为长度 N 的数组。返回 `(mean_auc or None, n_eligible_campaigns)`。
    """
    by = collections.defaultdict(list)
    for i, c in enumerate(camp):
        by[c].append(i)
    v = [auc(y[ix], s[ix]) for ix in by.values() if len(ix) >= MIN_CAMP_PAIRS and 0 < y[ix].sum() < len(ix)]
    return (float(np.mean(v)) if v else None), len(v)


# ---------------------------------------------------------------- 数据
def load_rows():
    """读取并逐行对齐 `PAIRS` 与 `LABELS` CSV，断言 aweme_a 与 campaign_id 严格一致。返回 `(rows, lab)`。"""
    rows = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
    lab = list(csv.DictReader(open(LABELS)))
    assert len(rows) == len(lab)
    for r, l in zip(rows, lab):
        assert r["aweme_a"].strip() == l["aweme_a"] and r["campaign_id"] == l["campaign_id"]
    return rows, lab


def struct_side(rows, vocab, side):
    """按 `dataset.CAT_FIELDS` 口径构造单侧（a/b）结构特征矩阵 `(len(rows), STRUCT_DIM)` float32。

    倒数第 2 槽（`o` 位）留空，由 `PlanRMDataCV.__init__` 按各自 cfg 的 chunk/prompt 数量回填 `n_img`。
    """
    out = np.zeros((len(rows), STRUCT_DIM), np.float32)
    for i, r in enumerate(rows):
        o = 0
        for name, dim in CAT_FIELDS:
            tpl = COL[name]
            col = tpl.format(side) if "{}" in tpl else tpl
            idx = vocab[name].get((r.get(col) or "__MISSING__").strip(), 0)
            out[i, o + idx % dim] = 1.0
            o += dim
        d0, d1 = _date_ord(r.get(f"date_{side}")), _date_ord(r.get(f"creative_create_date_{side}"))
        age = max(0, d0 - d1) if d0 and d1 else 0
        out[i, o + 1] = min(1.0, np.log1p(age) / np.log1p(90))   # o 位留给 n_img，按 cfg 填
    return out


def donor_map(cars, camp_of_car, rng, text_of=None):
    """carousel -> 同 campaign 内另一个 carousel（plan 文本不同优先）；没有就全局随机。返回 (donor_idx, 同camp占比)。"""
    by = collections.defaultdict(list)
    for i, c in enumerate(cars):
        by[camp_of_car.get(c)].append(i)
    donor = np.zeros(len(cars), np.int64)
    same = 0
    for i, c in enumerate(cars):
        pool = [j for j in by[camp_of_car.get(c)] if j != i]
        if text_of is not None:
            p2 = [j for j in pool if text_of[j] != text_of[i]]
            pool = p2 or pool
        if pool:
            donor[i] = pool[rng.integers(len(pool))]
            same += 1
        else:
            donor[i] = (i + 1 + rng.integers(len(cars) - 1)) % len(cars)
    return donor, same / len(cars)


class PlanRMDataCV:
    """一次性将单种 cfg 的 pair、struct、plan/prompt 特征与打乱对照表装载至 GPU 的数据容器。

    参数：cfg=模型规格名（如 `S0_clip`、`S2_qwen_L1`）；dev=`torch.device`。
    S2/S3 采用扁平 fp16 token 表 + offsets 索引常驻显存，按 batch 动态切片还原 `(B, L, D)` 以节省显存。
    """

    def __init__(self, cfg, dev):
        self.cfg = cfg
        self.kind = cfg.split("_")[0]
        self.enc = None if self.kind == "S0" else cfg.split("_")[1]
        rows, lab = load_rows()
        keep = [i for i, l in enumerate(lab) if l["strict_ok"] == "1"]
        self.row_id = np.array(keep)
        rows_k = [rows[i] for i in keep]
        lab_k = [lab[i] for i in keep]
        folds = json.load(open(FOLDS))
        self.group_of = folds["group_of_campaign"]
        self.camp = np.array([r["campaign_id"] for r in rows_k])
        self.fold = np.array([int(l["fold"]) for l in lab_k])
        self.y = np.array([float(l["y_l0"]) for l in lab_k], np.float32)
        self.keep_l1 = np.array([l["keep_l1"] == "1" for l in lab_k])
        assert (np.array([float(l["y_l1"]) for l in lab_k])[self.keep_l1] == self.y[self.keep_l1]).all()
        vocab = build_vocab(rows)
        sa, sb = struct_side(rows_k, vocab, "a"), struct_side(rows_k, vocab, "b")
        aw_a = [r["aweme_a"].strip() for r in rows_k]
        aw_b = [r["aweme_b"].strip() for r in rows_k]
        camp_of_car = {}
        for r in rows_k:
            for s in ("a", "b"):
                camp_of_car.setdefault(r[f"aweme_{s}"].strip(), r["campaign_id"])
        rng = np.random.default_rng(0)
        n_slot = STRUCT_DIM - 2
        if self.kind == "S0":
            with np.load(S0_EMB) as z:
                base = {k: z[k] for k in z.files}
            with np.load(S0_SHUF) as z:
                shuf = {k: z[k] for k in z.files}
            cars = sorted(set(aw_a) | set(aw_b))
            self.ci = {c: i for i, c in enumerate(cars)}
            V = np.zeros((len(cars), 8, 512), np.float32)
            Vs = np.zeros_like(V)
            M = np.zeros((len(cars), 8), bool)
            for i, c in enumerate(cars):
                v = base[c][:8].astype(np.float32)
                V[i, :len(v)] = v
                Vs[i, :len(v)] = shuf[c][:8].astype(np.float32)
                M[i, :len(v)] = True
            nimg = M.sum(1) / 8.0
            with np.load(TEXT_EMB) as z:
                te = {k: z[k] for k in z.files}
            feed = te["[FEED]"].astype(np.float32)
            title = lambda rr, s: te.get((rr.get(f"title_{s}") or "").strip() or "[FEED]", feed)  # noqa: E731
            self.title_a = torch.tensor(np.stack([title(r, "a") for r in rows_k]), device=dev).float()
            self.title_b = torch.tensor(np.stack([title(r, "b") for r in rows_k]), device=dev).float()
            self.query = torch.tensor(feed, device=dev).float()
            self.V, self.Vs, self.M = (torch.tensor(V, device=dev), torch.tensor(Vs, device=dev),
                                       torch.tensor(M, device=dev))
            self.shuf_info = {"source": os.path.relpath(S0_SHUF, REPO), "note": "既有 shufcamp：plan 句段换成同 campaign donor 的段，chunk 数不变"}
        else:
            idx = json.load(open(os.path.join(FEATS, "index.json")))
            cars = sorted(set(aw_a) | set(aw_b))
            miss = [c for c in cars if c not in idx]
            assert not miss, f"{len(miss)} carousel 没有特征"
            self.ci = {c: i for i, c in enumerate(cars)}
            ent = [idx[c] for c in cars]
            self.t_title = torch.tensor([e["title"] for e in ent], device=dev)
            self.t_query = torch.tensor([e["query"] for e in ent], device=dev)
            self.t_prod = torch.tensor([e["product"] for e in ent], device=dev)
            plan_ids = np.array([e["plan"] for e in ent])
            self.t_plan = torch.tensor(plan_ids, device=dev)
            P = np.full((len(cars), 8), -1, np.int64)
            for i, e in enumerate(ent):
                P[i, :len(e["prompts"])] = e["prompts"][:8]
            self.t_pr = torch.tensor(P, device=dev)
            nimg = (P >= 0).sum(1) / 8.0
            donor, same = donor_map(cars, camp_of_car, rng, plan_ids)
            self.t_plan_shuf = self.t_plan[torch.tensor(donor, device=dev)]
            self.shuf_info = {"source": "donor_map(seed 0)", "same_campaign_frac": round(same, 4),
                              "changed_frac": float((plan_ids[donor] != plan_ids).mean()),
                              "note": "plan 整段换成同 campaign 内另一 carousel 的 plan；prompt/商品/段数不变"}
            d = os.path.join(FEATS, self.enc)
            self.meta = json.load(open(os.path.join(d, "meta.json")))
            if self.kind == "S1":
                self.pooled = torch.tensor(np.load(os.path.join(d, "pooled.npy")), device=dev).float()
            else:
                tok = np.load(os.path.join(d, "tokens.npy"), mmap_mode="r")
                self.tok = torch.empty(tok.shape, dtype=torch.float16, device=dev)
                step = 1 << 20
                for s in range(0, tok.shape[0], step):
                    self.tok[s:s + step] = torch.from_numpy(np.ascontiguousarray(tok[s:s + step]))
                off = np.load(os.path.join(d, "offsets.npy"))
                self.off = torch.tensor(off[:-1], device=dev)
                self.len = torch.tensor(np.diff(off), device=dev)
                self.caps = CAPS[self.enc]
            self.dim = int(self.meta["dim"])
        sa[:, n_slot] = nimg[[self.ci[c] for c in aw_a]]
        sb[:, n_slot] = nimg[[self.ci[c] for c in aw_b]]
        self.sa, self.sb = torch.tensor(sa, device=dev), torch.tensor(sb, device=dev)
        self.ca = torch.tensor([self.ci[c] for c in aw_a], device=dev)
        self.cb = torch.tensor([self.ci[c] for c in aw_b], device=dev)
        self.dev = dev

    # ---- token 切片
    def gather(self, tids, cap):
        """从扁平 token 表按文本 id 切片并截断至 `cap`，返回 `(tokens (B, L, D) float32, mask (B, L) bool)`。"""
        ln = self.len[tids].clamp(max=cap)
        L = int(ln.max())
        ar = torch.arange(L, device=self.dev)
        m = ar.unsqueeze(0) < ln.unsqueeze(1)
        # 越界 pad 槽位复用起始偏移（不越界），后续由 m 屏蔽
        ix = self.off[tids].unsqueeze(1) + torch.where(m, ar.unsqueeze(0), torch.zeros_like(ar).unsqueeze(0))
        return self.tok[ix].float(), m

    def side_inputs(self, car, shuf=False):
        """按 carousel 索引 `car (B,)` 组装 S1 或 S2/S3 所需的单侧输入元组；`shuf=True` 时替换同 campaign donor plan。"""
        plan = self.t_plan_shuf[car] if shuf else self.t_plan[car]
        if self.kind == "S1":
            pr = self.t_pr[car]
            pm = pr >= 0
            return (self.pooled[plan], self.pooled[pr.clamp(min=0)], pm,
                    self.pooled[self.t_title[car]], self.pooled[self.t_query[car]])
        c = self.caps
        # S2/S3 商品侧 Q 由 title + query + product 三段 token 顺序拼接，对应掩码同步拼接
        parts = [self.gather(self.t_title[car], c["title"]), self.gather(self.t_query[car], c["query"]),
                 self.gather(self.t_prod[car], c["product"])]
        qtok = torch.cat([p[0] for p in parts], 1)
        qm = torch.cat([p[1] for p in parts], 1)
        ptok, pm = self.gather(plan, c["plan"])
        pr = self.t_pr[car]
        pv = pr >= 0
        # 仅收集有效 prompt（pv=True）做扁平 gather，与 S2XAttn.features 的 (Nv, Lr, D) 契约严格对齐
        rtok, rm = self.gather(pr.reshape(-1)[pv.reshape(-1)], c["prompt"])
        return qtok, qm, ptok, pm, rtok, rm, pv


def build_model(cfg, data, struct_dim):
    """按 cfg 前缀（S0/S1/S2/S3）构造对应模型实例，返回 `nn.Module`。"""
    kind = cfg.split("_")[0]
    if kind == "S0":
        return CTRRewardModelV1(struct_dim=struct_dim, vision_dim=512, text_dim=512, adapter=True)
    if kind == "S1":
        return S1Pooled(data.dim, struct_dim)
    layers = int(cfg.split("_L")[-1])
    return S2XAttn(data.dim, struct_dim, layers=layers, prompt_agg="pos_attn" if kind == "S3" else "mean")


def score_rows(model, data, ridx, side, shuf=False):
    """对一批 pair 行号 `ridx (B,)` 的单侧（`side∈{'a','b'}`）打分；S2/S3 在 CUDA 上启用 bf16 autocast。返回 `(B,)` float32。"""
    car = (data.ca if side == "a" else data.cb)[ridx]
    st = (data.sa if side == "a" else data.sb)[ridx]
    if data.kind == "S0":
        V = data.Vs if shuf else data.V
        title = (data.title_a if side == "a" else data.title_b)[ridx]
        q = data.query.unsqueeze(0).expand(len(ridx), -1)
        return model.score(V[car], data.M[car], title, q, st)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=data.kind in ("S2", "S3")):
        return model(*data.side_inputs(car, shuf), st).float()


@torch.no_grad()
def predict(model, data, ridx, shuf=False, bs=None):
    """eval 模式下批量预测 pair 双侧分数，返回 `(len(ridx), 2)` float32（第 0/1 列分别为 a/b 侧），完成后恢复 train 模式。"""
    bs = bs or (384 if data.kind in ("S2", "S3") else 2048)
    model.eval()
    out = []
    for s in range(0, len(ridx), bs):
        r = torch.tensor(ridx[s:s + bs], device=data.dev)
        out.append(torch.stack([score_rows(model, data, r, "a", shuf), score_rows(model, data, r, "b", shuf)], 1).cpu().numpy())
    model.train()
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def internal_val(data, pool_idx, frac, seed):
    """训练池里按 group 切 ~frac 的 pair 作内部 val；跳过 >5% 池子的大 group，保证训练量。"""
    gp = collections.Counter(data.group_of[data.camp[i]] for i in pool_idx)
    tot = len(pool_idx)
    gs = sorted(gp)
    random.Random(seed).shuffle(gs)
    val, n = set(), 0
    for g in gs:
        if gp[g] > 0.05 * tot:
            continue
        if n >= frac * tot:
            break
        val.add(g)
        n += gp[g]
    isv = np.array([data.group_of[data.camp[i]] in val for i in pool_idx])
    return pool_idx[~isv], pool_idx[isv]

