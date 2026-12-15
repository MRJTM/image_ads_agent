#!/usr/bin/env python3
"""CTR RM v4 模型、数据与训练循环库（83 天窗口：img/plan 统一口径 + listwise + Step 3 融合变体）。

核心作用：
  将 img-only（I0）、img+plan（I1）与 plan-only（P0）统一到 `CTRDataV4` 之下，提供可单测的模型构件
  （含 Step 3 融合架构 `FusionC1`/`FusionC2`/`FusionC3`）、可选 173 维归因特征拼接、
  within-ad pairwise（`run_pairwise`）以及 campaign 整组 Plackett-Luce listwise + BT 辅助训练循环（`run_listwise`）。
  v1..v5 与 v4 各子实验的完整对照见 `code/reward/ctr/model/README.md` 与 `code/reward/ctr/train/README.md`。

输入（carousel 图 + 反推生成的 plan 文本 + struct [+ 可选 attr]；URL 解析得到的图不进 CTR 输入）：
  - 默认数据根来自 `code.paths.REPO_ROOT` 下的 `tmp/benchmark/20260809_20261129_feed/`；
  - 继承 `ctr_rm_v2.CTRDataV2` 装载 `labels_v2_{units,pairs}.csv`、L14 图像/title、struct（88d），
    I1/C1..C3 额外装载 `plan_emb_E0_en.npz`（≤8×512），B1attr 额外拼接 `encode_attr.py` 产出的 `features.npz`（173d）；
  - 切分读取 `train_val_test/20261205_image_ctr_reward/split.json`。

输出：
  - `run_pairwise` / `run_listwise` 在每个 seed 目录写入 `ckpt.pt`（含完整 `config` 与词表）、`scores.npz`、
    `curve_scores.npz`（诊断曲线）、可选 `scores_imgview.npz`（plan→`[MISSING]`）、`settings.json`、`metrics.jsonl`、`done.json`；
  - 供 `train_ctr_rm_v4*.py` 的 `eval` 子命令与 `eval_harness_v2.py` 评估。

与其他模块的关系：
  - 复用 `ctr_rm_v1.CTRRewardModelV1` / `model_config`、`ctr_rm_v2.CTRDataV2` / `build_net` / `norm_bt_weights`、
    `data/dataset.py`（`build_struct_vec` 唯一口径回归校验）；
  - 被 `train/train_ctr_rm_v4.py`、`train/train_ctr_rm_v4_step3.py`、`train/train_ctr_rm_v4_listwise.py`
    及 `tests/test_ctr_rm_{v4,listwise,step3}.py` 直接调用；本文件不含 CLI 入口。

CTR RM v4：item 49 Step 1+2 的模型 / 数据 / 目标函数（83 天窗口，无归因特征）。

runner 在 train_ctr_rm_v4.py；本文件只放可单测的构件。冻结基线 train_ctr_rm_v1_noattr.py 与 ctr_rm_v2.py 不改。

  Step 1 修口径（review P0-1 / P0-2）
    - ckpt 带完整结构 config（model.model_config → ckpt["config"]），推理用 model_from_ckpt 复原
    - struct 统一走 dataset.build_struct_vec；CTRDataV4 在真数据上断言它与 ctr_rm_v2.CTRDataV2 的内联实现逐元素相等
    - 固定步数、无 val、无早停：只存最后一步 ckpt.pt，settings / done.json 如实标注（P0-6 在 ctr/train.py）
    - B0/B1/B2 = I0/I1/P0 的同模型同配方，走上面这套新口径重跑 → 验证"修的是 bug 不是模型"
  Step 2 预算 + 目标（review P0-5 / P0-3 / P0-4 / P1-1）
    - 2a  pairwise 只加预算：steps 16k（≈7.5 个 pair-epoch）、lr 3e-4 + 5% warmup cosine、wd 0.05、dropout 0.15
    - 2b  listwise（campaign 整组 Plackett-Luce，软目标 p_u ∝ ctr_u）+ BT 辅助（L = L_list + 0.5·L_bt），
        group sampler（整组进 batch、按 aweme 去重、每组 cap 12），MIN_REL_DIFF 从硬过滤改成样本权重，
        [MISSING] token（img/plan/struct 各一个可学习向量 + 指示位）

模型（与 train_ctr_rm_v1_noattr.py 完全相同的构造）：
  I0  vision_emb_l14(768) + L14 title/query + struct，pool、无 adapter
  I1  I0 + plan_emb_E0_en(8×512) 走 use_ocr 序列分支（512→128，pool）
  P0  plan_emb_E0_en 当视觉序列 + B/32 title/query + struct，adapter

B0/B1/B2 的训练循环是 run_noattr_83d.cmd_train 的逐行复刻（同 seed、同初始化随机数消耗、同 batch 切法、
同损失），所以同 seed 下分数应与冻结基线逐位相同；eval 阶段会报 max|Δscore|。

listwise 的口径：
  组        = 一个 campaign 的全部 carousel；同一 aweme 只打一次分（取 show 最大的 unit 作代表）
  分片      |组| > cap 的 campaign 每个 epoch 随机均分成 ceil(|组|/cap) 片，每片单独做 Plackett-Luce
  软目标    p_u ∝ ctr_smooth_u^(1/τ)，ctr_smooth = (click + a0) / (show + a0 + b0)，先验均值 = 训练 unit 的 pooled CTR
  L_list    = 各片交叉熵的均值（每片等权，不再乘 isq）
  L_bt      = 加权 BCE(s_a − s_b + log(show_a/show_b), c_a/(c_a+c_b))，只算两端代表 unit 都在本 batch 的 pair
              权重 w = w_rel · w_isq · w_bt：
                w_rel = min(1, |ctr_a−ctr_b| / max(ctr_a,ctr_b) / rel_thr)   （ctr20 硬过滤 → 软权重）
                w_isq = n_campaign^(−isq)                                     （默认 0.5，即 1/√n）
                w_bt  = ctr_rm_v2.norm_bt_weights(bt_n)                       （默认 log1p）
              off = log(show_a/show_b)：BT 标签是"点击份额"，模型分数口径是 log CTR（λ = ctr × show）
  [MISSING] use_missing=True 的 CTRRewardModelV1；训练时可按 plan_drop 概率把 unit 的 plan 整块换成 [MISSING]_plan
            （83d 里 plan 没有天然缺失，不丢块则 [MISSING]_plan 学不到）
"""

from __future__ import annotations

import collections
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)

from code.reward.ctr.model import ctr_rm_v2 as V2  # noqa: E402
from code.reward.ctr.data.dataset import CAT_FIELDS, MAX_IMAGES, STRUCT_DIM, age_days, build_struct_vec  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1, model_config  # noqa: E402

DATA = os.path.join(REPO, "tmp/benchmark/20260809_20261129_feed")
FOLDS = os.path.join(DATA, "train_val_test/20261203_image_ctr_reward/cv_folds_v2.json")
SPLIT_DIR = os.path.join(DATA, "train_val_test/20261205_image_ctr_reward")
SPLIT_DATE = 20261116
SEEDS = [42, 43, 44]
PLAN_RELS = ["feature/20261205_plan_emb_e0-en_b32/plan_emb_E0_en.npz",
             "feature/20261201_plan_emb_e0/plan_emb_E0_en.npz"]

# model → (ctr_rm_v2.CTRDataV2 的 kind, 是否带 plan 序列分支, 是否 adapter, 三模式里的哪种)
MODELS = {
    "I0": dict(kind="I0", plan=False, adapter=False, mode="img-only"),
    "I1": dict(kind="I0", plan=True, adapter=False, mode="both"),
    "P0": dict(kind="S0", plan=False, adapter=True, mode="plan-only"),
}
C_MODELS = ("C1", "C2", "C3")   # Step 3 的三种融合结构（与 I1 同输入：img + plan + L14 text + struct）
MODELS.update({m: dict(kind="I0", plan=True, adapter=False, mode="both") for m in C_MODELS})

# 归因特征（attr）单变量消融：149d 值 + 23d mask + 1d truncated，拼在 struct 后面；
# struct 线性层宽度从 88 变成 88+173=261，其余结构与训练口径不动。--attr none 时完全走旧路径。
ATTR_D = 149
ATTR_M = 23
ATTR_DIM = ATTR_D + ATTR_M + 1        # 173


def log(msg):
    """实时刷新标准输出打印日志。"""
    print(msg, flush=True)


# ---------------------------------------------------------------- attr features
def read_attr_arrays(attr_path):
    """只读 features.npz：返回 (X, mask, truncated, aweme, usable)，并校验编码契约。

    - aweme 必须唯一（join 不得扇出）；
    - mask=0 的行必须是 failed/未 join：X 与 truncated 全 0（不得零填后当有效值）；
    - X 不得含 NaN/Inf。
    """
    with np.load(attr_path, allow_pickle=False) as z:
        need = {"X", "mask", "truncated", "aweme"}
        miss = need - set(z.files)
        assert not miss, f"{attr_path} 缺字段 {sorted(miss)}"
        X = np.asarray(z["X"], np.float32)
        mask = np.asarray(z["mask"], np.uint8)
        trunc = np.asarray(z["truncated"], np.uint8)
        aweme = np.asarray(z["aweme"]).astype(str)
    assert X.ndim == 2 and X.shape[1] == ATTR_D, f"attr X 形状 {X.shape}，期望 (N,{ATTR_D})"
    assert mask.shape == (len(X), ATTR_M), f"attr mask 形状 {mask.shape}，期望 (N,{ATTR_M})"
    assert trunc.shape == (len(X),), f"attr truncated 形状 {trunc.shape}"
    assert len(set(aweme.tolist())) == len(aweme), "features.npz 的 aweme 有重复（按 aweme join 会扇出）"
    assert np.isfinite(X).all(), "attr X 含 NaN/Inf"
    usable = mask.any(1)
    assert not usable.all(), "未发现任何 mask=0 的行（failed 集合不应为空）"
    assert not X[~usable].any() and not trunc[~usable].any(), \
        "mask=0 的行不是全 0：缺失不得零填后当有效值"
    return X, mask, trunc, aweme, usable


def attr_for_units(attr_path, awemes):
    """按 unit 的 aweme 取归因特征。一个 aweme 可对应多个 unit，属性相同。

    返回 (X_unit, mask_unit, trunc_unit, rows, meta)：行数与 awemes 一致，rows 是 features 行号。
    覆盖率应与 encode 产物的 join_report 一致；调用方（CTRDataV4）再用 pair_index 做逐 pair 断言。
    """
    X, mask, trunc, aweme, usable = read_attr_arrays(attr_path)
    aw2row = {a: i for i, a in enumerate(aweme.tolist())}
    miss = sorted({a for a in awemes if a not in aw2row})
    assert not miss, f"{len(miss)} 个 unit aweme 在 features.npz 里没有行（应是 0）：{miss[:5]}"
    rows = np.array([aw2row[a] for a in awemes], np.int64)
    meta = {"n_units": int(len(awemes)), "n_rows": int(len(X)), "n_usable_rows": int(usable.sum()),
            "n_units_missing": int((~usable[rows]).sum())}
    return X[rows], mask[rows], trunc[rows], rows, meta


def build_net(model, d, dropout, use_missing=False):
    """与 run_noattr_83d.build_net 相同的构造；attr 开启时只把 struct 输入宽度改为 88+173。"""
    struct_dim = STRUCT_DIM + int(getattr(d, "attr_dim", 0))
    if model in C_MODELS:
        assert struct_dim == STRUCT_DIM, "attr 只支持 I1（B1）路径"
        net = build_step3_net(model, d, dropout)     # Step 3：C1/C2/C3 自带 [MISSING]
    elif model == "I1":
        net = CTRRewardModelV1(struct_dim=struct_dim, vision_dim=d.dim, text_dim=d.dim,
                             vision_arch="pool", fusion="concat", adapter=False,
                             use_ocr=True, ocr_in_dim=512, ocr_out=128, ocr_arch="pool",
                             use_missing=use_missing)
    else:
        assert struct_dim == STRUCT_DIM, f"attr 只支持 I1（B1）路径，当前 model={model}"
        # P0 的架构 = ctr_rm_v2 的 S0（plan 序列 + B/32 文本 + adapter）；I0 同理走 V2.build_net
        net = V2.build_net("S0" if model == "P0" else model, d, dropout)
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = dropout
    return net


def struct_input(d, uids):
    """struct 流的输入：无 attr 时是 88d struct；有 attr 时是 concat(struct, X149, mask23, trunc1)。"""
    return d.struct_aug[uids] if getattr(d, "attr_dim", 0) else d.struct[uids]


def unit_scores(net, d, model, uids, plan=None, drop=None):
    """给一批 unit id 打分（I1 额外带 plan 序列）——与 run_noattr_83d.unit_scores 同一套索引。

    drop: 可选 dict，键 img / plan，值为 (len(uids),) bool 张量；为 True 的 unit 该 block 整块缺失。
          use_missing 模型下走 [MISSING] 向量；img 通过把 mask 置 False、plan 通过把 ocr_mask 置 False 实现。
    """
    aw = d.u_aw[uids]
    q = d.query.unsqueeze(0).expand(len(uids), -1)
    mask = d.M[aw]
    if drop is not None and drop.get("img") is not None:
        mask = mask & ~drop["img"][:, None]
    st = struct_input(d, uids)
    if model in ("I1",) + C_MODELS:
        pm = plan[1][aw]
        if drop is not None and drop.get("plan") is not None:
            pm = pm & ~drop["plan"][:, None]
        return net.score(d.V[aw], mask, d.title[uids], q, st, ocr=plan[0][aw], ocr_mask=pm)
    return net.score(d.V[aw], mask, d.title[uids], q, st)


@torch.no_grad()
def score_units(net, d, model, uids_np, plan=None, drop_np=None, bs=4096):
    """一批 unit 的分数（eval 模式，不打乱训练状态）。drop_np: 可选 (len(uids),) bool 数组 = plan 整块缺失。"""
    was_training = net.training
    net.eval()
    dev = next(net.parameters()).device
    out = []
    t = torch.as_tensor(uids_np, device=dev)
    for i in range(0, len(t), bs):
        drop = None
        if drop_np is not None:
            drop = {"plan": torch.as_tensor(drop_np[i:i + bs], device=dev)}
        out.append(unit_scores(net, d, model, t[i:i + bs], plan, drop))
    if was_training:
        net.train()
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


# ================================================================ Step 3: 融合结构 C1 / C2 / C3
# 共同前置：img(768) / plan(<=8x512) / title(768) / query(768) / struct(88) 各自编码成 pooled 向量；
# [MISSING]：img/plan/struct 各一个可学习向量 + 0/1 指示位；不加 BatchNorm（只有 LayerNorm/无 norm）。
# 三种结构的差别只在融合层；训练目标仍是 pairwise BT（与 B1 相同），超参回到冻结基线。

class MHAPool(nn.Module):
    """(B,N,D) → (B,out)：多头 attention pooling（score 多头 + value 线性 W_v）。

    与基线 AttentionPool 的差别：value 经过 W_v、权重多头。mask 全 False 时 softmax(-inf) 先产生 NaN，
    torch.where 清零后 pooled=0；调用方负责整块替换成 [MISSING]。
    """

    def __init__(self, dim, out=256, heads=2, hidden=128):
        super().__init__()
        assert out % heads == 0, (out, heads)
        self.out, self.heads = int(out), int(heads)
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, self.heads))
        self.value = nn.Linear(dim, out)

    def forward(self, x, mask):
        """对有效槽位做多头加权聚合：`x (B, N, dim)`, `mask (B, N)` bool → `(B, out)`。"""
        b, n, _ = x.shape
        s = self.score(x).masked_fill(~mask.unsqueeze(-1), float("-inf"))
        w = torch.softmax(s, dim=1)
        w = torch.where(mask.unsqueeze(-1), w, torch.zeros_like(w))
        # 按头切分 value 后沿槽位维（dim=1）分别加权求和，再拼接回 (B, out)
        v = self.value(x).view(b, n, self.heads, self.out // self.heads)
        return (w.unsqueeze(-1) * v).sum(1).reshape(b, self.out)


def _slot0(mask):
    """给全 False 的行造一个可用的占位槽（第 0 槽），避免 AttentionPool 的 NaN 中间量。"""
    return torch.cat([torch.ones_like(mask[:, :1]), torch.zeros_like(mask[:, 1:])], dim=1)


class CommonEnc(nn.Module):
    """C1/C2 的共同模态编码器：img/plan 多头 attention pool，title/query/struct 线性映射到 out。

    C3 传 pool_img_plan=False（它用 token 级 target-aware pooling 代替这里的 pooled 编码）。
    """

    def __init__(self, struct_dim, vision_dim, text_dim, plan_dim, out=256, pool_img_plan=True):
        super().__init__()
        self.out = int(out)
        if pool_img_plan:
            self.enc_img = MHAPool(vision_dim, out)
            self.enc_plan = MHAPool(plan_dim, out)
        self.title_proj = nn.Linear(text_dim, out)
        self.query_proj = nn.Linear(text_dim, out)
        self.struct_proj = nn.Linear(struct_dim, out)
        self.miss_img = nn.Parameter(torch.randn(out) * 0.02)
        self.miss_plan = nn.Parameter(torch.randn(out) * 0.02)
        self.miss_struct = nn.Parameter(torch.randn(out) * 0.02)

    def pool(self, enc, x, mask):
        """安全池化包装：对全 False 行先用零向量 + 第 0 占位槽过 `enc`，防止反向图产生 NaN。返回 `(pooled, has_mask)`。"""
        has = mask.any(dim=-1)
        pooled = enc(torch.where(has[:, None, None], x, torch.zeros_like(x)),
                     torch.where(has[:, None], mask, _slot0(mask)))
        return pooled, has

    def text_struct(self, title, query, struct):
        """投影 title/query/struct 并对全 0 struct 替换 `[MISSING]_struct`。返回 `(et, eq, es, has_struct)`。"""
        has_struct = struct.abs().sum(dim=-1) > 0
        es = torch.relu(self.struct_proj(struct))
        es = torch.where(has_struct[:, None], es, self.miss_struct.expand_as(es))
        return self.title_proj(title), self.query_proj(query), es, has_struct

    def encode(self, vision, mask, title, query, struct, ocr=None, ocr_mask=None):
        """C1/C2 用：返回 5 个 (B,out) 块 + 3 个缺失指示位。"""
        pool_i, has_img = self.pool(self.enc_img, vision, mask)
        pool_i = torch.where(has_img[:, None], pool_i, self.miss_img.expand_as(pool_i))
        if ocr is None:
            has_plan = torch.zeros(mask.shape[0], dtype=torch.bool, device=mask.device)
            pool_p = self.miss_plan.expand(mask.shape[0], self.out)
        else:
            has_plan = ocr_mask.any(dim=-1)
            pool_p = self.enc_plan(torch.where(has_plan[:, None, None], ocr, torch.zeros_like(ocr)),
                                   torch.where(has_plan[:, None], ocr_mask, _slot0(ocr_mask)))
            pool_p = torch.where(has_plan[:, None], pool_p, self.miss_plan.expand_as(pool_p))
        et, eq, es, has_struct = self.text_struct(title, query, struct)
        return pool_i, pool_p, et, eq, es, has_img, has_plan, has_struct


class DCNv2Block(nn.Module):
    """DCN-V2 残差 cross 层：x_{l+1} = x0 ⊙ (V(U(x_l)) + b) + x_l（低秩 rank=32 即正则）。"""

    def __init__(self, d, rank=32):
        super().__init__()
        self.U = nn.Linear(d, rank, bias=False)
        self.V = nn.Linear(rank, d, bias=False)
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x0, x):
        """单步低秩特征交叉：`x0` 为初始拼接向量 `(B, d)`，`x` 为当前层输入 `(B, d)` → `(B, d)`。"""
        return x0 * (self.V(self.U(x)) + self.b) + x


class FusionC1(nn.Module):
    """C1：DCN-V2 cross×2（rank 32）显式交叉 + 双流（cross 支路与 deep MLP 支路拼后输出）。"""

    def __init__(self, struct_dim=STRUCT_DIM, vision_dim=768, text_dim=768, plan_dim=512, out=256,
                 rank=32, dropout=0.3):
        super().__init__()
        self.enc = CommonEnc(struct_dim, vision_dim, text_dim, plan_dim, out)
        d = 5 * out + 3
        # 两层独立低秩 DCN-V2 交叉块（层间不共享参数，故用 ModuleList）
        self.cross = nn.ModuleList([DCNv2Block(d, rank) for _ in range(2)])
        # 并行 deep 支路：d → 256 → 128，post-activation Dropout 位于首层 GELU 之后
        self.mlp = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(256, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(d + 128, 64), nn.GELU(), nn.Linear(64, 1))
        self._cfg = dict(struct_dim=int(struct_dim), vision_dim=int(vision_dim), text_dim=int(text_dim),
                         plan_dim=int(plan_dim), out=int(out), rank=int(rank), dropout=float(dropout))

    def model_config(self):
        """导出供 ckpt 持久化的结构配置字典（含 `model_class`）。"""
        return {"model_class": type(self).__name__, **self._cfg}

    def score(self, vision, mask, title, query, struct, ocr=None, ocr_mask=None):
        """五路编码 + 3 位缺失指示拼接后，并行经 2 层 DCN-V2 与 deep MLP 融合打分，返回 `(B,)`。"""
        ei, ep, et, eq, es, hi, hp, hs = self.enc.encode(vision, mask, title, query, struct, ocr, ocr_mask)
        ind = torch.stack([hi, hp, hs], -1).to(vision.dtype)
        e = torch.cat([ei, ep, et, eq, es, ind], -1)
        x = e
        for blk in self.cross:
            x = blk(e, x)
        return self.head(torch.cat([x, self.mlp(e)], -1)).squeeze(-1)


class FusionC2(nn.Module):
    """C2：FinalMLP（wide 线性流 + deep 非线性流）+ SENet 门控做模态融合。"""

    def __init__(self, struct_dim=STRUCT_DIM, vision_dim=768, text_dim=768, plan_dim=512, out=256,
                 dropout=0.3):
        super().__init__()
        self.enc = CommonEnc(struct_dim, vision_dim, text_dim, plan_dim, out)
        d = 5 * out + 3
        # SENet 模态级门控：从 5 路拼接向量预测 5 个 [0,1] 标量权重，按模态整块重标定后再拼缺失指示位
        self.gate = nn.Sequential(nn.Linear(5 * out, 64), nn.ReLU(), nn.Linear(64, 5))
        self.wide = nn.Linear(d, 128)
        self.deep = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(256, 128), nn.GELU())
        self.w_out = nn.Linear(128, 1)
        self.d_out = nn.Linear(128, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        self._cfg = dict(struct_dim=int(struct_dim), vision_dim=int(vision_dim), text_dim=int(text_dim),
                         plan_dim=int(plan_dim), out=int(out), dropout=float(dropout))

    def model_config(self):
        """导出供 ckpt 持久化的结构配置字典（含 `model_class`）。"""
        return {"model_class": type(self).__name__, **self._cfg}

    def score(self, vision, mask, title, query, struct, ocr=None, ocr_mask=None):
        """模态门控加权后并行过 wide/deep 双流并相加输出标量分 `(B,)`。"""
        ei, ep, et, eq, es, hi, hp, hs = self.enc.encode(vision, mask, title, query, struct, ocr, ocr_mask)
        blocks = torch.cat([ei, ep, et, eq, es], -1)                     # (B,5*out)
        g = torch.sigmoid(self.gate(blocks))                            # (B,5)
        z = blocks * g.repeat_interleave(self.enc.out, dim=-1)
        ind = torch.stack([hi, hp, hs], -1).to(vision.dtype)
        z = torch.cat([z, ind], -1)
        return (self.w_out(self.wide(z)) + self.d_out(self.deep(z)) + self.bias).squeeze(-1)


class FusionC3(nn.Module):
    """C3：target-aware pooling（以 struct+title 为 query 的跨模态 attention）+ 1 层跨模态 self-attn 融合。

    输入：
      - vision: `(B, 8, 768)` + mask `(B, 8)` bool（图像 token 序列）
      - ocr / plan: `(B, <=8, 512)` + ocr_mask `(B, <=8)` bool（可选，缺失时以 `[MISSING]_plan` 占位）
      - title / query: `(B, 768)`
      - struct: `(B, 88)`
    输出：每样本一个打分 logit，形状 `(B,)`。

    与 C1/C2 的关系：
      同输入、共用 `CommonEnc` 的 text/struct 编码器与 `[MISSING]` 向量（统一投影到 `out=256`），
      只在融合结构上不同（C1 为 DCN-V2 交叉，C2 为 SENet+FinalMLP，C3 为 token 级跨模态 attention）。

    关键设计约束（不可挪动）：
      `head` 必须吃到 `h`（1 层跨模态 `self_attn` 的 query 槽输出），否则 `self_attn` 与 `type_emb`
      全程脱离计算图、拿不到任何梯度。

    与设计稿（`shared_context/code_dev/20261206_review_model_arch_kimi.md` §C3）伪代码的偏差：
      设计稿伪代码的 `e` 只拼 `[h, struct, title, q]`（768 维，文本/struct 128 维）；本实现额外保留
      `pi_img / pi_plan` 与 3 位缺失指示，且文本/struct 在 C1/C2/C3 共用 `out=256`（不做 128/256 混排）。
      理由：（a）让 C3 内每个子模块（`attn_img`、`attn_plan`、`self_attn`、`type_emb`）都实际参与前向并拿到梯度；
      （b）使「旧 C3 vs 新 C3」只差一个 `h`，重跑后的指标差值即为跨模态 self-attn 的净贡献，
      可直接回答融合结构是否有效。

    兼容性说明：
      `self.head[0]` 输入维度由 `5*out+3`（1283）增至 `6*out+3`（1539），旧 C3 ckpt
      （`build_step3_net` 保存的 state_dict）无法加载（`head.0.weight` 形状不匹配）；
      此破坏性变更已由 owner 接受，旧 C3 实验结果作废并需重跑。
    """

    def __init__(self, struct_dim=STRUCT_DIM, vision_dim=768, text_dim=768, plan_dim=512, out=256,
                 heads=4, dropout=0.1):
        super().__init__()
        self.enc = CommonEnc(struct_dim, vision_dim, text_dim, plan_dim, out, pool_img_plan=False)
        self.tok_img = nn.Linear(vision_dim, out)
        self.tok_plan = nn.Linear(plan_dim, out)
        self.q_proj = nn.Sequential(nn.Linear(2 * out, out), nn.GELU())
        # batch_first=True 保持张量形状 [B, L, out]，与下方 qi (B,1,out) / ti (B,N,out) 约定绑定
        self.attn_img = nn.MultiheadAttention(out, heads, dropout=dropout, batch_first=True)
        self.attn_plan = nn.MultiheadAttention(out, heads, dropout=dropout, batch_first=True)
        layer = nn.TransformerEncoderLayer(d_model=out, nhead=heads, dim_feedforward=2 * out,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.self_attn = nn.TransformerEncoder(layer, num_layers=1)
        self.type_emb = nn.Parameter(torch.zeros(2 * MAX_IMAGES + 1, out))   # img×8 + plan×8 + query
        self.head = nn.Sequential(nn.Linear(6 * out + 3, 256), nn.GELU(), nn.Linear(256, 64), nn.Linear(64, 1))
        self._cfg = dict(struct_dim=int(struct_dim), vision_dim=int(vision_dim), text_dim=int(text_dim),
                         plan_dim=int(plan_dim), out=int(out), heads=int(heads), dropout=float(dropout))

    def model_config(self):
        """导出供 ckpt 持久化的结构配置字典（含 `model_class`）。"""
        return {"model_class": type(self).__name__, **self._cfg}

    def _tokens(self, proj, x, mask, miss):
        """投影后的 token + 缺失行用 [MISSING] 占第 0 槽（其余槽 mask 掉）。"""
        has = mask.any(dim=-1)
        tok = proj(x)
        tok = torch.where(has[:, None, None], tok, torch.zeros_like(tok))
        kpm = torch.where(has[:, None], mask, _slot0(mask))
        tok = torch.where(has[:, None, None], tok, miss.expand_as(tok))
        return tok, kpm, has

    def score(self, vision, mask, title, query, struct, ocr=None, ocr_mask=None):
        """target-aware 池化 + 17 槽跨模态 self-attn 融合打分，返回 `(B,)`。

        流程与维度：
          1. 用 `[es, et]` 投影得 `q (B, out)`，分别对图像与 plan token 做 target-aware cross-attn，
             得到 `pi_img`、`pi_plan`（全缺失样本替换为对应 `[MISSING]` 向量）。
          2. 构造 17 槽 token 序列：`[ti (8 图), pi (8 plan), qi (1 query)]`，query 位于第 16 槽（索引 `-1`）；
             逐槽加上 `self.type_emb (17, out)` 以区分模态与槽位。
          3. 经 1 层 `self_attn` 后取最后一槽 `h = out[:, -1]`（query 槽聚合了全序列 img/plan/query 的跨模态交互）。
          4. 拼接 `e = [h, pi_img, pi_plan, es, et, eq, ind]`，维度为 `6 * out + 3`（`out=256` 时为 1539），
             过 `self.head` 输出标量 logit `(B,)`。
        """
        b = vision.shape[0]
        et, eq, es, has_struct = self.enc.text_struct(title, query, struct)
        q = self.q_proj(torch.cat([es, et], -1))                        # (B,out)
        ti, mi, hi = self._tokens(self.tok_img, vision, mask, self.enc.miss_img)
        if ocr is None:
            ocr = vision.new_zeros(b, mask.shape[1], self._cfg["plan_dim"])
            ocr_mask = torch.zeros_like(mask)
        pi, mp_, hp = self._tokens(self.tok_plan, ocr, ocr_mask, self.enc.miss_plan)
        qi = q.unsqueeze(1)
        pi_img = self.attn_img(qi, ti, ti, key_padding_mask=~mi)[0][:, 0]
        pi_plan = self.attn_plan(qi, pi, pi, key_padding_mask=~mp_)[0][:, 0]
        pi_img = torch.where(hi[:, None], pi_img, self.enc.miss_img.expand_as(pi_img))
        pi_plan = torch.where(hp[:, None], pi_plan, self.enc.miss_plan.expand_as(pi_plan))
        tokens = torch.cat([ti, pi, qi], 1) + self.type_emb.unsqueeze(0)
        kpm = torch.cat([mi, mp_, torch.ones(b, 1, dtype=torch.bool, device=mask.device)], 1)
        h = self.self_attn(tokens, src_key_padding_mask=~kpm)[:, -1]
        ind = torch.stack([hi, hp, has_struct], -1).to(vision.dtype)
        # 修复点：将跨模态 self-attn 的 query 槽输出 h 拼进 head，避免 self_attn/type_emb 断梯度；
        # h 已将 img / plan / query 间的交互折进单个向量，是新 C3 相对旧 C3 及 C1/C2 的关键融合信号。
        e = torch.cat([h, pi_img, pi_plan, es, et, eq, ind], -1)   # (B, 6*out + 3)
        return self.head(e).squeeze(-1)


def build_step3_net(model, d, dropout):
    """构造 Step 3 的融合结构（img/plan/text/struct 输入与 B1 相同；plan_dim 固定 512）。"""
    kw = dict(struct_dim=STRUCT_DIM, vision_dim=d.dim, text_dim=d.dim, plan_dim=512, dropout=dropout)
    return {"C1": FusionC1, "C2": FusionC2, "C3": FusionC3}[model](**kw)


def count_params(model):
    """统计模块总参数量（int）。"""
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------- data
class CTRDataV4(V2.CTRDataV2):
    """在 ctr_rm_v2.CTRDataV2 之上加 v4 需要的东西；基础张量（V/M/title/query/struct/词表）直接继承，保证与基线同值。"""

    def __init__(self, model, dev, data_dir=DATA, folds_path=FOLDS, split=SPLIT_DATE, plan_path=None,
                 check_struct=True, attr_path=None):
        spec = MODELS[model]
        super().__init__(spec["kind"], dev, data_dir=data_dir, folds_path=folds_path, split=split)
        self.model, self.spec = model, spec
        self.u_aw_np = self.u_aw.cpu().numpy()
        if not (self.u_show > 0).all():
            raise ValueError("存在 show=0 的 unit，ctr 无定义")
        self.u_ctr = (self.u_click / self.u_show).astype(np.float32)
        self.struct_check = self.check_struct() if check_struct else None
        self.plan = self.load_plan(dev, plan_path) if spec["plan"] else None
        self.attr_path, self.attr_dim, self.struct_aug, self.attr_rows, self.attr_meta = None, 0, None, None, None
        if attr_path:
            self.load_attr(attr_path)

    def load_attr(self, attr_path):
        """按 aweme 把 149d 值 + 23d mask + 1d truncated 接到每个 unit 的 struct 流后面。"""
        aws = sorted(self.aw_ix)
        awemes = [aws[int(i)] for i in self.u_aw_np]
        X, mask, trunc, rows, meta = attr_for_units(attr_path, awemes)
        self.attr_path = attr_path
        self.attr_dim = ATTR_DIM
        self.attr_rows = rows
        self.attr_meta = meta
        self.struct_aug = torch.cat([
            self.struct,
            torch.as_tensor(X, device=self.dev, dtype=self.struct.dtype),
            torch.as_tensor(mask, device=self.dev, dtype=self.struct.dtype),
            torch.as_tensor(trunc, device=self.dev, dtype=self.struct.dtype).unsqueeze(1),
        ], dim=1)
        assert tuple(self.struct_aug.shape) == (self.n_units, STRUCT_DIM + ATTR_DIM), self.struct_aug.shape
        log(f"[attr-load] {attr_path} units={meta['n_units']} usable_rows={meta['n_usable_rows']} "
            f"unit_missing_mask0={meta['n_units_missing']} attr_dim={self.attr_dim}")

    def check_struct(self):
        """P0-2 的在数据回归：build_struct_vec 与父类内联实现构造的 struct 在全部 unit 上逐元素相等。

        n_img 用父类口径（该模型"视觉序列"的有效槽位数：I0 = 图片张数，P0 = plan chunk 数），与基线一致。
        """
        legacy = self.struct.detach().cpu().numpy()
        # 每个 aweme 的有效槽位数（I0/I1 = 图片张数，P0 = plan chunk 数），与 ctr_rm_v2 的 n_img 同源
        nslots_u = self.M.sum(1).cpu().numpy()[self.u_aw_np]
        bad = []
        n = 0
        with open(self.units_path, newline="") as f:
            for i, u in enumerate(csv.DictReader(f)):
                n = i + 1
                if i >= len(legacy):
                    break
                v = build_struct_vec(self.vocab, {name: u.get(name) for name, _ in CAT_FIELDS},
                                     n_img=int(nslots_u[i]), age=age_days(u["date"], u.get("creative_create_date")))
                if not np.array_equal(v, legacy[i]):
                    bad.append(i)
        if n != len(legacy):
            raise AssertionError(f"units 行数 {n} 与 struct 行数 {len(legacy)} 不一致")
        return {"n_units": int(len(legacy)), "n_mismatch": int(len(bad)), "equal": not bad}

    def load_plan(self, dev, plan_path=None):
        """I1 的 plan 分支：按 aweme 建 (A, 8, 512) 张量 + mask（与 run_noattr_83d.load_plan 同值）。"""
        p = plan_path or V2._feature_file(self.data_dir, PLAN_RELS, "CTR_V2_PLAN_EMB")
        z = np.load(p)
        aws = sorted(self.aw_ix)
        P = np.zeros((len(aws), V2.MAXI, 512), np.float32)
        M = np.zeros((len(aws), V2.MAXI), bool)
        for a in aws:
            v = np.asarray(z[a], np.float32)[:V2.MAXI]
            P[self.aw_ix[a], :len(v)] = v
            M[self.aw_ix[a], :len(v)] = True
        z.close()
        l2 = np.linalg.norm(P, axis=-1)
        assert not (M & (l2 == 0)).any(), "plan valid_chunk 里出现零向量"
        assert not ((~M) & (l2 > 0)).any(), "plan padding 槽出现非零向量"
        return torch.tensor(P).to(dev), torch.tensor(M).to(dev)

    def train_pairs(self, train_idx):
        """基线口径的训练 pair：ctr20 子集 + isq 权重（∝ 1/√n_campaign，均值归一到 1）。"""
        tr = train_idx[self.p_is20[train_idx]]
        cnt = collections.Counter(self.p_camp[tr])
        w = np.array([1.0 / math.sqrt(cnt[c]) for c in self.p_camp[tr]], np.float32)
        w /= w.mean()
        return tr, w, cnt


def verify_attr_join(d, attr_path, train_idx, test_idx):
    """逐 pair 校验 join：行数、pair 顺序、a/b 侧 aweme、覆盖计数与 join_report 一致（无扇出/无错位）。"""
    base = os.path.dirname(os.path.abspath(attr_path))
    pidx_p = os.path.join(base, "pair_index.npz")
    rep_p = os.path.join(base, "join_report.json")
    assert os.path.exists(pidx_p) and os.path.exists(rep_p), f"attr 目录缺 pair_index.npz / join_report.json: {base}"
    with np.load(pidx_p, allow_pickle=False) as z:
        pi = {k: np.asarray(z[k]) for k in z.files}
    rep = json.load(open(rep_p))
    _, _, _, aweme, usable = read_attr_arrays(attr_path)
    aws = sorted(d.aw_ix)
    aw_unit = np.array([aws[int(i)] for i in d.u_aw_np])
    out = {}
    for split, idx in (("train", train_idx), ("test", test_idx)):
        idx = np.asarray(idx)
        assert len(pi[f"{split}_idx_a"]) == len(idx), f"{split}: pair_index 行数 {len(pi[f'{split}_idx_a'])} != {len(idx)}"
        assert np.array_equal(pi[f"{split}_pair_idx"], idx), f"{split}: pair_index 顺序与 split.json 不一致"
        ia, ib = pi[f"{split}_idx_a"], pi[f"{split}_idx_b"]
        assert np.array_equal(aweme[ia], aw_unit[d.p_ua[idx]]), f"{split}: a 侧 aweme 与 features 行不对应（join 错位）"
        assert np.array_equal(aweme[ib], aw_unit[d.p_ub[idx]]), f"{split}: b 侧 aweme 与 features 行不对应（join 错位）"
        ma, mb = pi[f"{split}_mask_a"].astype(bool), pi[f"{split}_mask_b"].astype(bool)
        assert np.array_equal(ma, usable[ia]) and np.array_equal(mb, usable[ib]), \
            f"{split}: pair_index mask 与 features.mask 不一致"
        sr = rep["splits"][split]
        assert int(ma.sum()) == int(sr["aweme_a_usable"]), (split, "a usable", int(ma.sum()), sr["aweme_a_usable"])
        assert int(mb.sum()) == int(sr["aweme_b_usable"]), (split, "b usable", int(mb.sum()), sr["aweme_b_usable"])
        assert int((ma & mb).sum()) == int(sr["both_usable_rows"]), (split, "both", int((ma & mb).sum()))
        assert int((~(ma & mb)).sum()) == int(sr["pair_missing_any"]), (split, "missing", int((~(ma & mb)).sum()))
        out[split] = {"pairs": int(len(idx)), "a_usable": int(ma.sum()), "b_usable": int(mb.sum()),
                      "pairs_missing_any": int((~(ma & mb)).sum())}
    nmiss = int((~usable[d.attr_rows]).sum())
    assert nmiss == int(d.attr_meta["n_units_missing"]), (nmiss, d.attr_meta)
    log(f"[attr-join] OK fanout=0 train={out['train']} test={out['test']} unit_missing_mask0={nmiss}")
    return out


def load_split(split_dir=SPLIT_DIR):
    """读取 83d 严格时间+campaign 切分 `split.json`，返回 `(train_idx, test_idx, split_dict)`。"""
    s = json.load(open(os.path.join(split_dir, "split.json")))
    return np.array(s["train_idx"], np.int64), np.array(s["test_idx"], np.int64), s


def build_groups_np(u_camp, u_aw, u_show, u_click, u_date, train_idx, p_ua, p_ub, p_camp, p_btn, p_btt, p_lsr,
                    test_idx, split=SPLIT_DATE, rel_thr=0.2, bt_weight="log1p", isq=0.5, a0=1.0):
    """listwise / BT 的分组（纯 numpy，可单测）。

    训练 unit = date < split 且 campaign 不在 test campaign 集合（与 split 的训练侧同规则）。
    每个 (campaign, aweme) 取 show 最大的 unit 作代表（并列取 unit id 最小）；representative 按 (campaign, aweme) 排序。
    """
    u_camp, u_aw, u_date = np.asarray(u_camp), np.asarray(u_aw), np.asarray(u_date)
    u_show, u_click = np.asarray(u_show, np.float64), np.asarray(u_click, np.float64)
    p_ua, p_ub, p_btn, p_btt, p_lsr, p_camp = (np.asarray(x) for x in (p_ua, p_ub, p_btn, p_btt, p_lsr, p_camp))
    n_units = len(u_camp)
    test_camps = set(p_camp[np.asarray(test_idx)].tolist())
    tr_u = np.flatnonzero((u_date < split) & ~np.isin(u_camp, list(test_camps)))
    if not len(tr_u):
        raise ValueError("训练侧没有任何 unit")
    # 代表 unit：lexsort 的最后一个键是主键 → (campaign, aweme, -show, unit id)
    o = np.lexsort((tr_u, -u_show[tr_u], u_aw[tr_u], u_camp[tr_u]))
    s = tr_u[o]
    c1, a1 = u_camp[s], u_aw[s]
    first = np.r_[True, (c1[1:] != c1[:-1]) | (a1[1:] != a1[:-1])]
    reps = s[first]                                   # 每组第一个（show 最大）= 代表，按 (campaign, aweme) 排序
    rep_ix = np.full(n_units, -1, np.int64)           # unit id → 它的代表在 reps 里的下标；非训练侧 = -1
    rep_ix[s] = np.cumsum(first) - 1
    camp_ids, gstart = np.unique(u_camp[reps], return_index=True)
    gsize = np.diff(np.r_[gstart, len(reps)])
    m0 = float(u_click[tr_u].sum() / u_show[tr_u].sum())
    b0 = a0 * (1.0 - m0) / m0
    ctr_smooth = ((u_click[reps] + a0) / (u_show[reps] + a0 + b0)).astype(np.float32)
    # BT pair：映射到代表 unit；只保留两端都在训练侧且 aweme 不同的 pair
    pi = np.asarray(train_idx)
    ra, rb = rep_ix[p_ua[pi]], rep_ix[p_ub[pi]]
    ok = (ra >= 0) & (rb >= 0) & (ra != rb) & (p_btn[pi] > 0)
    k = pi[ok]
    ra, rb = ra[ok], rb[ok]
    ctr = u_click / np.maximum(u_show, 1e-9)
    ctr_a, ctr_b = ctr[p_ua[k]], ctr[p_ub[k]]
    rel = np.abs(ctr_a - ctr_b) / np.maximum(ctr_a, ctr_b)
    w_rel = np.minimum(1.0, rel / rel_thr) if rel_thr > 0 else np.ones(len(k))
    cnt = collections.Counter(p_camp[k].tolist())
    w_isq = np.array([cnt[c] ** (-float(isq)) for c in p_camp[k].tolist()], np.float64)
    w_bt = np.asarray(V2.norm_bt_weights(p_btn[k], p_camp[k], bt_weight), np.float64)
    w = (w_rel * w_isq * w_bt).astype(np.float32)
    cpos = {c: i for i, c in enumerate(camp_ids.tolist())}
    camp_ix = np.array([cpos[c] for c in p_camp[k].tolist()], np.int64)
    order = np.argsort(camp_ix, kind="stable")
    camp_sorted = camp_ix[order]
    bt_start = np.searchsorted(camp_sorted, np.arange(len(camp_ids)))
    bt_len = np.searchsorted(camp_sorted, np.arange(len(camp_ids)), side="right") - bt_start
    stats = {
        "n_train_units": int(len(tr_u)), "n_train_campaigns": int(len(np.unique(u_camp[tr_u]))),
        "n_reps": int(len(reps)), "n_groups": int(len(camp_ids)),
        "n_groups_ge2": int((gsize >= 2).sum()), "n_groups_eq1": int((gsize == 1).sum()),
        "n_reps_in_groups_ge2": int(gsize[gsize >= 2].sum()),
        "n_groups_gt_cap12": int((gsize > 12).sum()), "max_group": int(gsize.max()), "median_group": float(np.median(gsize)),
        "n_bt_pairs": int(len(k)), "n_bt_pairs_dropped": int((~ok).sum()), "n_train_pairs": int(len(pi)),
        "n_bt_campaigns": int(len(set(p_camp[k].tolist()))),
        "frac_w_rel_lt1": float((w_rel < 1).mean()) if len(k) else None,
        "prior_ctr_m0": m0, "a0": a0, "b0": b0, "rel_thr": rel_thr, "bt_weight": bt_weight, "isq": isq,
    }
    return {
        "reps": reps, "rep_ix": rep_ix, "camp_ids": camp_ids, "group_start": gstart, "group_size": gsize,
        "ctr_smooth": ctr_smooth,
        # ra / rb = pair 两侧代表 unit 在 reps 里的下标（rep_ix 的值）；t / off / w / camp_ix 按 campaign 排序存放
        "bt": {"ra": ra[order], "rb": rb[order], "t": p_btt[k][order].astype(np.float32),
               "off": p_lsr[k][order].astype(np.float32), "w": w[order], "camp_ix": camp_sorted,
               "start": bt_start.astype(np.int64), "len": bt_len.astype(np.int64), "rel": rel[order]},
        "stats": stats,
    }


class CTRListDataV4:
    """build_groups_np 的结果搬到 device 上，供 listwise 训练循环用。"""

    def __init__(self, g, dev):
        self.dev = dev
        self.reps_np = g["reps"]
        self.reps = torch.as_tensor(g["reps"], device=dev)
        self.rep_ix = torch.as_tensor(g["rep_ix"], device=dev)
        self.group_start, self.group_size = g["group_start"], g["group_size"]
        self.camp_ids = g["camp_ids"]
        self.ctr_smooth = torch.as_tensor(g["ctr_smooth"], device=dev)
        bt = g["bt"]
        self.bt = {k: torch.as_tensor(bt[k], device=dev) for k in ("ra", "rb", "t", "off", "w")}
        self.bt_start, self.bt_len = bt["start"], bt["len"]
        self.stats = g["stats"]
        self.n_reps = int(len(self.reps_np))

    def shards_per_epoch(self, cap):
        """按分片上限 `cap` 统计每个 epoch 的有效 listwise 片数（跳过仅有 1 个代表 unit 的 campaign）。"""
        return int(sum(max(1, math.ceil(n / cap)) for n in self.group_size if n >= 2))


def epoch_shards(data: CTRListDataV4, rng, cap=12):
    """一个 epoch 的 shard 列表 [(camp_ix, 代表 unit 在 reps 里的下标)]，已随机打乱。

    |组| < 2 的 campaign 跳过（无法比较）；|组| ≤ cap 整组一片；否则随机均分成 ceil(|组|/cap) 片，每片 2..cap 个。
    每个 representative 每个 epoch 恰好出现一次。打分时用 data.reps[下标] 取 unit id。
    """
    shards = []
    for c in range(len(data.group_size)):
        n = int(data.group_size[c])
        if n < 2:
            continue
        g = np.arange(int(data.group_start[c]), int(data.group_start[c]) + n)
        if n <= cap:
            shards.append((c, g))
            continue
        g = g[rng.permutation(n)]
        shards.extend((c, x) for x in np.array_split(g, int(math.ceil(n / cap))))
    order = rng.permutation(len(shards))
    return [shards[i] for i in order]


def pack_batches(shards, batch_units=128):
    """整片拼接：累计 unit 数达到 batch_units 就切一个 batch（所以每个 batch ≥ batch_units，最后一批除外）。"""
    batches, cur, n = [], [], 0
    for sh in shards:
        cur.append(sh)
        n += len(sh[1])
        if n >= batch_units:
            batches.append(cur)
            cur, n = [], 0
    if cur:
        batches.append(cur)
    return batches


# ---------------------------------------------------------------- losses
def listwise_ce(z, target_w, row, sizes, tau=1.0):
    """Plackett-Luce / softmax 交叉熵：各片等权平均。

    z        : (B,) 各 unit 的原始分数
    target_w : (B,) 未归一化的目标权重（片内归一后求和为 1）
    row      : (B,) 每个 unit 属于第几片
    sizes    : 每片的大小（≥2），sum(sizes) = B
    tau      : 温度，softmax(z/τ) 对齐 target_w^(1/τ) 归一后的分布；τ=1 即 p_u ∝ target_w
    """
    S, L = len(sizes), int(max(sizes))
    # 铺成 (S, L) 密矩阵统一算 log_softmax：空槽填 -inf 使 softmax 概率为 0；最终只按 (row, col) 取真实位置，
    # 避免 0 * (-inf) = NaN，并对 S 个片做等权平均（不再乘 isq 权重）。
    zp = torch.full((S, L), float("-inf"), dtype=z.dtype, device=z.device)
    col = torch.cat([torch.arange(s, device=z.device) for s in sizes])
    zp[row, col] = z / tau
    p = torch.zeros(S, L, dtype=z.dtype, device=z.device)
    p[row, col] = target_w ** (1.0 / tau)
    p = p / p.sum(1, keepdim=True)
    logp = torch.log_softmax(zp, dim=1)
    return -(p[row, col] * logp[row, col]).sum() / S


def bt_bce(za, zb, target, off, w):
    """加权 BCE(s_a − s_b + off, target) / Σw（BT 辅助项；off = log(show_a/show_b)）。空输入返回带梯度的 0 标量。"""
    if za.numel() == 0:
        return za.sum() * 0.0
    l = F.binary_cross_entropy_with_logits(za - zb + off, target, reduction="none")
    return (w * l).sum() / w.sum().clamp_min(1e-6)


def lr_scale(step, total, warm):
    """线性 warmup + cosine（与 run_noattr_83d / ctr_rm_v2 同式）。"""
    return (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def warmup_steps(total):
    """按总步数 5% 计算线性 warmup 步数（至少 1 步）。"""
    return max(1, int(0.05 * total))


def make_list_step(data: CTRListDataV4, bt_coef=0.5, tau=1.0):
    """返回 step_fn(z, ridx, sizes, row, camps) → (loss, L_list, L_bt)。

    z    : (B,) 这批 representative 的分数（与 ridx 等长、同序）
    ridx : (B,) 每个 representative 在 reps 里的下标（epoch_shards 给的就是它）
    """
    dev = data.dev

    def fn(z, ridx, sizes, row, camps):
        l_list = listwise_ce(z, data.ctr_smooth[ridx], row, sizes, tau)
        # 本 batch 的 BT pair：这些 campaign 的全部 pair 里，两端代表 unit 都在这个 batch 的那些。
        # 大 campaign 可能在一个 batch 里占多片，campaign 要去重，否则它的 pair 会被重复拼接。
        uniq = sorted({int(c) for c in camps})
        pidx = torch.cat([torch.arange(int(data.bt_start[c]), int(data.bt_start[c] + data.bt_len[c]), device=dev)
                          for c in uniq if data.bt_len[c] > 0] or
                         [torch.zeros(0, dtype=torch.long, device=dev)])
        pos = torch.full((data.n_reps,), -1, dtype=torch.long, device=dev)
        pos[ridx] = torch.arange(len(ridx), device=dev)
        # bt["ra"] / bt["rb"] 也是 reps 里的下标：直接查它在不在这个 batch
        pa, pb = pos[data.bt["ra"][pidx]], pos[data.bt["rb"][pidx]]
        m = (pa >= 0) & (pb >= 0)
        l_bt = bt_bce(z[pa[m]], z[pb[m]], data.bt["t"][pidx[m]], data.bt["off"][pidx[m]], data.bt["w"][pidx[m]])
        return l_list + bt_coef * l_bt, l_list, l_bt

    return fn


# ---------------------------------------------------------------- training loops
def _save_ckpt(rd, net, model, d, settings):
    cfg_fn = getattr(net, "model_config", None)
    cfg = cfg_fn() if callable(cfg_fn) else model_config(net)     # Step 3 的 C1/C2/C3 自带 config
    attr_dim = int(getattr(d, "attr_dim", 0))
    torch.save({"model": net.state_dict(), "model_kind": model, "struct_dim": STRUCT_DIM + attr_dim,
                "dim": d.dim, "attr_dim": attr_dim, "attr": getattr(d, "attr_path", None),
                "vocab": d.vocab, "cat_fields": d.cat_fields, "vocab_source": d.vocab_source,
                "config": cfg, "settings": settings}, os.path.join(rd, "ckpt.pt"))


def _common_settings(a, d, seed, **more):
    s = dict(model=a.model, mode=d.spec["mode"], seed=seed, total_steps=a.steps, batch=a.batch, lr=a.lr, wd=a.wd,
             dropout=a.dropout, use_missing=bool(getattr(a, "use_missing", False)),
             warmup=warmup_steps(a.steps), schedule="linear warmup 5% + cosine",
             select="final_step（固定步数，无 val，无早停；ckpt.pt = 最后一步）", early_stopping=False,
             n_test_units=int(len(a.test_units)), n_test_pairs=int(len(a.test_idx)),
             train_rule="period!=L & dates<20261116 & campaign not in test campaigns",
             folds_file=os.path.relpath(a.folds_path, REPO), data_dir=os.path.relpath(d.data_dir, REPO),
             vision_emb=getattr(d, "vis_path", None) if a.model in ("I0", "I1") + C_MODELS else None,
             text_emb=getattr(d, "title_emb_path", None) if a.model in ("I0", "I1") + C_MODELS else None,
             plan_emb=getattr(d, "vis_path", None) if a.model == "P0"
             else (a.plan_path if a.model in ("I1",) + C_MODELS else None),
             struct_dim=STRUCT_DIM + int(getattr(d, "attr_dim", 0)),
             attr=(os.path.relpath(getattr(d, "attr_path", None), REPO) if getattr(d, "attr_path", None) else None),
             attr_dim=int(getattr(d, "attr_dim", 0)), attr_meta=getattr(d, "attr_meta", None),
             n_vocab={k: len(v) for k, v in d.vocab.items()},
             vocab_source=d.vocab_source, title_emb_coverage=d.title_coverage,
             struct_check=d.struct_check, started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    s.update(more)
    return s


def run_pairwise(a, data, train_idx, seed, rd, curve_steps=()):
    """基线复刻：ctr20 pair 上的 pairwise BCE + isq 权重（run_noattr_83d.cmd_train 的训练循环逐行相同）。

    与基线的唯一差别是 ckpt 多带 config、多存 curve_scores.npz（eval 模式打分，不消耗随机数、不改参数）。
    """
    dev = data.dev
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed)
    tr_ix_all, w, cnt = data.train_pairs(train_idx)
    model = build_net(a.model, data, a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.steps
    warm = warmup_steps(total)
    base_lrs = [g["lr"] for g in opt.param_groups]
    cfg_fn = getattr(model, "model_config", None)
    settings = _common_settings(a, data, seed, objective="pairwise", label="ctr20", samp="isq",
                                config=cfg_fn() if callable(cfg_fn) else model_config(model),
                                n_params=count_params(model),
                                n_train_pairs=int(len(train_idx)), n_train_ctr20_pairs=int(len(tr_ix_all)),
                                n_train_campaigns=len(cnt), curve_steps=sorted(int(s) for s in curve_steps),
                                epochs_equiv=a.steps * a.batch / max(1, len(tr_ix_all)))
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), ensure_ascii=False, indent=1)
    y20 = torch.as_tensor(data.p_y20, device=dev)
    ua = torch.as_tensor(data.p_ua, device=dev)
    ub = torch.as_tensor(data.p_ub, device=dev)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    wt = torch.as_tensor(w, device=dev)
    step, run_loss, t1 = 0, [], time.time()
    curve = {}
    model.train()
    for ep in range(100000):
        order = rng.permutation(len(tr_ix_all))
        for s in range(0, len(order), a.batch):
            if step >= total:
                break
            j = torch.as_tensor(tr_ix_all[order[s:s + a.batch]], device=dev)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_scale(step, total, warm)
            drop_a = drop_b = None
            if getattr(a, "plan_drop", 0.0) > 0 and data.plan is not None:
                # Step 3：让 [MISSING]_plan 真正被训练到（每条边独立丢整块 plan）
                drop_a = {"plan": torch.rand(len(j), device=dev) < a.plan_drop}
                drop_b = {"plan": torch.rand(len(j), device=dev) < a.plan_drop}
            logit = (unit_scores(model, data, a.model, ua[j], data.plan, drop_a)
                     - unit_scores(model, data, a.model, ub[j], data.plan, drop_b))
            lw = wt[order[s:s + a.batch]]
            loss = (lw * F.binary_cross_entropy_with_logits(logit, y20[j], reduction="none")).sum() / lw.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            run_loss.append(float(loss))
            if step % 100 == 0 or step == total:
                mf.write(json.dumps({"step": step, "epoch": ep + 1, "loss": round(float(np.mean(run_loss)), 6),
                                     "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t1, 1)}) + "\n")
                mf.flush()
                run_loss = []
            if step in curve_steps:
                curve[step] = score_units(model, data, a.model, a.test_units, data.plan)
        if step >= total:
            break
    mf.close()
    sc = score_units(model, data, a.model, a.test_units, data.plan)
    curve[total] = sc
    np.savez(os.path.join(rd, "scores.npz"), unit=a.test_units, score=sc.astype(np.float32),
             ua=data.p_ua[a.test_idx], ub=data.p_ub[a.test_idx], test_pair_idx=a.test_idx)
    np.savez(os.path.join(rd, "curve_scores.npz"), unit=a.test_units,
             **{f"step_{k}": v.astype(np.float32) for k, v in sorted(curve.items())})
    _save_ckpt(rd, model, a.model, data, settings)
    secs = round(time.time() - t1, 1)
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "secs": secs,
            "secs_per_step": round(secs / max(1, step), 4), "selection": "final_step", "early_stopping": False,
            "objective": "pairwise"}
    json.dump(done, open(os.path.join(rd, "done.json"), "w"))
    return done


def run_listwise(a, data, ld: CTRListDataV4, seed, rd, curve_steps=()):
    """listwise（整组 Plackett-Luce，软目标）+ BT 辅助，group sampler。

    bt_coef=0 即纯 Plackett-Luce：损失 = L_list，BT 辅助项不进损失（L_bt 只作诊断记录）。
    """
    dev = data.dev
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed)
    model = build_net(a.model, data, a.dropout, use_missing=a.use_missing).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.steps
    warm = warmup_steps(total)
    base_lrs = [g["lr"] for g in opt.param_groups]
    st = dict(ld.stats)
    # bt_coef=0 时之前仍写死 "listwise+bt" / "软权重"，纯 PL 的 run 会被错标成带 BT 辅助项的目标。
    # v4 listwise 单因素消融（2026-12-06）只改这里的标注；训练数学未动。
    obj_name = "listwise+bt" if float(a.bt_coef) > 0 else "listwise"
    label = ("all pairs（软权重）+ 组内软目标" if float(a.bt_coef) > 0
             else "组内软目标（纯 Plackett-Luce，无 BT 辅助项）")
    settings = _common_settings(
        a, data, seed, objective=obj_name, label=label, samp="group",
        loss_formula=f"L_list + {float(a.bt_coef):g}·L_bt" if float(a.bt_coef) > 0 else "L_list",
        config=model_config(model),
        list_tau=a.list_tau, bt_coef=a.bt_coef, cap=a.cap, batch_units=a.batch, rel_thr=a.rel_thr, bt_weight=a.bt_weight,
        isq=a.isq, plan_drop=a.plan_drop, use_missing=a.use_missing,
        struct_target="p_u ∝ ctr_smooth^(1/tau)，每片等权", bt_target="BCE(s_a-s_b+log(show_a/show_b), c_a/(c_a+c_b))",
        bt_weight_rule="w_rel * n_campaign^-isq * norm_bt_weights(bt_n)", shard_rule="|组|>cap 的 campaign 每 epoch 随机均分",
        n_train_pairs=st["n_train_pairs"], n_train_ctr20_pairs=int(data.p_is20[a.train_idx].sum()),
        n_train_campaigns=st["n_train_campaigns"], list_stats=st,
        shards_per_epoch=ld.shards_per_epoch(a.cap), curve_steps=sorted(int(s) for s in curve_steps),
        unit_passes_equiv=a.steps * a.batch / max(1, st["n_reps"]), n_params=int(sum(p.numel() for p in model.parameters())))
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), ensure_ascii=False, indent=1)
    step_fn = make_list_step(ld, a.bt_coef, a.list_tau)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    step, t1, ep = 0, time.time(), 0
    run = collections.defaultdict(list)
    curve = {}
    model.train()
    while step < total:
        ep += 1
        batches = pack_batches(epoch_shards(ld, rng, a.cap), a.batch)
        if not batches:
            raise RuntimeError("没有任何 ≥2 个 aweme 的 campaign，listwise 无法训练")
        for batch in batches:
            if step >= total:
                break
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_scale(step, total, warm)
            # epoch_shards 给的 g_ 是"代表 unit 在 reps 里的下标"；打分要用真实 unit id（ld.reps[ridx]），
            # 而 listwise_ce / BT 的软目标与 pair 映射都按 rep 下标（ridx）对齐。
            ridx = torch.cat([torch.as_tensor(g_, device=dev) for _, g_ in batch])
            units = ld.reps[ridx]
            sizes = [len(g_) for _, g_ in batch]
            row = torch.repeat_interleave(torch.arange(len(batch), device=dev), torch.as_tensor(sizes, device=dev))
            drop = None
            if a.plan_drop > 0 and data.plan is not None:
                drop = {"plan": torch.rand(len(units), device=dev) < a.plan_drop}
            z = unit_scores(model, data, a.model, units, data.plan, drop)
            loss, l_list, l_bt = step_fn(z, ridx, sizes, row, [c for c, _ in batch])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            run["loss"].append(float(loss)); run["l_list"].append(float(l_list)); run["l_bt"].append(float(l_bt))
            if step % 100 == 0 or step == total:
                mf.write(json.dumps({"step": step, "epoch": ep, "loss": round(float(np.mean(run["loss"])), 6),
                                     "l_list": round(float(np.mean(run["l_list"])), 6),
                                     "l_bt": round(float(np.mean(run["l_bt"])), 6),
                                     "n_units": int(len(units)), "lr": opt.param_groups[0]["lr"],
                                     "elapsed_s": round(time.time() - t1, 1)}) + "\n")
                mf.flush()
                run = collections.defaultdict(list)
            if step in curve_steps:
                curve[step] = score_units(model, data, a.model, a.test_units, data.plan)
    mf.close()
    sc = score_units(model, data, a.model, a.test_units, data.plan)
    curve[total] = sc
    np.savez(os.path.join(rd, "scores.npz"), unit=a.test_units, score=sc.astype(np.float32),
             ua=data.p_ua[a.test_idx], ub=data.p_ub[a.test_idx], test_pair_idx=a.test_idx)
    if a.use_missing and data.plan is not None:
        # img 视图诊断：测试集全体 unit 的 plan 整块换成 [MISSING]_plan
        sc_img = score_units(model, data, a.model, a.test_units, data.plan, np.ones(len(a.test_units), bool))
        np.savez(os.path.join(rd, "scores_imgview.npz"), unit=a.test_units, score=sc_img.astype(np.float32),
                 ua=data.p_ua[a.test_idx], ub=data.p_ub[a.test_idx], test_pair_idx=a.test_idx)
    np.savez(os.path.join(rd, "curve_scores.npz"), unit=a.test_units,
             **{f"step_{k}": v.astype(np.float32) for k, v in sorted(curve.items())})
    _save_ckpt(rd, model, a.model, data, settings)
    secs = round(time.time() - t1, 1)
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "epochs": ep, "secs": secs,
            "secs_per_step": round(secs / max(1, step), 4), "selection": "final_step", "early_stopping": False,
            "objective": obj_name}
    json.dump(done, open(os.path.join(rd, "done.json"), "w"))
    return done
