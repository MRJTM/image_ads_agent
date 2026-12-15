#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 的图像侧结构变体（新增文件，不改 `ctr_rm_v5.py`）。

核心作用：
  在不动 v5 其余分支（id / title / plan / OCR / token / MLP 头）的前提下，提供视觉分支实现。
  **定案结构（默认）**：
    dual : SigLIP pooled 序列 + 无位置编码双路读出（cover/rest）+ 张数通道，**不带 patch**
           （`VisionDual`；实验期叫 `v1_nopos`，保留为等价别名）。详见 `model/README.md`。
  **experimental 对照（保留但不再默认）**：
    pool : 与 `CTRRewardModelV5` 的视觉分支逐位一致（`SeqBranch(encoder_dim→vision_out)` + masked attn pool）；
    pool_cnt / pool_big : 只加张数通道 / 只加读出容量，用来拆 pool 的增益来源；
    v1 / v1_nocnt / v1_flat : 带位置编码的序列编码器及其消融；
    v2   : 前 P 图 4×4 空间 patch 的层级压缩（2 个 query 每图池化）+ 顺序编码与双路读出
           （P = cfg.patch_nimg，默认 4）；batch 5–6 结论：否；
    v3   : VLM 式 72-token（前 4 图 global+16 patch）+ 5 query 零初始化门控 cross-attention；batch 5–6 结论：否；
    patchcat : 每图 `[pooled(L2) ; mean(patch)(LN)]` → Linear(2d→d) → pool；test 内容档不显著、val 稳定掉分，否。

输入（`unit_batch` 字典，由 `dataset_v5_img.ImgV5Data.unit_batch(uids)` 装配）：
  - 三模式共用：`ids (B,n_id)` int64、`n_img (B,1)` float32（归一化图数）、
    `vision (B,8,d)` float32、`vision_mask (B,8)` bool、`vision_slot (B,8)` int64（0..7 展示位）；
    v3 的 query 侧还会用 `title (B,768)`、`plan_sent (B,N,512)+mask`（或 `plan_tok+mask`）；
  - v2/v3/patchcat 追加：`vision_patch (B,8,16,d)` float32、`vision_patch_mask (B,8)` bool。
    **数据层契约（默认）**：patch_nimg=4（老限制）时只有前 4 张图的 patch 可能是有效块；第 5–8 张图
    patch 位置全 0 且 `vision_patch_mask=False`。patch_nimg=8 时 8 张图都可有效（v2/patchcat；v3 固定 4）。

形状 / mask 语义（所有模式统一）：
  - 视觉序列按「展示位 0..7」排列；`vision_mask[:, i] == False` 的槽位是 padding，必须完全不参与计算；
  - 每个样本的 `vision_mask` 可能整行全 False（该 aweme 无图）→ 视觉分支输出可学习 `empty` 向量，
    前向/反向全程有限值（不能出现 `softmax(-inf)` 的 NaN，沿用 `MaskedAttentionPool` 的填零技巧）；
  - patch mask 额外乘 `vision_mask`：padding 图即便 patch 数组非零也必须被屏蔽。

输出：
  - 4 种模式都返回 `(B, cfg.vision_out)` float32（默认 256），因此 v5 的 `fused_dim` / MLP 头 / ckpt
    接口完全不变；
  - `CTRRewardModelV5Img.score_units(b)`：`vision_mode=="pool"` 时直接 `super().score_units(b)`，
    其余模式只把父类那一行 `parts.append(self.vision(...))` 换成 `parts.append(self.vision_x(b))`。

与其他模块的关系：
  - 父类 `CTRRewardModelV5`（`ctr_rm_v5.py`）负责 id/title/plan/OCR/token 分支与融合头；本文件只替换视觉分支；
  - `ImgV5Config` 是 `V5Config` 的子类，多了视觉结构开关与 5 个正则项，随 ckpt 的 `config` 落盘；
  - 训练入口 `train/train_ctr_rm_v5_img.py`；数据入口 `data/dataset_v5_img.py`；
    单测 `tests/test_v5_img.py`。

正则开关（全部在 `cfg` / CLI 上，默认值按 plan 文档）：
  vision_dropout=0.05（输入特征 dropout）、attn_dropout=0.10、patch_dropout=0.15（只丢 patch 不丢 global）、
  query_modality_dropout=0.10（训练时按样本随机丢 `q_id` / `q_plan`）、drop_path=0.10（残差随机深度）。

参数预算（vision_dim=768 的 CLIP-L/14；`tests/test_v5_img.py` 有断言）：
  pool ≈ 0.296M（= v5 原视觉分支）；v1 ≈ 0.666M；v2 ≈ 0.639M；v3 ≈ 0.696M。
  v2 的 patch/global 共用同一个 `Linear(d→192)`，v3 的全局残差先各投 64 维再拼，都是为压进上限。
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data.dataset_v5 import V5Config  # noqa: E402
from code.reward.ctr.model.ctr_rm_v5 import CTRRewardModelV5, MaskedAttentionPool  # noqa: E402

MAX_IMAGES = 8              # 展示位槽数（与 dataset_v5.MAX_IMAGES 对齐）
PATCH_IMAGES = 4            # 只有前 4 张图带 patch


def _vision_max_n(cfg):
    """`n_img` 的分母：优先读 `cfg.vision_max_n`（数据侧 `--max-n` 会写进 ckpt），旧 ckpt 缺字段回退 `MAX_IMAGES`。

    数据侧算的是 `n_img = n_slot / max_n`；模型端必须用同一个分母才能还原张数。槽位 / 位置编码 / 张数嵌入
    都按 `MAX_IMAGES` 定义，所以分母超出该范围时直接报错，而不是静默按 8 算（P1-1）。
    """
    mx = int(getattr(cfg, "vision_max_n", MAX_IMAGES) or MAX_IMAGES)
    if not (1 <= mx <= MAX_IMAGES):
        raise ValueError(f"vision_max_n={mx} 超出模型槽位数 1..{MAX_IMAGES}（n_img 分母与槽位定义必须一致）")
    return mx
PATCH_GRID = 4              # 4×4 空间块
N_PATCH = PATCH_GRID * PATCH_GRID
D1 = 256                    # v1 顺序编码器工作宽度
D2 = 192                    # v2 / v3 工作宽度
N_HEADS = 4


@dataclass
class ImgV5Config(V5Config):
    """v5 配置 + 图像侧变体开关。字段会随 ckpt 的 `config` 一起落盘，复原结构不需要额外参数。

    继承 `V5Config` 的自定义 dataclass：`to_dict` / `from_dict` 会带上这些新字段；
    父类模型只读它认识的字段，所以同一个 dict 在 v5 里也能正常解析（多余键被 `from_dict` 忽略）。
    """
    vision_mode: str = "dual"           # 定案结构；其余（pool/pool_cnt/pool_big/v1*/v2/v3/patchcat）为 experimental
    encoder: str = "siglip384"          # 定案底座；clipL14 / qwen3vlemb2b 仅用于对照
    vision_dropout: float = 0.05
    attn_dropout: float = 0.10
    patch_dropout: float = 0.15
    query_dropout: float = 0.10
    drop_path: float = 0.10
    patch_nimg: int = PATCH_IMAGES      # 每样本读多少张图的 patch（4=原限制；v2 可开到 8，v3 仍固定 4）


# ------------------------------------------------------------------ 小模块
class DropPath(nn.Module):
    """按样本的随机深度（stochastic depth）：训练时整条残差支路以概率 p 置零，其余样本除以 (1-p)。

    参数：p=丢弃概率。输入 `x (B, ...)` → 同形状。eval 或 p<=0 时为恒等映射。
    """

    def __init__(self, p=0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        """x: 任意首维为 batch 的 float 张量 → 同形状。"""
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        mask = torch.floor(torch.rand(shape, device=x.device, dtype=x.dtype) + keep)
        return x / keep * mask


class MaskedScorePool(nn.Module):
    """**无投影**的 masked attention pool：可学打分 `Linear(d→1)` → masked softmax → 加权求和。

    与 `ctr_rm_v5.MaskedAttentionPool` 的区别是省掉 `proj`（读出层已负责压维），用于 h_rest 这类
    「已经在工作宽度里」的池化；全 False 行的处理与父类一致（先填零打分再 mask，梯度处处有限）。
    """

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(int(dim), 1)

    def forward(self, x, mask):
        """x: `(B, L, d)` float32，mask: `(B, L)` bool → `(B, d)`；全 False 行返回 0 向量。"""
        s = self.score(x).squeeze(-1)
        s = s.masked_fill(~mask, float("-inf"))
        any_ = mask.any(dim=1, keepdim=True)
        # 不可挪：全 False 行先按均匀权重算（有限值），再由调用方替换成可学习的空向量，避免 NaN 梯度
        s = torch.where(any_, s, torch.zeros_like(s))
        w = torch.softmax(s, dim=1)
        w = torch.where(mask, w, torch.zeros_like(w))
        return (w.unsqueeze(-1) * x).sum(1)


class VisionSequenceEncoder(nn.Module):
    """v1 / v2 共用的「顺序 + 首图」编码器：投影 → +展示位/角色嵌入 → 1 层自注意力 → 双路读出。

    输入：`z (B,8,in_dim)`（v1 直接是 pooled 序列 d=768；v2 是每图 192-d 的 patch/global 融合表示）、
          `mask (B,8)` bool、`n_img (B,)` long（图数，用来查 `e_cnt`）。
    输出：`(B, out_dim)` float32；整行无图时输出可学习 `empty`。

    结构细节（不可随意挪）：
      - `slot` 是绝对展示位 PE（8×d_model），`role` 区分封面（第 0 张）与内页；
      - 自注意力 **只有 1 层且没有 FFN**（控参数），pre-LN；4 头、每头 d_model/4；
      - attention logits 加可学习 1D 相对位置偏置 `rel_bias[i-j+7]`（15×4，对每头一个标量）；
      - 读出 `[h_cover; h_rest; h_cover-h_rest; e_cnt]` → Linear(3*d_model+16 → out_dim) → LN；
        `h_rest` 用 masked pool 汇总第 1–7 张；单图集（没有内页）用可学习 `e_single`。
    """

    def __init__(self, in_dim, out_dim=256, d_model=D1, n_slot=MAX_IMAGES, n_heads=N_HEADS,
                 vision_dropout=0.05, attn_dropout=0.10, drop_path=0.10, cnt_dim=16, in_low_rank=0,
                 use_cnt=True, use_pos=True, readout="dual"):
        """`use_cnt` / `use_pos` / `readout` 是 v1 消融开关（默认全开 = 原 V1，参数与初始化逐位不变）。

        - `use_cnt=False`：不建 `cnt_emb`，`w_out` 输入从 `3*d_model+16` 变成 `3*d_model`；
        - `use_pos=False`：不建 `slot` / `role`（相对位置偏置 `rel_bias` 保留）；
        - `readout="flat"`：去掉 cover/rest/diff 三路与 `rest_pool` / `e_single`，改成对**全部**有效槽位的
          masked attention pool，再 concat `e_cnt` → `Linear(d_model+cnt_dim → out_dim)` → LN。
        """
        super().__init__()
        self.d_model, self.n_slot, self.n_heads, self.n_heads_dh = int(d_model), int(n_slot), int(n_heads), int(d_model) // int(n_heads)
        self.use_cnt, self.use_pos, self.readout = bool(use_cnt), bool(use_pos), str(readout)
        if self.readout not in ("dual", "flat"):
            raise ValueError(f"readout 只能是 dual / flat，收到 {readout!r}")
        self.in_drop = nn.Dropout(float(vision_dropout))
        # 输入投影：CLIP 768 直接用 d→d_model；SigLIP 1152 时用 rank-128 瓶颈（仍是线性映射，
        # 但参数量 295k→180k），保证 v1 在两种 encoder 下都不超 0.7M 视觉参数。
        if int(in_low_rank) > 0 and int(in_dim) > 768:
            self.w_in = nn.Sequential(nn.Linear(int(in_dim), int(in_low_rank), bias=False),
                                      nn.Linear(int(in_low_rank), self.d_model))
        else:
            self.w_in = nn.Linear(int(in_dim), self.d_model)
        self.ln_in = nn.LayerNorm(self.d_model)
        # 以下模块按开关**条件创建**；默认（全开）时创建顺序与老版本完全相同，保证同 seed 逐位一致
        if self.use_pos:
            self.slot = nn.Parameter(torch.zeros(self.n_slot, self.d_model))
            self.role = nn.Parameter(torch.zeros(2, self.d_model))
        # 1 层 pre-LN 自注意力：qkv 与 out 两个线性层（与标准 MHA 参数同量级），不加 FFN
        self.ln1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(float(attn_dropout))
        self.rel_bias = nn.Parameter(torch.zeros(2 * self.n_slot - 1, self.n_heads))
        self.res_dp = DropPath(float(drop_path))
        n_read = 0
        if self.readout == "dual":
            self.rest_pool = MaskedScorePool(self.d_model)
            self.e_single = nn.Parameter(torch.zeros(self.d_model))
            n_read = 3 * self.d_model
        else:
            self.flat_pool = MaskedScorePool(self.d_model)
            n_read = self.d_model
        if self.use_cnt:
            self.cnt_emb = nn.Embedding(self.n_slot + 1, int(cnt_dim))
            n_read += int(cnt_dim)
        self.w_out = nn.Linear(n_read, int(out_dim))
        self.ln_out = nn.LayerNorm(int(out_dim))
        self.empty = nn.Parameter(torch.zeros(int(out_dim)))

    def _self_attn(self, h, mask):
        """h: `(B,8,d)`，mask: `(B,8)` bool → `(B,8,d)`；padding 槽位不参与 key/value 聚合。"""
        B, N, D = h.shape
        dh = self.n_heads_dh
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, dh).permute(2, 0, 3, 1, 4)   # (3,B,H,N,dh)
        q, k, v = qkv[0], qkv[1], qkv[2]
        pos = torch.arange(N, device=h.device)
        rel = (pos[:, None] - pos[None, :]) + (self.n_slot - 1)                      # (N,N)，越界不会发生（N<=n_slot）
        bias = self.rel_bias[rel].permute(2, 0, 1)                                   # (H,N,N)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh) + bias
        logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))
        any_ = mask.any(dim=1)[:, None, None, None]          # (B,1,1,1)，对齐 (B,H,N,N)
        # 不可挪：整行无图时先把打分填 0（softmax 得有限均匀权重），再 mask 清零 → 反向不产生 NaN
        logits = torch.where(any_, logits, torch.zeros_like(logits))
        w = torch.softmax(logits, dim=-1)
        w = torch.where(mask[:, None, None, :], w, torch.zeros_like(w))
        w = self.attn_drop(w)
        o = torch.matmul(w, v)                                                       # (B,H,N,dh)
        return self.out(o.transpose(1, 2).reshape(B, N, D))

    def encode(self, z, mask, n_img):
        """z: `(B,8,in_dim)`；mask: `(B,8)` bool；n_img: `(B,)` long → `(B,8,d_model)` 图 token 表示。

        这是 `forward` 在读出之前的那一段（输入投影 + [位置/角色嵌入] + 1 层自注意力残差），
        padding 槽位的值不可信（靠 mask 屏蔽）。给融合结构（`ctr_rm_v5_fusion.PlanVisionCrossAttn`）
        当 key/value 用：与视觉分支共用同一次前向，不重复编码。`n_img` 只在 `use_pos` 时要编号。
        """
        B, N, _ = z.shape
        h = self.ln_in(self.w_in(self.in_drop(z)))
        if self.use_pos:
            pos = torch.arange(N, device=z.device)
            h = h + self.slot[:N] + self.role[(pos > 0).long()]
        return h + self.res_dp(self._self_attn(self.ln1(h), mask))

    def readout_vec(self, h, mask, n_img):
        """`encode` 的输出 `(B,8,d_model)` → `(B,out_dim)`；整行无图时输出可学习 `empty`。"""
        if self.readout == "dual":
            cover = h[:, 0]
            rest_mask = mask.clone()
            rest_mask[:, 0] = False
            rest = self.rest_pool(h, rest_mask)
            rest = torch.where(rest_mask.any(dim=1)[:, None], rest, self.e_single.unsqueeze(0).expand_as(rest))
            parts = [cover, rest, cover - rest]
        else:
            parts = [self.flat_pool(h, mask)]
        if self.use_cnt:
            parts.append(self.cnt_emb(n_img.clamp(0, self.n_slot)))
        o = self.ln_out(self.w_out(torch.cat(parts, dim=-1)))
        return torch.where(mask.any(dim=1)[:, None], o, self.empty.unsqueeze(0).expand_as(o))

    def forward(self, z, mask, n_img):
        """z: `(B,8,in_dim)`；mask: `(B,8)` bool；n_img: `(B,)` long（0..8）→ `(B,out_dim)`。

        `readout_vec(encode(...))`：与拆分前的实现逐行等价（拆开只是为了让融合结构复用同一份图 token）。
        """
        return self.readout_vec(self.encode(z, mask, n_img), mask, n_img)


class VisionV1(nn.Module):
    """V1：零新特征的顺序/首图感知编码器（输入就是现有 `(B,8,d)` pooled 序列 + mask）。

    `use_cnt` / `use_pos` / `readout` 三个开关用于消融（`v1_nocnt` / `v1_nopos` / `v1_flat`），
    默认值等价于原 V1；`VisionV1(cfg)` 的参数量与初始化与 batch 1 完全相同。
    """

    def __init__(self, cfg, use_cnt=True, use_pos=True, readout="dual"):
        super().__init__()
        self.max_n = _vision_max_n(cfg)          # n_img 的分母（cfg 里记的是数据侧真实的 --max-n）
        self.seq = VisionSequenceEncoder(cfg.vision_dim, cfg.vision_out, d_model=D1,
                                         vision_dropout=cfg.vision_dropout, attn_dropout=cfg.attn_dropout,
                                         drop_path=cfg.drop_path, in_low_rank=128,
                                         use_cnt=use_cnt, use_pos=use_pos, readout=readout)

    def forward(self, b):
        """b: unit_batch → `(B, cfg.vision_out)`。图数由 `n_img (B,1)` 还原成 0..max_n 的整数。"""
        n = torch.round(b["n_img"].squeeze(-1) * self.max_n).long()
        return self.seq(b["vision"], b["vision_mask"].bool(), n)

    def encode(self, b):
        """一次前向同时给出「分支读出」与「8 个图 token」：`((B,vision_out), (B,8,d_model), (B,8) bool)`。

        只在 `cfg.plan_xattn` 打开时被 `CTRRewardModelV5` 调用：cross-attn 需要图 token，而视觉分支
        也要自己的读出，两者共用 `VisionSequenceEncoder.encode` 的同一次前向（不重复算）。
        数值与 `forward(b)` 的读出逐位相同（同一个 `readout_vec`）。
        """
        mask = b["vision_mask"].bool()
        n = torch.round(b["n_img"].squeeze(-1) * self.max_n).long()
        h = self.seq.encode(b["vision"], mask, n)
        return self.seq.readout_vec(h, mask, n), h, mask


class VisionDual(VisionV1):
    """**正式定案结构**（mode=`dual`）：SigLIP pooled 序列 + 无位置编码双路读出（cover/rest）+ 张数通道。

    结构与 `VisionV1(cfg, use_cnt=True, use_pos=False, readout="dual")` 逐位相同（子类只把三个实验开关
    固定成定案取值，不改参数创建顺序，因此同 seed 的 state_dict 与实验期 `v1_nopos` 完全一致）：

      输入 `vision (B,8,1152)`（SigLIP pooled，未归一化）+ `vision_mask (B,8)` + `n_img (B,1)`；
      1. `in_drop` → `w_in`（1152→256，rank-128 瓶颈）→ `LayerNorm`；
      2. **不加**展示位/封面角色嵌入（`use_pos=False`；相对位置偏置 `rel_bias` 保留）；
      3. 1 层 4 头 pre-LN 自注意力（无 FFN）+ `DropPath(0.1)` 残差；
      4. 双路读出 `[h_cover ; h_rest ; h_cover-h_rest]` + `cnt_emb(n_img)`(16) → `Linear(784→256)` → LN；
      5. 整行无图（该 unit 无图）→ 可学习 `empty` 向量。
      输出 `(B, 256)` float32。

    为什么定它（batch 1–6 结论）：v1 全量（带展示位 PE）无增益；patch 系（v2/v3/patchcat/p8）在
    test 内容档最多打平、val 一致掉分或把图数通道的容量吃掉；`pool_cnt`（只加张数）和 `pool_big`
    （只加读出容量）都解释不了 v1_nopos 在 1v1/multi_same 上的增益。详见 `model/README.md`。
    """

    def __init__(self, cfg):
        super().__init__(cfg, use_cnt=True, use_pos=False, readout="dual")


class VisionPoolCnt(nn.Module):
    """`pool_cnt`（experimental）：父类 pool 分支（masked attention pooling 768→256）+ 张数通道，**没有**自注意力/位置编码。

    结构（与 `ctr_rm_v5.SeqBranch` 的 pool 段逐层同构，只在读出后多一步融合）：
      `MaskedAttentionPool(vision_dim → vision_out, hidden=128)` → 与 `cnt_emb(n_img)`(16) 拼接
      → `Linear(vision_out+16 → vision_out)` → LayerNorm；整行无图时输出可学习 `empty`。
    用途：把「只有张数通道」相对 pool 的增益单独隔离出来。
    """

    def __init__(self, cfg):
        super().__init__()
        self.vision_out = int(cfg.vision_out)
        self.max_n = _vision_max_n(cfg)
        self.cnt_emb = nn.Embedding(MAX_IMAGES + 1, 16)
        self.pool = MaskedAttentionPool(int(cfg.vision_dim), self.vision_out, hidden=128)
        self.empty = nn.Parameter(torch.zeros(self.vision_out))
        self.fuse = nn.Linear(self.vision_out + 16, self.vision_out)
        self.ln = nn.LayerNorm(self.vision_out)

    def forward(self, b):
        """b: unit_batch → `(B, cfg.vision_out)`；`n_img (B,1)` 还原成 0..max_n 的整数。"""
        x, mask = b["vision"], b["vision_mask"].bool()
        n = torch.round(b["n_img"].squeeze(-1) * self.max_n).long()
        v = self.pool(x, mask)
        o = self.ln(self.fuse(torch.cat([v, self.cnt_emb(n.clamp(0, MAX_IMAGES))], dim=-1)))
        return torch.where(mask.any(dim=1)[:, None], o, self.empty.unsqueeze(0).expand_as(o))


class VisionPoolBig(nn.Module):
    """`pool_big`：容量对照——**与 pool 完全相同的 masked attention pooling**，读出后接 2 层 MLP。

    结构：
      `MaskedAttentionPool(vision_dim → vision_out, hidden=128)`（与父类 pool 段逐参数同构）
      → `Linear(256→512) → GELU → Linear(512→256)` → LayerNorm；整行无图时输出可学习 `empty`。
    目的：在**不加自注意力 / 位置编码 / 张数通道**的前提下，把视觉分支的可训参数拉到与 v1 相差 ≤5%
    （CLIP-768：vision 559,105，总参数 3,166,614 = v1 的 96.7%），用来判断 v1 在 1v1 档上的增益
    有多少只是「读出后容量变大」而非结构本身。

    `hidden` 可配（默认 512）；`hidden=0` 时退化成「pool + 单层 Linear(256→256) + LN」。
    """

    def __init__(self, cfg, hidden=512):
        super().__init__()
        self.vision_out = int(cfg.vision_out)
        self.pool = MaskedAttentionPool(int(cfg.vision_dim), self.vision_out, hidden=128)
        self.empty = nn.Parameter(torch.zeros(self.vision_out))
        hidden = int(hidden)
        if hidden > 0:
            self.mlp = nn.Sequential(nn.Linear(self.vision_out, hidden), nn.GELU(),
                                     nn.Linear(hidden, self.vision_out))
        else:
            self.mlp = nn.Sequential(nn.Linear(self.vision_out, self.vision_out))
        self.ln = nn.LayerNorm(self.vision_out)

    def forward(self, b):
        """b: unit_batch → `(B, cfg.vision_out)`。"""
        x, mask = b["vision"], b["vision_mask"].bool()
        o = self.ln(self.mlp(self.pool(x, mask)))
        return torch.where(mask.any(dim=1)[:, None], o, self.empty.unsqueeze(0).expand_as(o))


class VisionV2(nn.Module):
    """V2：纯 patch（无 cross-attn）——前 P 图 16 patch 用 2 个 query 池化，其余图只用 global。

    P = `cfg.patch_nimg`（默认 4，老限制；显式设 8 时 8×16=128 token 全部参与，用于 patch 覆盖扩展实验）。

    输入：`vision (B,8,d)`、`vision_mask (B,8)`、`vision_patch (B,8,16,d)`、`vision_patch_mask (B,8)`。
    输出：`(B, cfg.vision_out)`。

    细节：
      - patch 与 global **共用**同一个 `Linear(d→192)`（`w_v`），省掉一份大投影；
      - patch 加因子化 2D PE `P_row[r]+P_col[c]`（4×192 + 4×192）；
      - 每图 2 个可学习 query（主体 / 文字区）对 16 个 patch 做 masked attention pooling，
        拼成 384-d；无 patch 的图（第 5–8 张或特征缺失）用可学习 `e_nopatch` 顶替；
      - 与 global(192) 拼 576-d → `Linear(576→192)` → LN → 与 V1 **同一个** `VisionSequenceEncoder`。
    """

    def __init__(self, cfg):
        super().__init__()
        self.w_v = nn.Linear(cfg.vision_dim, D2)
        self.in_drop = nn.Dropout(float(cfg.vision_dropout))
        # patch 特征未归一化（fp16 原始块向量）：先过 LayerNorm 统一尺度；全零 padding 块 LN 后仍为 0（beta 零初始化）
        self.patch_ln = nn.LayerNorm(int(cfg.vision_dim))
        # 每样本用多少张图的 patch：默认 4（老限制）；patch_nimg=8 时前 8 张图都参与
        self.patch_images = int(getattr(cfg, "patch_nimg", PATCH_IMAGES) or PATCH_IMAGES)
        if not (1 <= self.patch_images <= MAX_IMAGES):
            raise ValueError(f"patch_nimg 必须在 1..{MAX_IMAGES}，收到 {self.patch_images}")
        self.max_n = _vision_max_n(cfg)          # n_img 的分母（与数据侧 --max-n 一致；旧 ckpt 回退 8）
        self.p_row = nn.Parameter(torch.zeros(PATCH_GRID, D2))
        self.p_col = nn.Parameter(torch.zeros(PATCH_GRID, D2))
        # patch 行/列索引（16 个块 → 4×4）；非持久 buffer，不进 ckpt
        self.register_buffer("row_idx", torch.tensor([j // PATCH_GRID for j in range(N_PATCH)]), persistent=False)
        self.register_buffer("col_idx", torch.tensor([j % PATCH_GRID for j in range(N_PATCH)]), persistent=False)
        self.q = nn.Parameter(torch.randn(2, D2) * 0.02)
        self.v_proj = nn.Linear(D2, D2)
        self.e_nopatch = nn.Parameter(torch.zeros(2 * D2))
        self.mix = nn.Linear(2 * D2 + D2, D2)
        self.ln_mix = nn.LayerNorm(D2)
        self.seq = VisionSequenceEncoder(D2, cfg.vision_out, d_model=D2,
                                         vision_dropout=cfg.vision_dropout, attn_dropout=cfg.attn_dropout,
                                         drop_path=cfg.drop_path)
        self.patch_dropout = float(cfg.patch_dropout)

    def forward(self, b):
        """b: unit_batch（v2 键见模块 docstring）→ `(B, cfg.vision_out)`。"""
        xg, vmask = b["vision"], b["vision_mask"].bool()                            # (B,8,d) / (B,8)
        xp, pmask = b["vision_patch"], b["vision_patch_mask"].bool()                # (B,8,16,d) / (B,8)
        B = xg.shape[0]
        dev = xg.device
        g = self.w_v(self.in_drop(xg))                                              # (B,8,192)
        xp = self.patch_ln(xp.float())                                              # patch 未归一化 → 固定 LN；padding 全 0 仍是 0
        p = self.w_v(self.in_drop(xp))                                              # (B,8,16,192)
        p = (p + self.p_row[self.row_idx][None, None, :, :]
             + self.p_col[self.col_idx][None, None, :, :])                       # 因子化 2D PE，逐 patch 查行/列
        # patch dropout：只丢 patch，global 永不丢（不可挪：否则「第 5–8 图只用 global」的语义会被破坏）
        # patch mask 是图级 (B,8)：先与 pooled mask 合并，再展开到 16 个 patch 位置
        pm = (pmask & vmask)[:, :, None].expand(B, MAX_IMAGES, N_PATCH)
        if self.training and self.patch_dropout > 0:
            keep = torch.rand(B, MAX_IMAGES, N_PATCH, device=dev) >= self.patch_dropout
            pm = pm & keep
        P = self.patch_images                                                       # 默认 4；patch_nimg=8 时吃满 8 张
        p4, m4 = p[:, :P], pm[:, :P]                                                # (B,P,16,192) / (B,P,16)
        logits = torch.einsum("bipd,kd->bipk", p4, self.q) / math.sqrt(D2)
        logits = logits.masked_fill(~m4[..., None], float("-inf"))
        anyp = m4.any(dim=-1, keepdim=True).unsqueeze(-1)                           # (B,P,1,1) 对齐 (B,P,16,2)
        logits = torch.where(anyp, logits, torch.zeros_like(logits))
        w = torch.softmax(logits, dim=-1)
        w = torch.where(m4[..., None], w, torch.zeros_like(w))
        feat4 = torch.einsum("bipk,bipd->bikd", w, self.v_proj(p4)).reshape(B, P, 2 * D2)
        feat = torch.zeros(B, MAX_IMAGES, 2 * D2, device=dev, dtype=feat4.dtype)
        feat[:, :P] = feat4
        has = torch.zeros(B, MAX_IMAGES, dtype=torch.bool, device=dev)
        has[:, :P] = m4.any(dim=-1)
        feat = torch.where(has[..., None], feat, self.e_nopatch.unsqueeze(0).expand_as(feat))
        z = self.ln_mix(self.mix(torch.cat([feat, g], dim=-1)))                     # (B,8,192)
        n = torch.round(b["n_img"].squeeze(-1) * self.max_n).long()
        return self.seq(z, vmask, n)


class VisionPatchCat(nn.Module):
    """`patchcat`：最便宜的 patch 对照——每图 `[pooled(L2) ; mean(patch)(LN)]` 拼 2d 维 → Linear → pool。

    目的：不引入 V2/V3 的 query / cross-attn 结构，只回答「16 个 patch 块里有没有 pooled 之外的信息」。
    结构：
      - pooled：对每槽 `vision (B,8,d)` 做 L2 归一化（SigLIP pooled 本身就是近似单位范数，这里显式对齐）；
      - patch：对每槽 16 个 patch 做 masked 均值（无 patch 的槽 → 0），再过一个固定 `LayerNorm(d)`
        （patch 特征未归一化；LN 后无效槽再乘 0，保证「无 patch」是确定性的零向量而不是 LN 的 beta）；
      - concat 成 `(B,8,2d)` → `Linear(2d→d)` → LayerNorm → 与 pool 分支相同的
        `MaskedAttentionPool(d→vision_out, hidden=128)` → LayerNorm；整行无图时输出可学习 `empty`。
    不含张数通道（与 pool 结构一致，便于把增益归到 patch 信息本身）。
    """

    def __init__(self, cfg):
        super().__init__()
        d = int(cfg.vision_dim)
        self.vision_out = int(cfg.vision_out)
        self.patch_images = int(getattr(cfg, "patch_nimg", PATCH_IMAGES) or PATCH_IMAGES)
        self.patch_ln = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(float(cfg.vision_dropout))
        self.proj = nn.Linear(2 * d, d)
        self.ln_proj = nn.LayerNorm(d)
        self.pool = MaskedAttentionPool(d, self.vision_out, hidden=128)
        self.empty = nn.Parameter(torch.zeros(self.vision_out))

    def forward(self, b):
        """b: unit_batch（含 `vision` / `vision_mask` / `vision_patch` / `vision_patch_mask`）→ `(B, vision_out)`。"""
        x, mask = b["vision"], b["vision_mask"].bool()                              # (B,8,d) / (B,8)
        xp, pmask = b["vision_patch"], b["vision_patch_mask"].bool()                # (B,8,16,d) / (B,8)
        pv = pmask & mask                                                           # (B,8)：图级 mask，16 块同真同假
        if self.patch_images < MAX_IMAGES:                                          # patch_nimg=4（默认）时只认前 4 图
            pv = pv.clone()
            pv[:, self.patch_images:] = False
        mean_p = (xp.float() * pv[:, :, None, None].to(x.dtype)).sum(dim=2) / float(N_PATCH)   # (B,8,d)
        mean_p = self.patch_ln(mean_p) * pv[..., None].to(mean_p.dtype)             # 无 patch 槽严格置 0
        pooled = F.normalize(x.float(), dim=-1)                                     # 每槽 L2
        z = self.ln_proj(self.proj(self.in_drop(torch.cat([pooled, mean_p], dim=-1))))
        o = self.pool(z, mask)
        return torch.where(mask.any(dim=1)[:, None], o, self.empty.unsqueeze(0).expand_as(o))


class _SwiGLU(nn.Module):
    """瓶颈 SwiGLU：`d → h`（w1 / w3 两路）→ SiLU 门控 → `h → d`。代替 4× FFN，控参数。"""

    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(int(d), int(h))
        self.w3 = nn.Linear(int(d), int(h))
        self.w2 = nn.Linear(int(h), int(d))

    def forward(self, x):
        """x: `(..., d)` → `(..., d)`。"""
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class VisionV3(nn.Module):
    """V3（owner 方案）：多图 patch 序列 + 5 个语义 query 的 1 层零初始化门控 cross-attention。

    视觉 key/value 序列（`L_v ≤ 72`，顺序不可乱）：
      前 4 张图每图 `[1 global, 16 patch]`（17 token/图）→ 68；
      第 5–8 张图每图 `1 global` → 4；合计 72。padding 图对应 token 全部 `mask=False`。

    位置编码（四项相加，全部可学）：
      `P_img[8,192]`（图序）+ `E_role[2,192]`（封面/内页）+ patch 的 `P_row+P_col` + `E_tok[2,192]`（global/patch）。

    5 个 query（`E_q[5,192]` 区分类型，顺序固定）：
      0 `q_title`：title 句子向量 `Linear(cfg.title_dim→192)`；
      1 `q_plan` ：plan 池化向量（`sent_out` 或 `tok_out`，128）→192；`img` 臂没有 plan 分支 → 自动 mask；
      2 `q_id`   ：id/struct 分支输出（`cfg.emb_dim`）→192；
      3 `q_cover`、4 `q_flow`：可学习任务 query。
    某 query 在输入里不存在（img 臂的 plan、无 B 路径的 title）时也置 `q_valid=False`，
    读出时按有效 query 做 attention pool；`q_cover/q_flow` 恒有效，保证没有文本时视觉侧不退化。

    Cross-attn：
      - pre-LN、4 头、每头 48；attention logits 加 `b_slot[5,8]`（初值：封面列 +0.5，其后按位递减到 0）；
      - Flamingo 式零初始化门控 `tanh(alpha_attn)` / `tanh(alpha_ffn)` + `DropPath`；
      - 1× 瓶颈 SwiGLU（192→128→192）替代重型 FFN。

    读出：5 个 query 按有效 mask 做 attention pool → 192；全局残差
    `[封面 global, 其余图 masked 均值]` 各投 64 维 → 128 → 64；拼 `Linear(256→256)` → LN。
    整行无图 → 可学习 `empty`。

    外部依赖（id/title/plan 投影与原分支共享参数）：通过 `bind_ext(...)` 注入父模型的
    `id_emb/struct_proj/title_proj/plan_sent/plan_tok/embed_tokens` 引用。这些引用放在**普通 dict**
    里（不是 `nn.Module` 属性），因此不会被重复注册进 `state_dict`，参数量也不重复计算。
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ext = {}
        self.w_v = nn.Linear(cfg.vision_dim, D2)
        self.in_drop = nn.Dropout(float(cfg.vision_dropout))
        # patch 未归一化 → 固定 LayerNorm（全零 padding token 仍是 0）；global 保持原样
        self.patch_ln = nn.LayerNorm(int(cfg.vision_dim))
        self.p_img = nn.Parameter(torch.zeros(MAX_IMAGES, D2))
        self.e_role = nn.Parameter(torch.zeros(2, D2))
        self.p_row = nn.Parameter(torch.zeros(PATCH_GRID, D2))
        self.p_col = nn.Parameter(torch.zeros(PATCH_GRID, D2))
        self.e_tok = nn.Parameter(torch.zeros(2, D2))
        self.e_q = nn.Parameter(torch.zeros(5, D2))
        self.q_task = nn.Parameter(torch.randn(2, D2) * 0.02)
        # query 投影：只建当前输入臂真的会有的来源（img 臂没有 plan → 不建 q_plan，省参数）
        self.q_title = nn.Linear(int(cfg.title_dim), D2) if cfg.use_title else None
        self.plan_pool_dim = (int(cfg.sent_out) if (cfg.use_plan and cfg.use_sent)
                              else (int(cfg.tok_out) if (cfg.use_plan and cfg.use_tokens) else None))
        self.q_plan = nn.Linear(self.plan_pool_dim, D2) if self.plan_pool_dim else None
        self.q_id = nn.Linear(int(cfg.emb_dim), D2)
        # cross-attn（手写 masked softmax，避免全 mask 行在部分 torch 版本上出 NaN）
        self.ln_q = nn.LayerNorm(D2)
        self.ln_kv = nn.LayerNorm(D2)
        self.q_proj = nn.Linear(D2, D2)
        self.k_proj = nn.Linear(D2, D2)
        self.v_proj = nn.Linear(D2, D2)
        self.o_proj = nn.Linear(D2, D2)
        self.attn_drop = nn.Dropout(float(cfg.attn_dropout))
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_ffn = nn.Parameter(torch.zeros(1))
        self.res_dp = DropPath(float(cfg.drop_path))
        self.ln_ffn = nn.LayerNorm(D2)
        self.ffn = _SwiGLU(D2, D2 // 2)
        # b_slot 初值：封面列 +0.5，其后按位递减到 0（5×8，仅 40 个标量）
        b0 = 0.5 * (MAX_IMAGES - 1 - torch.arange(MAX_IMAGES, dtype=torch.float32)) / (MAX_IMAGES - 1)
        self.b_slot = nn.Parameter(b0.unsqueeze(0).repeat(5, 1))
        self.readout_r = nn.Parameter(torch.randn(D2) * 0.02)
        # 全局残差：raw global d→64（两路共用）→ concat 128 → 64
        self.w_s1 = nn.Linear(cfg.vision_dim, 64)
        self.w_s2 = nn.Linear(128, 64)
        self.w_out = nn.Linear(D2 + 64, cfg.vision_out)
        self.ln_out = nn.LayerNorm(int(cfg.vision_out))
        self.empty = nn.Parameter(torch.zeros(int(cfg.vision_out)))
        # token 布局索引（非持久 buffer：不进 ckpt，但跟随 .to(dev)）
        img_idx, tok_type, row_idx, col_idx = [], [], [], []
        for i in range(PATCH_IMAGES):
            img_idx.append(i); tok_type.append(0); row_idx.append(0); col_idx.append(0)      # global
            for j in range(N_PATCH):
                img_idx.append(i); tok_type.append(1); row_idx.append(j // PATCH_GRID); col_idx.append(j % PATCH_GRID)
        for i in range(PATCH_IMAGES, MAX_IMAGES):
            img_idx.append(i); tok_type.append(0); row_idx.append(0); col_idx.append(0)
        for name, buf in (("img_idx", img_idx), ("tok_type", tok_type), ("row_idx", row_idx), ("col_idx", col_idx)):
            self.register_buffer(name, torch.tensor(buf, dtype=torch.long), persistent=False)
        self.n_tok = len(img_idx)

    def bind_ext(self, model):
        """注入父模型的分支引用（id/title/plan）。**不要**改成 `self.xxx = Module`，否则参数会被注册两遍。"""
        self.ext = {"id_emb": model.id_emb, "struct_proj": model.struct_proj, "num_in": model.num_in,
                    "title_proj": model.title_proj, "plan_sent": model.plan_sent, "plan_tok": model.plan_tok,
                    "embed_tokens": model.embed_tokens, "id_fields": tuple(model.id_fields)}
        return self

    def _queries(self, b):
        """构造 `(Q (B,5,192), q_valid (B,5) bool)`。缺失来源置零并 mark invalid。"""
        dev = b["vision"].device
        B = b["vision"].shape[0]
        Q = torch.zeros(B, 5, D2, device=dev)
        valid = torch.zeros(B, 5, dtype=torch.bool, device=dev)
        if self.q_title is not None and "title" in b:
            Q[:, 0] = self.q_title(b["title"].float())
            valid[:, 0] = True
        if self.q_plan is not None:
            if self.ext.get("plan_sent") is not None and "plan_sent" in b:
                pv = self.ext["plan_sent"](b["plan_sent"], b["plan_sent_mask"].bool())
            elif self.ext.get("plan_tok") is not None and "plan_tok" in b:
                pv = self.ext["plan_tok"](self.ext["embed_tokens"](b["plan_tok"], b["plan_tok_mask"].bool()),
                                          b["plan_tok_mask"].bool())
            else:
                pv = None
            if pv is not None:
                Q[:, 1] = self.q_plan(pv)
                valid[:, 1] = True
        # q_id：struct 分支向量（与 score_units 的 struct 计算完全同一套参数，不复制模块）
        ids = torch.cat([self.ext["id_emb"][f](b["ids"][:, j]) for j, f in enumerate(self.ext["id_fields"])], dim=-1)
        if self.ext["num_in"]:
            ids = torch.cat([ids, b["n_img"].float()], dim=-1)
        struct = torch.relu(self.ext["struct_proj"](ids))
        Q[:, 2] = self.q_id(struct)
        valid[:, 2] = True
        Q[:, 3:5] = self.q_task.unsqueeze(0)
        valid[:, 3:5] = True
        # Query modality dropout：训练时按样本随机丢 q_id / q_plan（防模型偷懒全靠 ID 记忆）
        p = float(getattr(self.cfg, "query_dropout", 0.0))
        if self.training and p > 0:
            drop = torch.rand(B, device=dev) < p
            valid[:, 1] = valid[:, 1] & ~drop
            valid[:, 2] = valid[:, 2] & ~drop
            Q = torch.where(valid[..., None], Q, torch.zeros_like(Q))
        return Q + self.e_q.unsqueeze(0), valid

    def _cross_attn(self, Q, V, kv_mask):
        """Q: `(B,5,192)`，V: `(B,L,192)`，kv_mask: `(B,L)` bool → `(B,5,192)`。"""
        B, Nq, D = Q.shape
        dh = D // N_HEADS
        q = self.q_proj(self.ln_q(Q)).view(B, Nq, N_HEADS, dh).transpose(1, 2)          # (B,H,5,dh)
        kv = self.ln_kv(V)
        k = self.k_proj(kv).view(B, -1, N_HEADS, dh).transpose(1, 2)                    # (B,H,L,dh)
        v = self.v_proj(kv).view(B, -1, N_HEADS, dh).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh)                   # (B,H,5,L)
        # b_slot[q, image_of_token]：加在 attention 打分上（不是特征上），显式表达封面/位次先验
        logits = logits + self.b_slot[:, self.img_idx].unsqueeze(0).unsqueeze(0)        # (1,1,5,L)
        logits = logits.masked_fill(~kv_mask[:, None, None, :], float("-inf"))
        anyk = kv_mask.any(dim=1)[:, None, None, None]
        # 不可挪：整行无图时先用 0 打分，避免 softmax(-inf) 的 NaN 反向
        logits = torch.where(anyk, logits, torch.zeros_like(logits))
        w = torch.softmax(logits, dim=-1)
        w = torch.where(kv_mask[:, None, None, :], w, torch.zeros_like(w))
        w = self.attn_drop(w)
        o = torch.matmul(w, v).transpose(1, 2).reshape(B, Nq, D)                        # (B,5,192)
        return self.o_proj(o)

    def forward(self, b):
        """b: unit_batch（v3 键见模块 docstring）→ `(B, cfg.vision_out)`。"""
        xg, vmask = b["vision"], b["vision_mask"].bool()                                # (B,8,d) / (B,8)
        xp, pmask = b["vision_patch"], b["vision_patch_mask"].bool()                    # (B,8,16,d) / (B,8)
        B = xg.shape[0]
        dev = xg.device
        g = self.w_v(self.in_drop(xg))                                                  # (B,8,192)
        p = self.w_v(self.in_drop(self.patch_ln(xp.float())))                           # (B,8,16,192)
        # 注意：patch 的 2D PE 在下面的 `pos` 里按 token 统一加一次，这里不能再加（会重复）
        # 只取前 4 图的 17 token/图 + 第 5–8 图的 global → 定长 72
        first = torch.cat([g[:, :PATCH_IMAGES].unsqueeze(2), p[:, :PATCH_IMAGES]], dim=2).reshape(B, PATCH_IMAGES * (1 + N_PATCH), D2)
        V = torch.cat([first, g[:, PATCH_IMAGES:]], dim=1)                              # (B,72,192)
        # 图级 patch mask 与 pooled mask 合并（5–8 槽本来就 False，这里再兜一次底）
        pm = pmask & vmask
        first_m = torch.cat([vmask[:, :PATCH_IMAGES].unsqueeze(2),
                             pm[:, :PATCH_IMAGES, None].expand(B, PATCH_IMAGES, N_PATCH)], dim=2).reshape(B, PATCH_IMAGES * (1 + N_PATCH))
        kv_mask = torch.cat([first_m, vmask[:, PATCH_IMAGES:]], dim=1)                  # (B,72)
        pos = (self.p_img[self.img_idx] + self.e_role[(self.img_idx > 0).long()] + self.e_tok[self.tok_type])
        # patch token 才加 2D 空间 PE；cond 要升一维，否则 (L,) 会按尾部维与 (L,192) 错位广播
        pos = pos + torch.where((self.tok_type == 1).unsqueeze(-1),
                                self.p_row[self.row_idx] + self.p_col[self.col_idx],
                                torch.zeros(1, D2, device=dev, dtype=pos.dtype))
        V = V + pos.unsqueeze(0)
        Q, q_valid = self._queries(b)
        V = V.masked_fill(~kv_mask[..., None], 0.0)                                     # padding token 清零（数值稳定）
        Q = Q + torch.tanh(self.alpha_attn) * self.res_dp(self._cross_attn(Q, V, kv_mask))
        Q = Q + torch.tanh(self.alpha_ffn) * self.res_dp(self.ffn(self.ln_ffn(Q)))
        # 5 query attention pool（只用有效 query；q_cover/q_flow 恒有效，所以不会全空）
        s = torch.matmul(Q, self.readout_r) / math.sqrt(D2)                             # (B,5)
        s = s.masked_fill(~q_valid, float("-inf"))
        anyq = q_valid.any(dim=1, keepdim=True)
        s = torch.where(anyq, s, torch.zeros_like(s))
        w = torch.softmax(s, dim=1)
        w = torch.where(q_valid, w, torch.zeros_like(w))
        qpool = (w.unsqueeze(-1) * Q).sum(1)                                            # (B,192)
        # 全局残差：封面 global + 其余图 masked 均值（原图数只有 1 张时 mean 为 0）
        valid_img = vmask.any(dim=1)
        gc = torch.where(valid_img[:, None], xg[:, 0], torch.zeros_like(xg[:, 0]))
        den = vmask[:, 1:].sum(dim=1, keepdim=True).clamp_min(1).to(xg.dtype)
        gr = (xg[:, 1:] * vmask[:, 1:, None].to(xg.dtype)).sum(dim=1) / den
        short = self.w_s2(torch.cat([self.w_s1(gc), self.w_s1(gr)], dim=-1))            # (B,64)
        out = self.ln_out(self.w_out(torch.cat([qpool, short], dim=-1)))
        return torch.where(valid_img[:, None], out, self.empty.unsqueeze(0).expand_as(out))


def build_vision(cfg, vision_mode):
    """按 `vision_mode` 构造视觉变体模块（`pool` 返回 None，由父类 `self.vision` 负责）。

    cfg=`ImgV5Config`（或至少带 vision_dim/vision_out/title_dim/emb_dim/use_* 与正则项的 dict）；
    vision_mode ∈ {pool, pool_cnt, pool_big, v1, v1_nocnt, v1_nopos, v1_flat, v2, v3, patchcat}。
    返回 `nn.Module`，其 forward(b)→`(B, cfg.vision_out)`。

    `dual` 是**定案结构**（正式名，见 `VisionDual`）；`v1_nopos` 保留为等价别名（旧 ckpt / 旧配置逐位可复原）。
    其余模式（pool/pool_cnt/pool_big/v1/v1_nocnt/v1_flat/v2/v3/patchcat）只作为 experimental 对照保留。
    """
    mode = str(vision_mode).strip().lower()
    if mode == "pool":
        return None
    if mode == "pool_cnt":
        return VisionPoolCnt(cfg)
    if mode == "pool_big":
        return VisionPoolBig(cfg)
    if mode == "patchcat":
        return VisionPatchCat(cfg)
    if mode == "v1":
        return VisionV1(cfg)
    if mode == "v1_nocnt":
        return VisionV1(cfg, use_cnt=False)
    if mode in ("dual", "v1_nopos"):
        # dual = 正式定案结构；v1_nopos = 实验期旧名，同一模块、同一 state_dict（旧 ckpt 可直接加载）
        return VisionDual(cfg)
    if mode == "v1_flat":
        return VisionV1(cfg, readout="flat")
    if mode == "v2":
        return VisionV2(cfg)
    if mode == "v3":
        # V3 的 72-token 布局写死「前 4 图带 patch」；patch_nimg=8 请用 v2 / patchcat
        if int(getattr(cfg, "patch_nimg", PATCH_IMAGES) or PATCH_IMAGES) != PATCH_IMAGES:
            raise ValueError(f"v3 只支持 patch_nimg={PATCH_IMAGES}（72-token 布局固定），"
                             f"收到 {getattr(cfg, 'patch_nimg', None)!r}；请改用 v2 / patchcat")
        return VisionV3(cfg)
    raise ValueError("vision_mode 只能是 dual（定案）/ pool / pool_cnt / pool_big / v1 / v1_nocnt / v1_nopos / "
                     f"v1_flat / v2 / v3 / patchcat（其余为 experimental），收到 {vision_mode!r}")


class CTRRewardModelV5Img(CTRRewardModelV5):
    """v5 的图像侧变体：其余分支与 v5 完全一致，只替换视觉分支。

    构造参数：cfg=`ImgV5Config` / dict，tok_table=路径 A 的冻结 Qwen 表（与父类同），
    vision_mode ∈ {dual（定案，别名 v1_nopos）, pool, pool_cnt, pool_big, v1, v1_nocnt, v1_flat, v2, v3, patchcat}。`pool` 时本类与父类**参数集合与初始化逐位一致**（同 seed；
    多出来的只有 Python 属性 `vision_mode` / `vision_x=None`，不消耗 RNG，也不进 state_dict）。

    输出：`score_units(b) → (B,)`；`forward(ba,bb) → (score_a,score_b)`（继承父类）。
    """

    def __init__(self, cfg, tok_table=None, vision_mode="pool"):
        # 三个融合结构开关只在父类（拼接全是分支向量）里有意义：本类的视觉分支是 `vision_x`，
        # `plan_xattn` 会直接形状错、`gate` / `modality_dropout` 会静默失效（score_units 不经过 apply_fusion），
        # 所以在这里显式拒绝，绝不让它安静地跑出一份看起来正常的结果。
        _fusion = {k: (cfg.get(k) if isinstance(cfg, dict) else getattr(cfg, k, None))
                   for k in ("modality_dropout", "plan_xattn", "gate")}
        if float(_fusion["modality_dropout"] or 0.0) > 0.0 or _fusion["plan_xattn"] or _fusion["gate"]:
            raise NotImplementedError(
                "modality_dropout / plan_xattn / gate 三个融合结构开关只在父类 CTRRewardModelV5 支持；"
                f"CTRRewardModelV5Img 的视觉分支走 vision_x，不认识这些开关（收到 {_fusion}）")
        # 统一升级成 ImgV5Config：传 V5Config 实例时也要补上变体/正则字段（否则 build_vision 取不到）
        if not isinstance(cfg, ImgV5Config):
            cfg = ImgV5Config.from_dict(cfg.to_dict() if hasattr(cfg, "to_dict") else cfg)
        # 父类只认主线的视觉读出（pool / dual）；img 侧的变体名（v1 / v2 / ...）不能传进去。
        # 这里固定用 pool 让父类按旧行为建 SeqBranch（RNG 顺序 / state_dict 与改动前逐位一致），
        # 真正的变体在下面由 build_vision 建到 vision_x；self.cfg 再恢复成带变体字段的配置。
        super().__init__(replace(cfg, vision_mode="pool"), tok_table=tok_table)
        self.cfg = cfg
        self.vision_mode = str(vision_mode).strip().lower()
        self.vision_x = None
        if self.vision_mode != "pool" and self.vision is not None:
            # 去掉父类视觉分支（参数一起删掉），换成变体；输出宽度仍是 cfg.vision_out，fused_dim 不变
            del self.vision
            self.vision = None
            self.vision_x = build_vision(cfg, self.vision_mode)
            if hasattr(self.vision_x, "bind_ext"):
                self.vision_x.bind_ext(self)

    def branch_params(self):
        """{分支名: 参数量}：父类同名接口 + 变体视觉分支 `vision_x`。"""
        out = super().branch_params()
        if self.vision_x is not None:
            out["vision_x"] = int(sum(p.numel() for p in self.vision_x.parameters()))
        return out

    def vision_params(self):
        """只算视觉分支的可训参数（pool 模式 = 父类 SeqBranch，变体 = vision_x）。"""
        m = self.vision_x if self.vision_x is not None else self.vision
        return int(sum(p.numel() for p in m.parameters())) if m is not None else 0

    def score_units(self, b):
        """与父类逐行相同的拼接顺序；只有视觉那一行换成 `self.vision_x(b)`（其余分支不复制）。

        `vision_mode=="pool"`（或该臂没有视觉分支）时直接返回 `super().score_units(b)`，保证逐位一致。
        """
        if self.vision_mode == "pool" or self.vision_x is None:
            return super().score_units(b)
        parts = []
        ids = torch.cat([self.id_emb[f](b["ids"][:, j]) for j, f in enumerate(self.id_fields)], dim=-1)
        if self.num_in:
            ids = torch.cat([ids, self._get(b, "n_img")], dim=-1)
        parts.append(torch.relu(self.struct_proj(ids)))
        if self.vision is not None:
            parts.append(self.vision(self._get(b, "vision"), self._get(b, "vision_mask")))
        parts.append(self.vision_x(b))
        if self.title_proj is not None:
            parts.append(torch.relu(self.title_proj(self._get(b, "title"))))
        if self.plan_sent is not None:
            parts.append(self.plan_sent(self._get(b, "plan_sent"), self._get(b, "plan_sent_mask")))
        if self.ocr_sent is not None:
            parts.append(self.ocr_sent(self._get(b, "ocr_sent"), self._get(b, "ocr_sent_mask")))
        if self.plan_tok is not None:
            m = self._get(b, "plan_tok_mask")
            parts.append(self.plan_tok(self.embed_tokens(self._get(b, "plan_tok"), m), m))
        if self.ocr_tok is not None:
            m = self._get(b, "ocr_tok_mask")
            parts.append(self.ocr_tok(self.embed_tokens(self._get(b, "ocr_tok"), m), m))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


def save_ckpt_img(path, model, **extra):
    """轻量 ckpt：父类格式 + `model_class=CTRRewardModelV5Img` + `vision_mode`；config 含变体字段。

    注意不能复用 `ctr_rm_v5.save_ckpt` 再改 dict——它先落盘再返回，改返回值不会改文件。
    """
    ck = {"model_class": "CTRRewardModelV5Img",
          "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
          "config": model.cfg.to_dict(),
          "vision_mode": getattr(model, "vision_mode", "pool")}
    ck.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    return ck


def load_ckpt_img(path, tok_table=None, device="cpu"):
    """`ckpt.pt` → (eval 模式 `CTRRewardModelV5Img`, ckpt dict)。路径 A 缺 tok_table 时按 config 从本地重读。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ImgV5Config.from_dict(ck["config"])
    if cfg.use_tokens and (cfg.use_plan or cfg.use_ocr) and not cfg.tok_scratch and tok_table is None:
        from code.reward.ctr.data.dataset_v5 import load_qwen_embed
        tok_table, _ = load_qwen_embed((cfg.tok_source or {}).get("model_dir"))
    model = CTRRewardModelV5Img(cfg, tok_table=tok_table, vision_mode=ck.get("vision_mode") or cfg.vision_mode)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


__all__ = [
    "ImgV5Config",
    "CTRRewardModelV5Img",
    "VisionDual",
    "VisionV1",
    "VisionPoolCnt",
    "VisionPoolBig",
    "VisionV2",
    "VisionV3",
    "VisionPatchCat",
    "VisionSequenceEncoder",
    "MaskedScorePool",
    "DropPath",
    "build_vision",
    "save_ckpt_img",
    "load_ckpt_img",
]