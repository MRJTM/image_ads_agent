#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 的图文融合结构（为 `ctr_rm_v5.CTRRewardModelV5` 提供三个默认关闭的开关）。

核心作用：
  both 臂（图像 + plan）当前是 **concat 融合**：各分支池化成一个向量后按固定顺序拼接，交给三层 MLP。
  纯 plan 臂的 placebo 实验显示 plan 内容本身值 +4.4pp，但在 both 臂里只值 ≤0.7pp；两种解释没分过：
  (i) 视觉把内容抢走；(ii) concat 太弱、用不上 plan。本文件提供三个结构开关去区分：

    `plan_xattn`       `PlanVisionCrossAttn`：plan 句子向量作 query，8 个图 token 作 key/value 的
                       1 层 4 头 pre-LN cross-attention，把「plan 向视觉取证」的交互显式建模；
    `gate`             `BranchGates`：concat 之前给每个分支向量乘一个可学**标量**门，让模型自己决定
                       各分支的有效容量（plan 用不上时可以把门关到 0）；
    `modality_dropout` `modality_drop_keep`：训练期按样本丢掉 plan 或 vision 之一的整块表示
                       （两个不会同时丢）。概率契约：**每个模态各自的丢弃概率 = p**，
                       即 P(丢 vision) = P(丢 plan) = p、P(两个都留) = 1 - 2p，因此 p ∈ [0, 0.5]。
                       目的：逼单权重同时服务 both / plan-only / img-only。

输入 / 输出（`PlanVisionCrossAttn`）：
  - `plan (B, N, plan_dim)` float32 + `plan_mask (B, N)` bool：plan 句子级向量（N ≤ 8 个 chunk 槽位）；
  - `tokens (B, M, vision_out)` float32 + `tokens_mask (B, M)` bool：视觉编码器内部的图 token
    （M = 8 个展示位；由 `ctr_rm_v5_img.VisionV1.encode` 给出，与视觉分支共用同一次前向）；
  - 输出 `(B, vision_out)` float32：与其它分支同宽，供 concat 融合。

与其他模块的关系：
  - 只被 `ctr_rm_v5.CTRRewardModelV5` 在 `cfg.plan_xattn` / `cfg.gate` / `cfg.modality_dropout > 0`
    时**懒导入**；三个开关全关时本文件不参与构造，模型不新增任何参数，默认路径与改动前逐位一致；
  - 视觉 token 来自 `ctr_rm_v5_img.VisionSequenceEncoder`（`dual` 读出），因此 `plan_xattn` 要求
    `vision_mode=dual` 且同时启用 vision / plan / 句子级文本（校验在 `V5Config.__post_init__`）；
  - 参数量由 `dataset_v5._n_plan_xattn` 纯算术复算（`structure_table` 用它打表，单测与真模型对账）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PlanVisionCrossAttn(nn.Module):
    """plan → 视觉的 1 层 cross-attention：plan 句子槽位当 query，图 token 当 key/value。

    结构（pre-LN，4 头，**无 FFN**，与视觉 `dual` 分支同一套写法）：
      1. `ln_q` + `q`：plan `(B, N, 512)` → 投影到 `d_model=256`；**同一份投影同时用作 query 与残差**
         （省掉一条重复的 plan→256 通路，参数量 -131k）；
      2. `ln_kv` + `kv`：图 token `(B, 8, 256)` → k / v `(B, H, 8, 256/H)`；
      3. attention logits = `q·kᵀ / sqrt(d_head) + rel_bias[i-j+7]`（可学 1D 相对位置偏置，
         `(2*8-1) × 4`，与 `VisionSequenceEncoder.rel_bias` 同形同写法；plan 槽位 i 与图展示位 j
         的差用 `clamp` 限幅到 `±(n_slot-1)`，plan chunk 数超过 8 时不会越界）；
      4. key 按 `tokens_mask` 屏蔽；**整行无图**时先把 logits 填 0 再 mask 清零（沿用
         `MaskedAttentionPool` 的填零技巧），保证前向/反向处处有限、不产生 NaN 梯度；
      5. `ln_res(q + attn_out)`，再对**有效 plan 槽位**做 mask 平均池化 → `(B, 256)`；
      6. 与 plan 的原始表示（有效槽位的 mask 平均，`(B, 512)`）拼接 → `Linear(768→256)` → `LayerNorm`。

    输出 `(B, cfg.vision_out)` float32，作为 concat 融合里单独的一路（紧跟 `plan_sent` 之后）。

    为什么这样设计：
      - query 与残差共用一次投影：cross-attn 相对「plan 自己的全局向量」的增量才是新信息，
        残差保证无图时退化成 plan 的线性表示，而不是随机向量；
      - 池化用 mask 平均而不是再学一个 attention pool：plan 只有 ≤8 个 chunk 槽位，已有的
        `plan_sent` 分支（AttentionPool→128）仍在 concat 里，这一路只需要「取证后的汇总」，
        不再多一组参数；
      - 最后接 `LayerNorm`：与 `VisionSequenceEncoder` 的 `w_out → ln_out` 读出对齐，避免
        `Linear(768→256)` 的输出尺度随 plan/图 token 范数漂移。
    """

    def __init__(self, cfg, n_heads=4):
        super().__init__()
        self.plan_dim = int(cfg.plan_dim)
        self.d_model = int(cfg.vision_out)
        self.n_slot = int(cfg.vision_max_n)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads:
            raise ValueError(f"plan_xattn：vision_out={self.d_model} 不能被 heads={self.n_heads} 整除")
        self.d_head = self.d_model // self.n_heads
        self.attn_drop = nn.Dropout(float(getattr(cfg, "attn_dropout", 0.10)))
        # query 侧（plan）：pre-LN + 投影；同一份投影兼作残差
        self.ln_q = nn.LayerNorm(self.plan_dim)
        self.q = nn.Linear(self.plan_dim, self.d_model)
        # key/value 侧（图 token）：pre-LN + 一份 qkv 里的 kv 投影
        self.ln_kv = nn.LayerNorm(self.d_model)
        self.kv = nn.Linear(self.d_model, 2 * self.d_model)
        self.out = nn.Linear(self.d_model, self.d_model)
        # 1D 相对位置偏置（plan 槽位 - 图展示位）：与视觉序列编码器同形
        self.rel_bias = nn.Parameter(torch.zeros(2 * self.n_slot - 1, self.n_heads))
        self.ln_res = nn.LayerNorm(self.d_model)
        # 取证结果 (256) ⊕ plan 原始表示 (512) → 256
        self.fuse = nn.Linear(self.d_model + self.plan_dim, self.d_model)
        self.ln_out = nn.LayerNorm(self.d_model)

    @staticmethod
    def _masked_mean(x, mask):
        """对有效槽位做平均：`x (B, L, D)`、`mask (B, L)` bool → `(B, D)`；全 False 行返回 0 向量（有限值）。"""
        w = mask.to(x.dtype).unsqueeze(-1)
        return (x * w).sum(1) / w.sum(1).clamp_min(1.0)

    def forward(self, plan, plan_mask, tokens, tokens_mask):
        """plan `(B,N,512)` + mask `(B,N)`，tokens `(B,8,256)` + mask `(B,8)` → `(B,256)`。"""
        B, N, _ = plan.shape
        M = tokens.shape[1]
        if N > 2 * self.n_slot - 1:
            # rel_bias 的索引靠 clamp 限幅，但 plan 槽位远多于图展示位时相对位置已无意义 → 直接报错暴露数据问题
            raise ValueError(f"plan_xattn：plan 槽位数 {N} 超过相对位置偏置覆盖范围 {2 * self.n_slot - 1}")
        plan_mask = plan_mask.bool()
        tokens_mask = tokens_mask.bool()

        q = self.q(self.ln_q(plan))                                                  # (B,N,D)
        kv = self.kv(self.ln_kv(tokens)).view(B, M, 2, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]                                                          # (B,H,M,dh)
        pos_q = torch.arange(N, device=plan.device)
        pos_k = torch.arange(M, device=plan.device)
        rel = (pos_q[:, None] - pos_k[None, :]).clamp(-(self.n_slot - 1), self.n_slot - 1) + (self.n_slot - 1)
        bias = self.rel_bias[rel].permute(2, 0, 1)                                   # (H,N,M)
        logits = torch.matmul(q.view(B, N, self.n_heads, self.d_head).permute(0, 2, 1, 3), k.transpose(-1, -2))
        logits = logits / math.sqrt(self.d_head) + bias
        logits = logits.masked_fill(~tokens_mask[:, None, None, :], float("-inf"))
        any_kv = tokens_mask.any(dim=1)[:, None, None, None]                         # (B,1,1,1)
        # 不可挪：整行无图时先填 0（softmax 得有限均匀权重），下面再 mask 清零 → 反向不产生 NaN
        logits = torch.where(any_kv, logits, torch.zeros_like(logits))
        w = torch.softmax(logits, dim=-1)
        w = torch.where(tokens_mask[:, None, None, :], w, torch.zeros_like(w))
        w = self.attn_drop(w)
        o = torch.matmul(w, v).transpose(1, 2).reshape(B, N, self.d_model)           # (B,N,D)
        h = self.ln_res(q + self.out(o))
        plan_pool = self._masked_mean(plan.float(), plan_mask)                       # (B,512)
        return self.ln_out(self.fuse(torch.cat([self._masked_mean(h, plan_mask), plan_pool], dim=-1)))


class BranchGates(nn.Module):
    """concat 融合前的**标量**门控：每个分支一个可学标量，`scale = 2·sigmoid(a)`，初始 `a=0` → 1.0。

    参数：`names` = 分支名序列（与 `CTRRewardModelV5` 里 parts 的顺序一致）。
    输入输出：`forward(name, x)` → 同形状的 `x * scale`；`scale(name)` → 标量（0..2）。

    为什么选标量门而不是逐元素门（每个分支 D 维）：
      - 分支向量已经是池化后的**全局**表示，逐元素门等价于给 MLP 首层再换一组可分维权重——MLP 自己
        就能学到这个自由度，指标上无法归因到「门控」；标量门只回答「这个分支整体该占多少权重」，
        正好对应本轮的问题（both 臂里 plan 到底有没有被用上）；
      - 参数量为每分支 1 个（both 臂共 7 个），在 n=2 seed 的方向筛查里不会引入额外容量混淆；
      - `2·sigmoid(0) = 1.0` 严格恒等，训练起点与无门控模型逐位相同，学到的差异就是门控本身。
    """

    def __init__(self, names):
        super().__init__()
        self.names = tuple(str(n) for n in names)
        if not self.names:
            raise ValueError("BranchGates 需要至少一个分支名")
        self.logit = nn.ParameterDict({n: nn.Parameter(torch.zeros(())) for n in self.names})

    def scale(self, name):
        """分支 `name` 的当前门控系数（标量张量，0..2）。"""
        if name not in self.logit:
            raise KeyError(f"BranchGates 没有分支 {name!r}；已有 {list(self.names)}")
        return 2.0 * torch.sigmoid(self.logit[name])

    def forward(self, name, x):
        """x: `(B, D)` 分支向量 → 同形状，按该分支门控系数缩放。"""
        return x * self.scale(name)


def modality_drop_keep(n, p, device, generator=None):
    """训练期模态 dropout 的 keep 掩码：每样本以 p 丢 vision、以 p 丢 plan，**两路互斥**（1-2p 全留）。

    参数：`n` = batch 大小；`p` = **每个模态各自**被丢的概率（0 ≤ p ≤ 0.5，保证 1-2p ≥ 0）；
          `device` / `generator` 透传给 `torch.rand`（单测用固定 generator 复现）。
    返回：`(keep_vision (n,1), keep_plan (n,1))` float32，取值 0 / 1。

    语义（每样本一个均匀数 `u`，三段划分）：
      - `u < p`        → 丢 vision（keep_vision=0, keep_plan=1）；
      - `p ≤ u < 2p`   → 丢 plan  （keep_plan=0, keep_vision=1）；
      - `u ≥ 2p`       → 两个都留；
      因此 P(丢 vision) = P(丢 plan) = p、P(全留) = 1-2p，且**永远不会两个都丢**（始终至少留一个模态，
      这正是「单权重同时服务三臂」需要的）。

    注意：`p` 是**每个模态各自**的概率，不是「至少丢一个」的概率——后者是 2p。`p = 0` 直接返回全 1，
    **不消耗 RNG**（默认路径的随机流与改动前逐位一致）。
    """
    p = float(p)
    if p < 0.0 or p > 0.5:
        raise ValueError(f"modality_dropout 必须 ∈ [0, 0.5]（= 每个模态各自被丢的概率），收到 {p}")
    one = torch.ones((int(n), 1), device=device)
    if p == 0.0:
        return one, one.clone()
    u = torch.rand((int(n), 1), device=device, generator=generator)
    drop_vision = u < p
    drop_plan = (u >= p) & (u < 2.0 * p)
    keep_vision = torch.where(drop_vision, torch.zeros_like(u), torch.ones_like(u))
    keep_plan = torch.where(drop_plan, torch.zeros_like(u), torch.ones_like(u))
    return keep_vision, keep_plan