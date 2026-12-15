#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 主线模型（spec：shared_context/code_dev/20261208_1715_ctr_v5_model.md §3、§6）。

核心作用：
  当前主线统一 CTR Reward Model：以单个模型类 `CTRRewardModelV5` 通过配置开关统管三输入臂
  （`img` / `plan` / `both`）与多种文本编码路径（token 级 + 句子级），并提供 pairwise 损失、
  轻量 ckpt 存取与验证集最优 step 追踪器。v1..v5 演进对照见 `code/reward/ctr/model/README.md`。

输入（`unit_batch` dict，由 `dataset_v5.V5Data.unit_batch(uids)` 按开关装配；URL 解析得到的图不进 CTR 输入）：
  - `ids`            : `(B, n_id_fields)` int64，id 类特征下标（0 = 缺失或未入表，词表仅由训练集统计）
  - `n_img`          : `(B, 1)` float32，归一化的 carousel 图数（仅 `img`/`both` 臂）
  - `vision` / `vision_mask`       : `(B, N, D_vision)` float32 / `(B, N)` bool，carousel 图像 pooled 序列
                                     （D_vision = 1152 siglip384【默认】/ 768 clipL14，取自 `cfg.vision_dim`）
  - `title`                        : `(B, 768)` float32，广告标题句子向量（`img`/`both` 且含路径 B）
  - `plan_sent` / `plan_sent_mask` : `(B, N, 512)` float32 / `(B, N)` bool，反推 plan 的句子级向量（路径 B）
  - `plan_tok`  / `plan_tok_mask`  : `(B, L)` int64 / `(B, L)` bool，反推 plan 的 token id（路径 A/C）
  - `ocr_sent` / `ocr_tok` (+mask) : 同上结构，图内 OCR 文本（仅 `both` 且 `ocr=True` 时启用）

输出：
  - `score_units(unit_batch)` → `(B,)` float32 单侧 carousel 偏好分；
  - `forward(ba, bb)` → `(score_a (B,), score_b (B,))`；
  - 供 `trainer/ctr_rm_trainer.py`、`train/train_ctr_rm_v5.py` 及离线打分/eval_harness_v5 消费。

与其他模块的关系：
  - 依赖 `code/reward/ctr/data/dataset_v5.py` 中的 `V5Config`、`structure_table` 及懒加载函数 `load_qwen_embed`；
  - 被 `code/reward/ctr/trainer/ctr_rm_trainer.py`、`code/reward/ctr/train/train_ctr_rm_v5.py` 直接调用；
  - 本文件参与 `train_ctr_rm_v5.CODE_FILES` 的 `code_md5` 指纹计算，改动会触发断点续训 manifest 校验重跑。

一个模型类 CTRRewardModelV5，两组开关（见 dataset_v5.V5Config），不复制多份模型代码：
  inputs（三个输入臂）  img  : vision 序列 + title 句子向量 + id embedding（不给 plan / OCR）
                       plan : plan 的 token / 句子向量 + id embedding（不给图像、title、OCR）
                       both : 图像 + plan + OCR + title + id（默认臂；OCR 默认关闭）
  text（文本编码路径）  A+B  : plan/OCR 同时给 token 级(A) 与句子级(B)，title 只给 B（默认）
                       A    : 只 token 级          B   ：只句子级
                       C+B / C : token 级换成从零训的 embedding table（词表由训练集统计）
                       img 臂只有 title（句子级）：token 级那半在 img 臂不起作用（不建表、不读 Qwen 权重）

分支（concat 融合 + MLP 头，沿用旧结构）：
  id      每字段一张 nn.Embedding(card+1, d)，下标 0 = 缺失 / 未知默认向量；d = min(16, round(sqrt(card)))
          各字段向量拼接 [+ n_img_norm] → Linear(→128) → ReLU
  vision  dual（默认定案）：VisionDual(D_vision→256)；pool（逐位回退）：AttentionPool(D_vision→256)
                                                       [inputs = img / both]
  title   Linear(768→128) → ReLU                       [inputs = img / both 且 text 含 B]
  plan    句子级 AttentionPool(512→128) [B]  +  token 级(→128) [A / C]   [inputs = plan / both]
  ocr     句子级 AttentionPool(768→128) [B]  +  token 级(→128) [A / C]   [inputs = both 且 ocr=True]
  mlp     Linear(fused,256) → ReLU → Dropout → Linear(256,64) → ReLU → Linear(64,1)
token 级（路径 A）：frozen 大模型 embedding table（非持久 buffer：不进 optimizer / state_dict / ckpt）
          → Linear(4096→256) → 可训 attention pooling → 128。路径 C 把查表换成可训的小表、没有投影。

融合结构开关（`V5Config.plan_xattn` / `cfg.gate` / `cfg.modality_dropout`，默认全关，见
`model/ctr_rm_v5_fusion.py`）：
  plan_xattn        plan 句子槽位作 query、视觉图 token 作 key/value 的 1 层 4 头 cross-attn，
                    在 `plan_sent` 之后多出一路 256 维（要求 `vision_mode=dual`）；
  gate              concat 前每个分支向量乘可学标量门 `2·sigmoid(a)`（a 初始 0 → 1.0 恒等）；
  modality_dropout  训练期按样本丢 plan / vision 之一的整块表示（eval 恒关）。概率契约：**每个模态各自的
                    丢弃概率 = p**（P=1-2p 两个都留，永不双丢），因此 p ∈ [0, 0.5]。
三个开关全关时**不构造任何新参数**、不消耗额外 RNG，默认路径与改动前逐位一致（逐位一致性门禁）。

ckpt 里只有可训参数 + config + 词表；复原时 frozen table 由 dataset_v5.load_qwen_embed 从本地 safetensors 重新读。
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data.dataset_v5 import V5Config, structure_table  # noqa: E402

# 模态 dropout 的「plan 分支」= 所有由 plan 文本派生的融合向量（句子级 / cross-attn / token 级）。
# 整块一起丢，语义才是「这个样本看不到 plan」；只丢其中一路会留下同一个模态的信息。
_PLAN_PARTS = frozenset({"plan_sent", "plan_xattn", "plan_tok"})


class MaskedAttentionPool(nn.Module):
    """与旧 AttentionPool 同式（score MLP → masked softmax → 加权求和 → Linear），但对「全被 mask 的行」安全。
    旧实现对全 False 的 mask 做 softmax(-inf)：前向中间量是 NaN，反向梯度也是 NaN（E9 的 OCR 零行就踩这个）。
    这里全 mask 行先按均匀权重算（数值处处有限），输出由 SeqBranch 换成可学的「空」向量。"""

    def __init__(self, dim, out_dim, hidden=128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.proj = nn.Linear(dim, out_dim)

    def forward(self, x, mask):
        """对有效槽位做安全 attention pooling。x: `(B, L, dim)`，mask: `(B, L)` bool → `(B, out_dim)`。"""
        s = self.score(x).squeeze(-1)
        s = s.masked_fill(~mask, float("-inf"))
        # 关键防 NaN 细节（不可挪）：全 False 行若直接进 softmax(-inf) 会在反向图里留 NaN 梯度；
        # 先把全空行的打分临时替换为 0（softmax 得有限均匀权重），随后再用 mask 清零并由外层替换成 empty 向量。
        any_ = mask.any(dim=1, keepdim=True)
        s = torch.where(any_, s, torch.zeros_like(s))
        w = torch.softmax(s, dim=1)
        w = torch.where(mask, w, torch.zeros_like(w))
        return self.proj((w.unsqueeze(-1) * x).sum(1))


class SeqBranch(nn.Module):
    """单路序列分支：`MaskedAttentionPool` + 可学习空向量 `empty`（样本无有效槽位时整块替换）。

    参数：in_dim=输入特征维，out_dim=输出维，hidden=池化打分隐层宽。
    """

    def __init__(self, in_dim, out_dim, hidden=128):
        super().__init__()
        self.pool = MaskedAttentionPool(in_dim, out_dim, hidden)
        self.empty = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, mask):
        """x: `(B, N, in_dim)`，mask: `(B, N)` bool → `(B, out_dim)`。"""
        out = self.pool(x, mask)
        return torch.where(mask.any(dim=1)[:, None], out, self.empty.unsqueeze(0).expand_as(out))


class TokenBranch(nn.Module):
    """token 级文本分支：可选降维投影 `Linear(in_dim→tok_dim)` → `MaskedAttentionPool` → `out_dim` + 可学习空向量。

    参数：in_dim=token 向量输入维（路径 A=4096，路径 C=tok_dim），tok_dim=池化前宽度，out_dim=输出维，
    project=True（路径 A 需线性降维）/ False（路径 C 查表已是 tok_dim，走 Identity）。
    """

    def __init__(self, in_dim, tok_dim, out_dim, hidden=128, project=True):
        super().__init__()
        self.proj = nn.Linear(in_dim, tok_dim) if project else nn.Identity()
        self.pool = MaskedAttentionPool(tok_dim, out_dim, hidden)
        self.empty = nn.Parameter(torch.zeros(out_dim))

    def forward(self, emb, mask):
        """emb: `(B, L, in_dim)` float32，mask: `(B, L)` bool → `(B, out_dim)`。"""
        out = self.pool(self.proj(emb), mask)
        return torch.where(mask.any(dim=1)[:, None], out, self.empty.unsqueeze(0).expand_as(out))


class CTRRewardModelV5(nn.Module):
    """v5 统一多臂打分模型（详见模块 docstring）。

    构造参数：cfg=`V5Config` 或其 dict；tok_table=路径 A 必传的冻结 Qwen3-VL embedding table `(V, 4096)`。
    对外前向：`score_units(unit_batch)` → `(B,)`；`forward(ba, bb)` → `(score_a, score_b)`。
    """

    def __init__(self, cfg, tok_table=None):
        super().__init__()
        cfg = cfg if isinstance(cfg, V5Config) else V5Config.from_dict(cfg)
        self.cfg = cfg
        self.id_fields = tuple(cfg.id_fields)
        # ---- id embedding：每字段一张表，行数为 card+1；0 号位固定代表「缺失或未入表」的默认向量。
        # missing_learnable=True 时 padding_idx=None，允许 0 号位参与梯度更新（初始仍置零，从零起步）；
        # False 时 padding_idx=0，0 号位永久冻结为零向量。
        pad = None if cfg.missing_learnable else 0          # padding_idx=0 会把第 0 行钉成零（不可学）
        self.id_emb = nn.ModuleDict()
        for f in self.id_fields:
            emb = nn.Embedding(int(cfg.id_cards[f]) + 1, int(cfg.id_dims[f]), padding_idx=pad)
            if cfg.id_init_std > 0:
                nn.init.normal_(emb.weight, std=float(cfg.id_init_std))
            else:
                nn.init.zeros_(emb.weight)
            with torch.no_grad():
                emb.weight[0].zero_()
            self.id_emb[f] = emb
        self.num_in = 1 if cfg.use_num else 0
        self.struct_proj = nn.Linear(sum(int(cfg.id_dims[f]) for f in self.id_fields) + self.num_in, cfg.emb_dim)
        # ---- 图像侧：读出结构由 `cfg.vision_mode` 决定（`pool` = 改动前的 SeqBranch，逐位回退；`dual` = 图像侧定案）
        # `pool` 分支的构造语句/顺序与改动前完全相同（同 seed 下 RNG 消耗一致，state_dict 键名与数值逐位不变）。
        self.vision_mode = str(cfg.vision_mode).strip().lower()
        self.vision = None
        if cfg.use_vision:
            if self.vision_mode == "pool":
                self.vision = SeqBranch(cfg.vision_dim, cfg.vision_out, cfg.pool_hidden)
            elif self.vision_mode == "dual":
                # 懒导入：pool 路径不加载图像侧扩展模块（ctr_rm_v5_img 里还有十余个 experimental 变体）
                from code.reward.ctr.model.ctr_rm_v5_img import VisionDual
                self.vision = VisionDual(cfg)
            else:
                # 其余取值只可能来自 img 侧子类的消融枚举（v1/v2/v3/patchcat/...）；父类对它们保持
                # 历史行为 = 旧 SeqBranch（子类会自己接管 score_units）。主线的非法取值由 V5Data / CLI 拦住。
                self.vision = SeqBranch(cfg.vision_dim, cfg.vision_out, cfg.pool_hidden)
        self.title_proj = nn.Linear(cfg.title_dim, cfg.sent_out) if cfg.use_title else None
        # ---- 文本侧
        self.plan_sent = SeqBranch(cfg.plan_dim, cfg.sent_out, cfg.pool_hidden) if (cfg.use_plan and cfg.use_sent) else None
        self.ocr_sent = SeqBranch(cfg.ocr_dim, cfg.sent_out, cfg.pool_hidden) if (cfg.use_ocr and cfg.use_sent) else None
        self.plan_tok = self.ocr_tok = None
        self.tok_emb = None
        if cfg.use_tokens and (cfg.use_plan or cfg.use_ocr):     # img 臂的 title 只有句子级 → 没有 token 分支，不建表、不要权重
            if cfg.tok_scratch:
                # 路径 C：训练集统计的紧凑词表，0 号位作 padding_idx 兼未入表词的零向量
                self.tok_emb = nn.Embedding(int(cfg.tok_vocab) + 1, cfg.tok_dim, padding_idx=0)
                tok_in = cfg.tok_dim
            else:
                if tok_table is None:
                    raise ValueError("路径 A 需要 frozen token table（V5Data 会自动读本地 Qwen3-VL；"
                                     "单独复原模型时把 tok_table 传给 CTRRewardModelV5 / load_v5_ckpt）")
                if tok_table.dim() != 2 or int(tok_table.shape[1]) != int(cfg.tok_in_dim):
                    raise ValueError(f"tok_table 形状 {tuple(tok_table.shape)} 与 cfg.tok_in_dim={cfg.tok_in_dim} 不符")
                src_shape = (cfg.tok_source or {}).get("shape")
                if src_shape and tuple(int(x) for x in src_shape) != tuple(int(x) for x in tok_table.shape):
                    raise ValueError(f"tok_table 形状 {tuple(tok_table.shape)} 与 cfg.tok_source.shape={tuple(src_shape)} 不符")
                # persistent=False 是硬约定（不能改）：~1.2GB 冻结大表不进 state_dict/ckpt/optimizer，
                # 只跟随 .to(dev) 搬移设备，加载 ckpt 时由 load_ckpt 从本地 safetensors 重载。
                self.register_buffer("tok_table", tok_table.detach(), persistent=False)
                tok_in = cfg.tok_in_dim
            if cfg.use_plan:
                self.plan_tok = TokenBranch(tok_in, cfg.tok_dim, cfg.tok_out, cfg.pool_hidden, project=not cfg.tok_scratch)
            if cfg.use_ocr:
                self.ocr_tok = TokenBranch(tok_in, cfg.tok_dim, cfg.tok_out, cfg.pool_hidden, project=not cfg.tok_scratch)
        # ---- 融合结构开关（默认全关）。关着就一个模块都不建、一个随机数都不取：
        # 默认路径的构造顺序 / RNG 流 / state_dict 键与改动前逐位一致（逐位一致性门禁的前提）。
        self.plan_xattn = None
        self.gates = None
        self.modality_dropout = float(getattr(cfg, "modality_dropout", 0.0) or 0.0)
        if self.modality_dropout < 0.0 or self.modality_dropout > 0.5:
            raise ValueError(f"modality_dropout 必须 ∈ [0, 0.5]（= 每个模态各自被丢的概率），收到 {self.modality_dropout}")
        if cfg.plan_xattn or cfg.gate:
            # 懒导入（与视觉 dual 同一约定）：三个开关全关时不加载融合结构模块
            from code.reward.ctr.model.ctr_rm_v5_fusion import BranchGates, PlanVisionCrossAttn
            if cfg.plan_xattn:
                self.plan_xattn = PlanVisionCrossAttn(cfg)
            if cfg.gate:
                self.gates = BranchGates(self.branch_names())
        # ---- 融合 + 头（与旧模型一致：按固定分支顺序 concat → 三层 MLP，参数量需与 structure_table 精确对账）
        self.fused_dim = (int(cfg.emb_dim)
                          + (cfg.vision_out if self.vision is not None else 0)
                          + (cfg.sent_out if self.title_proj is not None else 0)
                          + (cfg.sent_out if self.plan_sent is not None else 0)
                          + (cfg.vision_out if self.plan_xattn is not None else 0)
                          + (cfg.sent_out if self.ocr_sent is not None else 0)
                          + (cfg.tok_out if self.plan_tok is not None else 0)
                          + (cfg.tok_out if self.ocr_tok is not None else 0))
        # 三层打分头：fused_dim → 256 → 64 → 1；Dropout 位于首层 ReLU 之后（post-activation），与旧口径对齐。
        self.mlp = nn.Sequential(
            nn.Linear(self.fused_dim, 256), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    # ---- 属性
    @property
    def n_params(self):
        """返回模型当前可训参数总量（不含非持久 frozen `tok_table`）。"""
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def trainable_parameters(self):
        """返回需送入 optimizer 与梯度裁剪的可训参数列表。"""
        return [p for p in self.parameters() if p.requires_grad]

    def structure(self):
        """按当前 `cfg` 计算结构与参数量明细表（委托 `dataset_v5.structure_table`）。"""
        return structure_table(self.cfg)

    def branch_names(self):
        """concat 融合里实际存在的分支名（顺序 = 拼接顺序），门的建参与前向都按它对齐。"""
        names = ["struct"]
        for name in ("vision", "title", "plan_sent", "plan_xattn", "ocr_sent", "plan_tok", "ocr_tok"):
            if getattr(self, name if name != "title" else "title_proj", None) is not None:
                names.append(name)
        return names

    def branch_params(self):
        """{分支名: 参数量}（按模块实际张量数，用来和 structure_table 对账）。"""
        out = {"id_emb": sum(p.numel() for p in self.id_emb.parameters()),
               "struct_proj": sum(p.numel() for p in self.struct_proj.parameters())}
        for name in ("vision", "title_proj", "plan_sent", "plan_xattn", "ocr_sent", "plan_tok", "ocr_tok",
                     "tok_emb", "gates", "mlp"):
            m = getattr(self, name, None)
            if m is not None:
                out[name] = int(sum(p.numel() for p in m.parameters()))
        return out

    # ---- 前向
    def _get(self, b, key):
        if key not in b:
            raise KeyError(f"unit_batch 缺 {key!r}：模型 inputs={self.cfg.inputs} text={self.cfg.text} 需要它（V5Data 要用同一组开关建）")
        return b[key]

    def embed_tokens(self, ids, mask):
        """token id → `(B, L, D)` float32：路径 A 查 frozen bf16 table 后升 fp32，路径 C 查可训小表。

        pad 位查表前先置 0 防越界，下游仍靠 `mask` 屏蔽（Qwen 的 id 0 可能是有效 token，不能以 id==0 判 pad）。
        """
        ids = ids.masked_fill(~mask, 0)
        if self.cfg.tok_scratch:
            return self.tok_emb(ids).to(torch.float32)
        return F.embedding(ids, self.get_buffer("tok_table")).to(torch.float32)

    def branch_vectors(self, b):
        """算一遍各分支的融合向量：返回 `[(分支名, (B, 宽度)), ...]`，顺序 = concat 顺序。

        参数：b=`V5Data.unit_batch(u)` 产出的字典。`plan_xattn` 打开时视觉分支只跑一次前向，
        同时拿到「图 token `(B,8,256)`」给 cross-attn 作 key/value（`VisionV1.encode`）。
        """
        out = []
        ids = torch.cat([self.id_emb[f](b["ids"][:, j]) for j, f in enumerate(self.id_fields)], dim=-1)
        if self.num_in:
            ids = torch.cat([ids, self._get(b, "n_img")], dim=-1)
        out.append(("struct", torch.relu(self.struct_proj(ids))))
        vis_tok = vis_mask = None
        if self.vision is not None:
            if self.plan_xattn is not None:
                v_out, vis_tok, vis_mask = self.vision.encode(b)
            elif self.vision_mode == "dual":
                v_out = self.vision(b)      # 需要 vision / vision_mask / n_img 三键（V5Data 在 use_vision 时都产出）
            else:
                v_out = self.vision(self._get(b, "vision"), self._get(b, "vision_mask"))
            out.append(("vision", v_out))
        if self.title_proj is not None:
            out.append(("title", torch.relu(self.title_proj(self._get(b, "title")))))
        if self.plan_sent is not None:
            out.append(("plan_sent", self.plan_sent(self._get(b, "plan_sent"), self._get(b, "plan_sent_mask"))))
        if self.plan_xattn is not None:
            out.append(("plan_xattn", self.plan_xattn(self._get(b, "plan_sent"), self._get(b, "plan_sent_mask"),
                                                      vis_tok, vis_mask)))
        if self.ocr_sent is not None:
            out.append(("ocr_sent", self.ocr_sent(self._get(b, "ocr_sent"), self._get(b, "ocr_sent_mask"))))
        if self.plan_tok is not None:
            m = self._get(b, "plan_tok_mask")
            out.append(("plan_tok", self.plan_tok(self.embed_tokens(self._get(b, "plan_tok"), m), m)))
        if self.ocr_tok is not None:
            m = self._get(b, "ocr_tok_mask")
            out.append(("ocr_tok", self.ocr_tok(self.embed_tokens(self._get(b, "ocr_tok"), m), m)))
        return out

    def apply_fusion(self, named, b):
        """按开关改写分支向量：门控（`gate`）→ 模态 dropout（`modality_dropout`，只在训练期、eval 恒等）。

        参数：named=`branch_vectors(b)` 的结果；b=unit_batch（只用 batch 大小决定 dropout 采样）。
        返回：同结构的 `[(分支名, 向量), ...]`。两个开关全关时原样返回、不消耗任何随机数。
        """
        if self.gates is not None:
            named = [(n, self.gates(n, x)) for n, x in named]
        if self.modality_dropout > 0.0 and self.training:
            from code.reward.ctr.model.ctr_rm_v5_fusion import modality_drop_keep
            keep_v, keep_p = modality_drop_keep(len(named[0][1]), self.modality_dropout, named[0][1].device)
            # 「plan 分支」= plan_sent / plan_xattn / plan_tok 三路（句子级、cross-attn、token 级），
            # 「vision 分支」= vision。整块置零等价于该模态缺席；掩码与图数等其余输入保持原样
            # （不改 mask：改 mask 会走各分支的可学习 empty 向量，语义是「有但空」而不是「没有」）。
            gated = []
            for n, x in named:
                if n in _PLAN_PARTS:
                    x = x * keep_p
                elif n == "vision":
                    x = x * keep_v
                gated.append((n, x))
            named = gated
        return named

    def score_units(self, b):
        """对一批 carousel unit 打标量分：按 `struct → vision → title → plan_sent → [plan_xattn] → ocr_sent → plan_tok → ocr_tok` 固定顺序拼接过 MLP。

        参数：b=`V5Data.unit_batch(u)` 产出的字典。返回：`(B,)` float32 分数。
        """
        named = self.apply_fusion(self.branch_vectors(b), b)
        return self.mlp(torch.cat([x for _, x in named], dim=-1)).squeeze(-1)

    def forward(self, ba, bb):
        """成对前向：分别对左右两侧 unit batch 打分，返回 `(score_a (B,), score_b (B,))`。"""
        return self.score_units(ba), self.score_units(bb)


def pairwise_bce(sa, sb, y, w=None):
    """within-ad pairwise BCE 损失：logit=`sa - sb`，支持非负样本权重 `w`（如 isq 权重；None=等权）。

    参数：sa/sb `(B,)`，y `(B,)` 二值标签（1 表示 a 优于 b），w 可选 `(B,)` 权重。
    返回：标量 loss = `Σ(w·BCE) / max(Σw, 1e-6)`。
    """
    logit = sa - sb
    loss = F.binary_cross_entropy_with_logits(logit, y.to(logit.dtype), reduction="none")
    if w is None:
        return loss.mean()
    w = w.to(logit.dtype)
    # 权重 <= 0 的项显式置零，避免 0 * inf = NaN 污染梯度
    weighted = torch.where(w > 0, w * loss, torch.zeros_like(loss))
    return weighted.sum() / w.sum().clamp_min(1e-6)


# ------------------------------------------------------------------ ckpt
def save_ckpt(path, model, **extra):
    """只存可训参数（frozen table 是非持久 buffer，自动不在 state_dict 里）+ 结构 config + 词表等 extra。"""
    ck = {"model_class": "CTRRewardModelV5",
          "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
          "config": model.cfg.to_dict()}
    ck.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    return ck


def load_ckpt(path, tok_table=None, device="cpu"):
    """ckpt.pt → (eval 模式模型, ckpt dict)。路径 A 且没给 tok_table 时，按 config.tok_source 从本地 safetensors 重新读。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = V5Config.from_dict(ck["config"])
    if cfg.use_tokens and (cfg.use_plan or cfg.use_ocr) and not cfg.tok_scratch and tok_table is None:
        from code.reward.ctr.data.dataset_v5 import load_qwen_embed
        tok_table, _ = load_qwen_embed((cfg.tok_source or {}).get("model_dir"))
    model = CTRRewardModelV5(cfg, tok_table=tok_table)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


# ------------------------------------------------------------------ val 选模
class BestTracker:
    """按 val 指标选模：严格更优才更新（并列保留更早的 step，不抖动）；NaN / inf 不参与。
    返回的 is_best=True 表示「这一步是到目前为止最好的，该存 ckpt」。"""

    def __init__(self, mode="max"):
        if mode not in ("max", "min"):
            raise ValueError("mode 只能是 max / min")
        self.mode, self.best_step, self.best_val, self.n_evals = mode, None, None, 0

    def is_better(self, v):
        """判断数值 `v` 是否为有限数且严格优于当前 `best_val`（首个有限值直接胜出）。"""
        try:
            v = float(v)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(v):
            return False
        if self.best_val is None:
            return True
        return v > self.best_val if self.mode == "max" else v < self.best_val

    def update(self, step, value):
        """记录一次验证评估：若 `value` 严格更优则更新最优状态并返回 True，否则返回 False。"""
        self.n_evals += 1
        if self.is_better(value):
            self.best_step, self.best_val = int(step), float(value)
            return True
        return False

    def state(self):
        """导出可序列化状态字典 `{best_step, best_val, n_evals, mode}`。"""
        return {"best_step": self.best_step, "best_val": self.best_val, "n_evals": self.n_evals, "mode": self.mode}


def select_step(records, key="inter_auc", mode="max"):
    """纯函数：从 [{step, key: value}, ...] 里选最优 step（规则同 BestTracker）。没有有限值 → None。返回 (step, value)。"""
    tr = BestTracker(mode)
    for r in records or []:
        tr.update(r["step"], r.get(key))
    return tr.best_step, tr.best_val
