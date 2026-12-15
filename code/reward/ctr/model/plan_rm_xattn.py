"""plan CTR RM 结构模块库：S1 分段 pooled / S2 token 级 cross-attention / S3 prompt 位置 attention pool。

核心作用：
  在不动 `ctr_rm_v1.CTRRewardModelV1` 的前提下，为 plan-only CTR 实验提供更高表达力的文本融合结构
  （plan 文本由 carousel 图 + URL 解析反推生成，URL 解析得到的图不进 CTR 输入）。
  各版本与基线对照见 `code/reward/ctr/model/README.md`；S0 基线仍直接用 `CTRRewardModelV1`（见 `plan_rm_cv.py`）。

输入（来自 `data/cache_plan_tokens.py` 产出的冻结 encoder 缓存，由 `plan_rm_cv.py` 或 `ctr_rm_v2.py` 组装）：
  - S1 (`S1Pooled`)：pooled 向量 —— `plan (B, D)`、`prompts (B, K, D)`、`pmask (B, K)` bool、
    `title (B, D)`、`query (B, D)`、`struct (B, struct_dim)`。
  - S2 / S3 (`S2XAttn`)：token 序列 —— 商品侧 `qtok (B, Lq, D)`（拼接 title; query; product）与 `qmask (B, Lq)`、
    `plan_tok (B, Lp, D)` 与 `plan_mask (B, Lp)`、压平的有效 prompt `pr_tok (Nv, Lr, D)` / `pr_mask (Nv, Lr)`、
    有效槽位表 `pr_valid (B, K)` bool，以及 `struct (B, struct_dim)`。

输出：
  - `S1Pooled.forward` / `S2XAttn.forward` 均输出 `(B,)` float32 标量偏好分，供 pairwise BCE 训练与 OOF 评测使用。

与其他模块的关系：
  - 纯模型库，被 `plan_rm_cv.py`（S1/S2/S3）与 `ctr_rm_v2.py`（S1）导入；不直接读磁盘数据或 ckpt。

结构要点：
  S1  : pooled 向量 —— plan(D)、mean_i prompt_i(D)、title(D)、query(D)，再拼 struct 投影，MLP head
  S2  : token 序列 —— 商品侧 Q = [title ; query ; product] 的 token；
        f_plan     = pool(xattn(Q, KV_plan))
        f_prompt_i = pool(xattn(Q, KV_prompt_i))
        h = [f_plan ; mean_i f_prompt_i ; struct] -> MLP
  S3  : 同 S2，但 prompt 聚合用「图序位置嵌入 + attention pool」替代 mean
xattn 层：pre-LN，Q ← Q + MHA(LN(Q), LN(KV))；Q ← Q + FFN(LN(Q))。没有 Q 侧 self-attention
（商品 token 已是 encoder 的上下文化表示），1 层或 2 层。pool = 商品 token 上的 masked mean。
"""
from __future__ import annotations

import torch
import torch.nn as nn

MAX_PROMPTS = 8


def _head(d_in, p=0.1):
    # 与 CTRRewardModelV1.mlp 同形的三层打分头（d_in → 256 → 64 → 1），Dropout 固定在首层 ReLU 后（post-activation），
    # 供 ctr_rm_v2.build_net 统一遍历 nn.Dropout 覆盖 p 值，位置和结构约定与 v1 对齐。
    return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))


class S1Pooled(nn.Module):
    """S1 分段 pooled 模型：将 plan、prompt 均值、title、query 四路句向量与 struct 投影拼接后过 MLP 打分。

    参数：dim=句向量维度，struct_dim=结构特征维度，emb_dim=struct 投影宽度（默认 128）。
    """

    def __init__(self, dim, struct_dim, emb_dim=128):
        super().__init__()
        self.struct_proj = nn.Linear(struct_dim, emb_dim)
        self.mlp = _head(4 * dim + emb_dim)

    def forward(self, plan, prompts, pmask, title, query, struct, plan_scale=1.0):
        """前向打分。

        plan/title/query: `(B, dim)`；prompts: `(B, K, dim)`；pmask: `(B, K)` bool；
        struct: `(B, struct_dim)`；plan_scale: 消融/敏感性缩放系数（默认 1.0）。返回 `(B,)` 分数。
        """
        m = pmask.float().unsqueeze(-1)
        # 对有效 prompt 做 masked mean；clamp_min(1.0) 防止某条样本全无 prompt 时除零
        pr = (prompts * m).sum(1) / m.sum(1).clamp_min(1.0)
        h = torch.cat([plan * plan_scale, pr, title, query, torch.relu(self.struct_proj(struct))], -1)
        return self.mlp(h).squeeze(-1)


class XAttnLayer(nn.Module):
    """单层 pre-LN cross-attention + FFN 残差块（无 Q 侧 self-attention）。

    参数：d=模型隐宽，nhead=注意力头数，ff=FFN 扩展倍数，p=dropout 比例。
    """

    def __init__(self, d, nhead=4, ff=2, p=0.1):
        super().__init__()
        self.lq, self.lkv, self.lf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        # batch_first=True 保持张量形状为 [B, L, d]，与下游 masked mean 沿 dim=1 聚合的形状契约绑定
        self.att = nn.MultiheadAttention(d, nhead, dropout=p, batch_first=True)
        # FFN：d → d*ff → d，post-activation Dropout 位于 GELU 之后
        self.ff = nn.Sequential(nn.Linear(d, d * ff), nn.GELU(), nn.Dropout(p), nn.Linear(d * ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, q, kv, kv_pad):
        """q: `(B, Lq, d)`，kv: `(B, Lkv, d)`，kv_pad: `(B, Lkv)` bool（True=pad 屏蔽）→ `(B, Lq, d)`。"""
        k = self.lkv(kv)
        # K/V 共享同一份 LayerNorm 后的 kv，不计算注意力权重图以省显存并触发 Flash/SDPA 路径
        a, _ = self.att(self.lq(q), k, k, key_padding_mask=kv_pad, need_weights=False)
        q = q + self.drop(a)
        return q + self.drop(self.ff(self.lf(q)))


class S2XAttn(nn.Module):
    """商品侧 token 作 Q、plan/prompt token 作 KV 的跨注意力打分器：S2（`prompt_agg='mean'`）/ S3（`prompt_agg='pos_attn'`）。

    参数：dim=冻结 token 维度，struct_dim=结构特征维度，d=cross-attn 内部宽度，layers=层数，
    nhead=头数，prompt_agg∈{mean, pos_attn}，emb_dim=struct 投影宽度。
    """

    def __init__(self, dim, struct_dim, d=256, layers=1, nhead=4, prompt_agg="mean", emb_dim=128):
        super().__init__()
        # 输入先过 LayerNorm 再投影到 d：对齐不同冻结编码器（CLIP vs Qwen）隐状态的数值尺度
        self.in_q = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        self.in_kv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        # KV 类型段嵌入（0=plan, 1=prompt）：因为 plan 与各条 prompt 复用同一组 cross-attn 权重，靠 seg 区分角色
        self.seg = nn.Parameter(torch.zeros(2, d))          # KV 类型：0=plan, 1=prompt
        nn.init.normal_(self.seg, std=0.02)
        # 多层 cross-attention 块之间不共享参数，因此用 ModuleList 逐层堆叠
        self.layers = nn.ModuleList([XAttnLayer(d, nhead) for _ in range(layers)])
        self.out_ln = nn.LayerNorm(d)
        self.prompt_agg = prompt_agg
        if prompt_agg == "pos_attn":
            # S3：用图序位置嵌入 + 单头 attention pool 聚合多张图的 prompt 表示（突出封面图与轮播位置信息）
            self.pos = nn.Parameter(torch.zeros(MAX_PROMPTS, d))
            nn.init.normal_(self.pos, std=0.02)
            self.att_score = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.struct_proj = nn.Linear(struct_dim, emb_dim)
        self.mlp = _head(2 * d + emb_dim)

    def _xattn(self, q, qmask, kv, kvmask, seg):
        """对一组 `(q, kv)` 跑完所有 cross-attn 层并在有效 Q token 上做 masked mean → `(B, d)`。"""
        kv = self.in_kv(kv) + self.seg[seg]
        kv_pad = ~kvmask
        # 全 pad 的 KV（不应出现，兜底）：放开第 0 位避免 MultiheadAttention 内部 softmax(-inf) 出 NaN
        kv_pad = kv_pad & ~(kv_pad.all(1, keepdim=True) & (torch.arange(kv_pad.size(1), device=kv.device) == 0))
        for lyr in self.layers:
            q = lyr(q, kv, kv_pad)
        q = self.out_ln(q)
        m = qmask.float().unsqueeze(-1)
        return (q * m).sum(1) / m.sum(1).clamp_min(1.0)

    def features(self, qtok, qmask, plan_tok, plan_mask, pr_tok, pr_mask, pr_valid):
        """提取 plan 与聚合后的 prompt 跨模态表征，返回 `(f_plan (B, d), agg_prompt (B, d))`。

        qtok `(B,Lq,D)` / qmask `(B,Lq)`；plan_tok `(B,Lp,D)` / plan_mask `(B,Lp)`；pr_valid `(B,K)` bool；
        pr_tok `(Nv,Lr,D)` / pr_mask `(Nv,Lr)` 仅打包有效 prompt（按 `pr_valid.reshape(-1).nonzero()` 顺序），
        避免对无效 prompt 槽位浪费 cross-attention 算力。
        """
        B, K = pr_valid.shape
        q = self.in_q(qtok)
        f_plan = self._xattn(q, qmask, plan_tok, plan_mask, 0)
        # 仅对 Nv 条有效 prompt 做 cross-attn，再通过 vi 散射回 (B, K, d) 网格进行组内聚合
        vi = pr_valid.reshape(-1).nonzero(as_tuple=True)[0]
        bi = vi // K
        fp = self._xattn(q[bi], qmask[bi], pr_tok, pr_mask, 1)
        f_pr = fp.new_zeros(B * K, fp.size(-1))
        f_pr[vi] = fp
        f_pr = f_pr.view(B, K, -1)
        if self.prompt_agg == "pos_attn":
            h = f_pr + self.pos[:K].unsqueeze(0)
            s = self.att_score(h).squeeze(-1).masked_fill(~pr_valid, float("-inf"))
            w = torch.softmax(s, -1)
            w = torch.where(pr_valid, w, torch.zeros_like(w))
            agg = (w.unsqueeze(-1) * h).sum(1)
        else:
            m = pr_valid.float().unsqueeze(-1)
            agg = (f_pr * m).sum(1) / m.sum(1).clamp_min(1.0)
        return f_plan, agg

    def forward(self, qtok, qmask, plan_tok, plan_mask, pr_tok, pr_mask, pr_valid, struct, plan_scale=1.0):
        """拼接 `f_plan`、`f_pr` 与 `struct` 投影并过 MLP 输出 `(B,)` 标量分。

        参数同 `features`，附加 `struct (B, struct_dim)` 与 `plan_scale`（消融缩放因子）。返回 `(B,)`。
        """
        f_plan, f_pr = self.features(qtok, qmask, plan_tok, plan_mask, pr_tok, pr_mask, pr_valid)
        h = torch.cat([f_plan * plan_scale, f_pr, torch.relu(self.struct_proj(struct))], -1)
        return self.mlp(h).squeeze(-1)
