"""plan CTR RM 结构改造（S1 分段 pooled / S2 cross-attention / S3 prompt 位置 attention pool）。

不改 code/reward/ctr/model.py 的 CTRRewardModel；S0 基线仍直接用它（见 plan_rm_cv.py）。

输入都来自 cache_plan_tokens.py 的冻结 encoder 缓存：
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
    return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))


class S1Pooled(nn.Module):
    def __init__(self, dim, struct_dim, emb_dim=128):
        super().__init__()
        self.struct_proj = nn.Linear(struct_dim, emb_dim)
        self.mlp = _head(4 * dim + emb_dim)

    def forward(self, plan, prompts, pmask, title, query, struct, plan_scale=1.0):
        m = pmask.float().unsqueeze(-1)
        pr = (prompts * m).sum(1) / m.sum(1).clamp_min(1.0)
        h = torch.cat([plan * plan_scale, pr, title, query, torch.relu(self.struct_proj(struct))], -1)
        return self.mlp(h).squeeze(-1)


class XAttnLayer(nn.Module):
    def __init__(self, d, nhead=4, ff=2, p=0.1):
        super().__init__()
        self.lq, self.lkv, self.lf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, nhead, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * ff), nn.GELU(), nn.Dropout(p), nn.Linear(d * ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, q, kv, kv_pad):
        k = self.lkv(kv)
        a, _ = self.att(self.lq(q), k, k, key_padding_mask=kv_pad, need_weights=False)
        q = q + self.drop(a)
        return q + self.drop(self.ff(self.lf(q)))


class S2XAttn(nn.Module):
    """S2（prompt_agg='mean'）/ S3（prompt_agg='pos_attn'）。"""

    def __init__(self, dim, struct_dim, d=256, layers=1, nhead=4, prompt_agg="mean", emb_dim=128):
        super().__init__()
        self.in_q = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        self.in_kv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        self.seg = nn.Parameter(torch.zeros(2, d))          # KV 类型：0=plan, 1=prompt
        nn.init.normal_(self.seg, std=0.02)
        self.layers = nn.ModuleList([XAttnLayer(d, nhead) for _ in range(layers)])
        self.out_ln = nn.LayerNorm(d)
        self.prompt_agg = prompt_agg
        if prompt_agg == "pos_attn":
            self.pos = nn.Parameter(torch.zeros(MAX_PROMPTS, d))
            nn.init.normal_(self.pos, std=0.02)
            self.att_score = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.struct_proj = nn.Linear(struct_dim, emb_dim)
        self.mlp = _head(2 * d + emb_dim)

    def _xattn(self, q, qmask, kv, kvmask, seg):
        kv = self.in_kv(kv) + self.seg[seg]
        kv_pad = ~kvmask
        # 全 pad 的 KV（不应出现，兜底）：放开第 0 位避免 softmax NaN
        kv_pad = kv_pad & ~(kv_pad.all(1, keepdim=True) & (torch.arange(kv_pad.size(1), device=kv.device) == 0))
        for lyr in self.layers:
            q = lyr(q, kv, kv_pad)
        q = self.out_ln(q)
        m = qmask.float().unsqueeze(-1)
        return (q * m).sum(1) / m.sum(1).clamp_min(1.0)

    def features(self, qtok, qmask, plan_tok, plan_mask, pr_tok, pr_mask, pr_valid):
        """qtok (B,Lq,D); plan_tok (B,Lp,D); pr_valid (B,K) bool；
        pr_tok (Nv,Lr,D) / pr_mask (Nv,Lr) 只含有效 prompt，顺序 = pr_valid.reshape(-1).nonzero()。"""
        B, K = pr_valid.shape
        q = self.in_q(qtok)
        f_plan = self._xattn(q, qmask, plan_tok, plan_mask, 0)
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
        f_plan, f_pr = self.features(qtok, qmask, plan_tok, plan_mask, pr_tok, pr_mask, pr_valid)
        h = torch.cat([f_plan * plan_scale, f_pr, torch.relu(self.struct_proj(struct))], -1)
        return self.mlp(h).squeeze(-1)
