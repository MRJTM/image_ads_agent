"""CTR reward model：冻结编码器 + 多路融合。

支持的架构变体（对应实验计划）：
  vision_arch:
    pool        - 基线：attention pooling
    pool_pos    - E4：位置嵌入 + 首图单独 head（轮播顺序/首图吸引力）
    transformer - E5：2 层 self-attention 让图与图互相比较
  fusion:
    concat      - 基线：四路拼接
    crossattn   - E7：文本作 query、图像 token 作 key/value 的 cross-attention
  adapter:
    True        - E6-lite：融合向量上挂一个瓶颈 adapter（近似"解冻"的可训练适配器）

训练目标仍是 within-ad pairwise；listwise 由 train.py 处理。
"""

import torch
import torch.nn as nn

MAX_IMAGES = 8


class AttentionPool(nn.Module):
    def __init__(self, dim=512, out_dim=256, hidden=128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.proj = nn.Linear(dim, out_dim)

    def forward(self, x, mask):
        s = self.score(x).squeeze(-1)
        s = s.masked_fill(~mask, float("-inf"))
        w = torch.softmax(s, dim=-1)
        w = torch.where(mask, w, torch.zeros_like(w))
        pooled = (w.unsqueeze(-1) * x).sum(1)
        return self.proj(pooled), w


class VisionEncoder(nn.Module):
    """把 (B, N, D) 的图集特征编码成 (B, out_dim)。"""

    def __init__(self, arch="pool", dim=512, out_dim=256, nhead=8, layers=2, max_n=MAX_IMAGES):
        super().__init__()
        self.arch = arch
        self.pool = AttentionPool(dim, out_dim)
        if arch in ("pool_pos", "transformer"):
            self.pos = nn.Parameter(torch.zeros(max_n, dim))
            nn.init.normal_(self.pos, std=0.02)
        if arch == "pool_pos":
            # 首图单独一条通路（首图对点击贡献通常最大）
            self.first_proj = nn.Linear(dim, out_dim)
        if arch == "transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=nhead, dim_feedforward=dim * 2,
                dropout=0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)

    def forward(self, x, mask):
        if self.arch == "pool":
            return self.pool(x, mask)[0]
        x = x + self.pos[: x.size(1)].unsqueeze(0)
        if self.arch == "pool_pos":
            pooled, _ = self.pool(x, mask)
            first = self.first_proj(x[:, 0])
            return pooled + first
        # transformer: 用 mask 做 self-attention，再做 attention pooling
        pad = ~mask
        h = self.encoder(x, src_key_padding_mask=pad)
        pooled, _ = self.pool(h, mask)
        return pooled


class CrossAttnFusion(nn.Module):
    """E7：文本(query/title) 作为 query，图像 token 作为 key/value。"""

    def __init__(self, vision_dim=512, text_dim=512, d_model=256, nhead=4, layers=1):
        super().__init__()
        self.q_title = nn.Linear(text_dim, d_model)
        self.q_query = nn.Linear(text_dim, d_model)
        self.kv = nn.Linear(vision_dim, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.out_dim = d_model * 2

    def forward(self, vision, mask, title, query):
        kv = self.kv(vision)                                  # (B, N, d)
        q = torch.stack([self.q_title(title), self.q_query(query)], dim=1)  # (B, 2, d)
        h = self.decoder(q, kv, memory_key_padding_mask=~mask)
        return h.flatten(1)                                   # (B, 2d)


class CTRRewardModel(nn.Module):
    def __init__(self, struct_dim, emb_dim=128, vision_dim=512, text_dim=512, vision_out=256,
                 vision_arch="pool", fusion="concat", adapter=False,
                 use_ocr=False, ocr_in_dim=780, ocr_out=128, ocr_arch="pool_pos"):
        super().__init__()
        self.vision_arch = vision_arch
        self.fusion = fusion
        self.use_ocr = use_ocr
        self.vision_enc = VisionEncoder(vision_arch, vision_dim, vision_out)
        self.title_proj = nn.Linear(text_dim, emb_dim)
        self.query_proj = nn.Linear(text_dim, emb_dim)
        self.struct_proj = nn.Linear(struct_dim, emb_dim)
        if fusion == "crossattn":
            self.cross = CrossAttnFusion(vision_dim, text_dim, d_model=256)
            fused = self.cross.out_dim + emb_dim          # 512 + 128 = 640
        else:
            fused = vision_out + emb_dim * 3               # 256 + 384 = 640
        if use_ocr:
            # E9：每张图的 OCR 文本向量 + 统计，按图片顺序，位置嵌入让它知道是第几张
            self.ocr_enc = VisionEncoder(ocr_arch, ocr_in_dim, ocr_out)
            fused += ocr_out
        self.adapter = None
        if adapter:
            self.adapter = nn.Sequential(nn.Linear(fused, 64), nn.ReLU(), nn.Linear(64, fused))
        self.mlp = nn.Sequential(
            nn.Linear(fused, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def score(self, vision, mask, title, query, struct, ocr=None, ocr_mask=None):
        if self.fusion == "crossattn":
            h = torch.cat([self.cross(vision, mask, title, query),
                           torch.relu(self.struct_proj(struct))], dim=-1)
        else:
            v = self.vision_enc(vision, mask)
            t = torch.relu(self.title_proj(title))
            q = torch.relu(self.query_proj(query))
            s = torch.relu(self.struct_proj(struct))
            h = torch.cat([v, t, q, s], dim=-1)
        if self.use_ocr and ocr is not None:
            h = torch.cat([h, torch.relu(self.ocr_enc(ocr, ocr_mask))], dim=-1)
        if self.adapter is not None:
            h = h + self.adapter(h)
        return self.mlp(h).squeeze(-1)


def pairwise_loss(s_a, s_b, label, l2_lambda=1e-4, model=None):
    logits = s_a - s_b
    loss = nn.functional.binary_cross_entropy_with_logits(logits, label)
    if l2_lambda and model is not None:
        reg = sum(p.pow(2).sum() for p in model.mlp.parameters())
        loss = loss + l2_lambda * reg
    return loss
