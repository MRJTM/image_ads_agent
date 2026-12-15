"""CTR reward model v1：冻结编码器之上的图文双塔 + 结构/归因特征融合网络。

核心作用：
  在冻结视觉/文本编码器特征之上，对单个 carousel 广告打标量 CTR 偏好分；v1 是早期主线，
  至今仍被线上/离线打分脚本（`code/reward/score_carousel.py`）与 `plan_rm_cv.py`、`ctr_rm_v2.py`、
  `ctr_rm_v3.py`、`ctr_rm_v4.py` 直接复用。v1..v5 的版本演进与差异见 `code/reward/ctr/model/README.md`。

输入（carousel 图 + plan/title 文本 + struct，URL 解析得到的图不进 CTR 输入）：
  - vision   : `(B, N, vision_dim)` float32，单条 carousel 最多 `MAX_IMAGES=8` 张图的冻结视觉向量（CLIP-B/32=512 或 L/14=768），
               来自 `dataset.PairDataset` / `CTRDataV2` / `CTRDataV4`（P0/S0 模式下此槽位改喂 plan chunk 向量）。
  - mask     : `(B, N)` bool，有效图槽位掩码（`True`=真实图，`False`=零填充）。
  - title    : `(B, text_dim)` float32，广告标题冻结文本向量（缺省回退 `[FEED]`）。
  - query    : `(B, text_dim)` float32，查询冻结文本向量（feed 场景下常恒为 `[FEED]`）。
  - struct   : `(B, struct_dim)` float32，类别 one-hot + 数值特征（+ 可选统计/归因特征），口径统一见 `dataset.build_struct_vec`。
  - ocr      : 可选 `(B, N, ocr_in_dim)` float32，E9 逐图 OCR 序列（或在 v4 I1 中复用为 plan chunk 序列，由图+URL 解析反推生成）。
  - ocr_mask : 可选 `(B, N)` bool，对应 `ocr` 的有效槽位掩码。

输出：
  - `CTRRewardModelV1.score(...)` 返回 `(B,)` float32 标量偏好分；供 `pairwise_loss`、训练循环（`train_ctr_rm_v1.py` /
    `ctr_rm_v2.py` / `ctr_rm_v4.py`）及推理打分器消费。

与其他模块的关系：
  - 被 `train_ctr_rm_v1.py`、`train_ctr_rm_v1_noattr.py`、`ctr_rm_v2.py`、`ctr_rm_v3.py`、`ctr_rm_v4.py`、
    `plan_rm_cv.py`、`code/reward/score_carousel.py` 调用。
  - 仅依赖 PyTorch；输入张量契约与 `code/reward/ctr/data/dataset.py` 强耦合。
  - 结构随 ckpt 持久化：`model_config(model)` → `ckpt["config"]`，推理侧 `model_from_ckpt(ckpt)` 复原（P0-1）；
    历史 `"model_class": "CTRRewardModel"` 为兼容协议保留。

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
  use_missing:
    True        - item 49 Step 2b / review P1-1：img / plan / struct 各一个可学习 [MISSING] 向量 + 指示位

训练目标仍是 within-ad pairwise（同一广告下 carousel 之间比高低）；listwise 由 train_ctr_rm_v1.py / ctr_rm_v4.py 处理。
"""

import torch
import torch.nn as nn

MAX_IMAGES = 8


class AttentionPool(nn.Module):
    """带掩码的单头 attention pooling：把变长序列 `(B, N, dim)` 聚合成定长向量 `(B, out_dim)`。

    参数：dim=输入特征维度，out_dim=投影输出维度，hidden=打分 MLP 隐层维度。
    返回：`(pooled (B, out_dim), weights (B, N))`。
    """

    def __init__(self, dim=512, out_dim=256, hidden=128):
        super().__init__()
        # 两层打分网络（Tanh 限幅避免初期 logit 爆炸），对每个槽位独立打标量权重分
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.proj = nn.Linear(dim, out_dim)

    def forward(self, x, mask):
        """对有效槽位做 softmax 加权求和并线性投影。

        x: `(B, N, dim)`；mask: `(B, N)` bool（`True`=有效）。
        返回：`(pooled (B, out_dim), w (B, N))`。
        """
        s = self.score(x).squeeze(-1)
        # 填充槽置 -inf 使 softmax 权重为 0；注意若整行 mask 全 False，softmax(-inf) 会产生 NaN，
        # 虽然后续 torch.where 会清零前向值，但反向仍可能带 NaN 梯度（use_missing 路径在上游用 slot0 兜底，
        # v5 则在 MaskedAttentionPool 中彻底规避）。
        s = s.masked_fill(~mask, float("-inf"))
        w = torch.softmax(s, dim=-1)
        w = torch.where(mask, w, torch.zeros_like(w))
        pooled = (w.unsqueeze(-1) * x).sum(1)
        return self.proj(pooled), w


class VisionEncoder(nn.Module):
    """carousel 序列编码器：把 `(B, N, dim)` 的多图（或 OCR/plan chunk）特征编码成 `(B, out_dim)`。

    参数：arch∈{pool, pool_pos, transformer}，dim=输入维，out_dim=输出维，nhead/layers 仅 transformer 使用，
    max_n=位置嵌入最大槽位数（默认 `MAX_IMAGES=8`）。
    """

    def __init__(self, arch="pool", dim=512, out_dim=256, nhead=8, layers=2, max_n=MAX_IMAGES):
        super().__init__()
        self.arch = arch
        self.pool = AttentionPool(dim, out_dim)
        if arch in ("pool_pos", "transformer"):
            # 可学习位置嵌入（std=0.02 小幅初始化，避免初期盖过冻结 CLIP 向量方向）
            self.pos = nn.Parameter(torch.zeros(max_n, dim))
            nn.init.normal_(self.pos, std=0.02)
        if arch == "pool_pos":
            # 首图单独一条通路（carousel 封面图对点击率贡献通常最大，与加权池化残差相加）
            self.first_proj = nn.Linear(dim, out_dim)
        if arch == "transformer":
            # 2 层 pre-LN self-attention（batch_first=True 保持 [B, N, dim] 与 AttentionPool 形状约定一致；
            # norm_first=True 在小数据冻结特征上比 post-LN 更稳定），让轮播内各图互相比较。
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=nhead, dim_feedforward=dim * 2,
                dropout=0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)

    def forward(self, x, mask):
        """x: `(B, N, dim)`，mask: `(B, N)` bool（True=有效）→ `(B, out_dim)`。"""
        if self.arch == "pool":
            return self.pool(x, mask)[0]
        x = x + self.pos[: x.size(1)].unsqueeze(0)
        if self.arch == "pool_pos":
            pooled, _ = self.pool(x, mask)
            first = self.first_proj(x[:, 0])
            return pooled + first
        # transformer: PyTorch 的 src_key_padding_mask 语义为 True=被屏蔽，故对有效掩码取反
        pad = ~mask
        h = self.encoder(x, src_key_padding_mask=pad)
        pooled, _ = self.pool(h, mask)
        return pooled


class CrossAttnFusion(nn.Module):
    """E7 跨模态融合：以文本（title / query）为 query，以 carousel 图像 token 为 key/value 做 cross-attention。

    参数：vision_dim/text_dim=视觉与文本输入维，d_model=注意力内部宽度，nhead/layers=decoder 层配置。
    返回：`(B, 2 * d_model)` 展平后的融合表示。
    """

    def __init__(self, vision_dim=512, text_dim=512, d_model=256, nhead=4, layers=1):
        super().__init__()
        self.q_title = nn.Linear(text_dim, d_model)
        self.q_query = nn.Linear(text_dim, d_model)
        self.kv = nn.Linear(vision_dim, d_model)
        # 用 TransformerDecoderLayer 让长度为 2 的文本 query 序列（[title, query]）去 attend 图像序列；
        # batch_first=True 让张量形状保持 [B, L, d_model]，和下游 flatten(1) → [B, 2*d_model] 绑定。
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.out_dim = d_model * 2

    def forward(self, vision, mask, title, query):
        """vision: `(B, N, vision_dim)`，mask: `(B, N)` bool，title/query: `(B, text_dim)` → `(B, 2*d_model)`。"""
        kv = self.kv(vision)                                  # (B, N, d)
        q = torch.stack([self.q_title(title), self.q_query(query)], dim=1)  # (B, 2, d)
        h = self.decoder(q, kv, memory_key_padding_mask=~mask)
        return h.flatten(1)                                   # (B, 2d)


class CTRRewardModelV1(nn.Module):
    """冻结编码器之上的融合网络。use_missing=False（默认）时结构、参数名、前向与改造前完全一致。

    use_missing=True（item 49 Step 2b / review P1-1）：img / plan / struct 三个 block 各带一个可学习
    [MISSING] 向量 + 一个 0/1 指示位（拼在该 block 后面）。block 缺失时整块替换成 [MISSING] 向量，
    不再用零向量或"回退到最高频取值"：
      - img   ：没有任何有效图（mask 全 False）
      - plan  ：use_ocr 模型没有 plan chunk（ocr_mask 全 False，或根本没传 ocr）——不再静默只用图像
      - struct：struct 向量全 0（没有任何字段信息）
    """

    def __init__(self, struct_dim, emb_dim=128, vision_dim=512, text_dim=512, vision_out=256,
                 vision_arch="pool", fusion="concat", adapter=False,
                 use_ocr=False, ocr_in_dim=780, ocr_out=128, ocr_arch="pool_pos", use_missing=False):
        super().__init__()
        # 构造参数原样留存：ckpt 的完整结构 config（P0-1）由 model_config() 从这里导出
        self.struct_dim_in = int(struct_dim)
        self.emb_dim = int(emb_dim)
        self.vision_dim_in = int(vision_dim)
        self.text_dim_in = int(text_dim)
        self.vision_out_dim = int(vision_out)
        self.ocr_in_dim = int(ocr_in_dim)
        self.ocr_out_dim = int(ocr_out)
        self.ocr_arch = ocr_arch
        self.vision_arch = vision_arch
        self.fusion = fusion
        self.use_ocr = use_ocr
        self.use_missing = bool(use_missing)
        if self.use_missing and fusion != "concat":
            raise ValueError("use_missing 只支持 fusion='concat'")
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
        # use_missing：每个带 [MISSING] 的 block（img / struct / plan）后面拼 1 个 0/1 指示位，融合输入加宽 n_ind；
        # adapter 与 mlp 第一层都按加宽后的宽度建。use_missing=False 时 n_ind=0，各层形状与改造前完全一致。
        self.n_ind = (2 + (1 if use_ocr else 0)) if self.use_missing else 0
        fused_in = fused + self.n_ind
        self.adapter = None
        if adapter:
            # E6-lite 瓶颈残差适配器：fused_in → 64 → fused_in，以残差 `h + adapter(h)` 挂在 MLP 前
            self.adapter = nn.Sequential(nn.Linear(fused_in, 64), nn.ReLU(), nn.Linear(64, fused_in))
        # 三层打分头：fused_in → 256 → 64 → 1。仅在第一层 ReLU 后放 Dropout(0.1)（post-activation），
        # 外部脚本（v2/v3/v4）会遍历 nn.Dropout 实例覆盖 p 值，层序与命名（self.mlp）还被 pairwise_loss 的 L2 正则依赖，不可随意改动。
        self.mlp = nn.Sequential(
            nn.Linear(fused_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        # [MISSING] 向量必须在基础模块之后建：保证 use_missing=False 时初始化 RNG 消耗与冻结基线完全一致（复现依赖）
        self.miss_img = None
        self.miss_struct = None
        self.miss_plan = None
        if self.use_missing:
            self.miss_img = nn.Parameter(torch.randn(vision_out) * 0.02)
            self.miss_struct = nn.Parameter(torch.randn(emb_dim) * 0.02)
            if use_ocr:
                self.miss_plan = nn.Parameter(torch.randn(ocr_out) * 0.02)

    def score(self, vision, mask, title, query, struct, ocr=None, ocr_mask=None):
        """单侧 carousel 前向打分：拼接（或 crossattn）多路特征经可选 adapter 与 MLP 输出 `(B,)` 标量分。

        参数：vision `(B,N,vision_dim)`、mask `(B,N)` bool、title/query `(B,text_dim)`、struct `(B,struct_dim)`、
        可选 ocr `(B,N,ocr_in_dim)` 与 ocr_mask `(B,N)` bool。返回 `(B,)` float32。
        """
        if self.use_missing:
            return self._score_missing(vision, mask, title, query, struct, ocr, ocr_mask)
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

    def _score_missing(self, vision, mask, title, query, struct, ocr=None, ocr_mask=None):
        """use_missing=True 的前向：[v, ind_img, t, q, s, ind_struct(, p, ind_plan)] → adapter → mlp。"""
        n = vision.shape[0]
        dt = vision.dtype
        # img：全 False 的 mask 进 AttentionPool 时 softmax(-inf) 会得到 NaN（虽然 torch.where 把权重清零后
        # 前向仍是有限值，但中间量是 NaN）。先用 0 向量 + 单槽占位算一遍，再把整块替换成 [MISSING]_img。
        has_img = mask.any(dim=-1)                                        # (B,)
        slot0 = torch.zeros_like(mask)
        slot0[:, 0] = True
        v = self.vision_enc(torch.where(has_img[:, None, None], vision, torch.zeros_like(vision)),
                            torch.where(has_img[:, None], mask, slot0))
        v = torch.where(has_img[:, None], v, self.miss_img.to(dt).unsqueeze(0).expand(n, -1))
        t = torch.relu(self.title_proj(title))
        q = torch.relu(self.query_proj(query))
        # struct：向量全 0 = 没有任何字段信息
        has_struct = struct.abs().sum(dim=-1) > 0
        s = torch.relu(self.struct_proj(struct))
        s = torch.where(has_struct[:, None], s, self.miss_struct.to(dt).unsqueeze(0).expand(n, -1))
        h = torch.cat([v, has_img.to(dt).unsqueeze(-1), t, q, s, has_struct.to(dt).unsqueeze(-1)], dim=-1)
        if self.use_ocr:
            if ocr is None or ocr_mask is None:
                # 没给 plan 就按"plan 缺失"处理（旧路径是静默跳过 plan 分支、只用图像）
                has_plan = torch.zeros(n, dtype=torch.bool, device=h.device)
                p = self.miss_plan.to(dt).unsqueeze(0).expand(n, -1)
            else:
                has_plan = ocr_mask.any(dim=-1)
                slot0 = torch.zeros_like(ocr_mask)
                slot0[:, 0] = True
                p = self.ocr_enc(torch.where(has_plan[:, None, None], ocr, torch.zeros_like(ocr)),
                                 torch.where(has_plan[:, None], ocr_mask, slot0))
                p = torch.where(has_plan[:, None], torch.relu(p),
                                self.miss_plan.to(dt).unsqueeze(0).expand(n, -1))
            h = torch.cat([h, p, has_plan.to(dt).unsqueeze(-1)], dim=-1)
        if self.adapter is not None:
            h = h + self.adapter(h)
        return self.mlp(h).squeeze(-1)


# ckpt 里随权重保存的完整结构 config 的键（P0-1）。infer.py / ctr_rm_v4.py 都用 model_from_config 复原模型，
# 不再靠默认值猜 vision_dim / use_ocr / adapter（旧 infer 对 768 维模型直接 size mismatch）。
CONFIG_KEYS = ("model_class", "struct_dim", "emb_dim", "vision_dim", "text_dim", "vision_out", "vision_arch",
               "fusion", "adapter", "use_ocr", "ocr_in_dim", "ocr_out", "ocr_arch", "use_missing", "feature_flags")


def model_config(model, feature_flags=None):
    """导出能唯一复原该模型结构的 dict（可直接 json 化、随 torch.save 落盘）。"""
    cfg = {
        "model_class": "CTRRewardModel", "struct_dim": model.struct_dim_in, "emb_dim": model.emb_dim,
        "vision_dim": model.vision_dim_in, "text_dim": model.text_dim_in, "vision_out": model.vision_out_dim,
        "vision_arch": model.vision_arch, "fusion": model.fusion, "adapter": model.adapter is not None,
        "use_ocr": bool(model.use_ocr), "ocr_in_dim": model.ocr_in_dim, "ocr_out": model.ocr_out_dim,
        "ocr_arch": model.ocr_arch, "use_missing": bool(model.use_missing),
        "feature_flags": (feature_flags if feature_flags is not None else getattr(model, "feature_flags", None)),
    }
    return {k: cfg[k] for k in CONFIG_KEYS}


def model_from_config(cfg, **overrides):
    """model_config 的逆：返回结构与导出时一致的空模型（调用方再 load_state_dict）。"""
    if not cfg:
        raise ValueError("ckpt 没有 config（旧 checkpoint）：请用旧方式构造，或重新训练以写入完整 config")
    kw = {k: cfg[k] for k in CONFIG_KEYS if k in cfg and k not in ("model_class", "feature_flags")}
    if cfg.get("model_class", "CTRRewardModel") != "CTRRewardModel":
        raise ValueError(f"未知的 model_class={cfg.get('model_class')!r}")
    kw.update(overrides)
    model = CTRRewardModelV1(**kw)
    model.feature_flags = cfg.get("feature_flags")
    return model


def model_from_ckpt(ckpt):
    """P0-1：优先用 ckpt["config"] 复原模型；没有 config 的旧 ckpt 退回旧口径（只认 struct_dim）并告警。

    返回 (model, config or None)。调用方必须检查第二个返回值：None 表示结构来自默认值，
    只对 512 维 / pool / concat / 无 adapter / 无 ocr 的老模型成立。
    """
    if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict) and ckpt["config"]:
        return model_from_config(ckpt["config"]), ckpt["config"]
    import sys
    print("WARN [ckpt] 没有 config，按旧默认值构造 CTRRewardModelV1(struct_dim=ckpt['struct_dim'])："
          "vision_dim/text_dim=512、pool、concat、无 adapter/ocr；结构不一致会 load_state_dict 报错",
          file=sys.stderr)
    return CTRRewardModelV1(struct_dim=ckpt["struct_dim"]), None


def pairwise_loss(s_a, s_b, label, l2_lambda=1e-4, model=None):
    """within-ad pairwise BCE 损失 + 可选 MLP 权重的 L2 正则（v1 训练口径）。

    参数：s_a/s_b `(B,)` 同广告内两条 carousel 的打分；label `(B,)` 1.0 表示 a 的 CTR 更高；
    l2_lambda/model 非空时仅对 `model.mlp` 参数加 L2 惩罚。返回标量 loss。
    """
    logits = s_a - s_b
    loss = nn.functional.binary_cross_entropy_with_logits(logits, label)
    if l2_lambda and model is not None:
        # 历史口径：正则只加在打分头 model.mlp 上，而非上游投影/encoder，保持与旧 Adam 实验可比
        reg = sum(p.pow(2).sum() for p in model.mlp.parameters())
        loss = loss + l2_lambda * reg
    return loss
