"""Query-Carousel 相关性打分模型定义（CLIP ViT-L/14 + LoRA + CarouselFusion）。

核心作用：
  封装相关性 RM 的网络结构工厂：加载离线 CLIP ViT-L/14 双塔（可选择全量微调、双塔 LoRA
  微调或全量冻结），并搭配多图聚合模块 ``CarouselFusion``，将单个 carousel 的多张图片向量与
  多个 query 向量映射为 query-carousel 余弦相关性分数。

输入：
  - 文本与图像特征由调用方先通过 CLIP 双塔编码并做 L2 归一化：
    ``q`` 形状 ``[B, Nq, D]``（``D = model.config.projection_dim``，CLIP-L/14 为 768），
    ``img`` 形状 ``[B, N_img, D]``，``image_mask`` 形状 ``[B, N_img]``（bool，True 为真实图，False 为 padding）。

输出：
  - ``CarouselFusion.forward`` 返回 ``[B, Nq]`` 的 query-carousel 相关性余弦分数（范围约 ``[-1, 1]``），
    下游由 ``relevance_rm_trainer.forward_scores`` 除以可学习温度 ``tau`` 并过 sigmoid 转为 ``[0, 1]`` 概率分。
  - ``build_model`` 返回 ``(model, processor, fusion)`` 三元组供训练器或推理器直接使用。

与其他模块的关系：
  - 训练端：``code/reward/relevance/train/train_relevance_rm.py`` 调用 ``build_model`` 组装模型，
    ``code/reward/relevance/trainer/relevance_rm_trainer.py`` 负责前向 ``forward_scores``、loss 计算与 ``best.pt`` 保存。
    注意 ``fusion_mode="max"`` 时不走 ``CarouselFusion.forward``，而是由 ``forward_scores`` 直接算
    ``cos(q, img).max(dim=-1)``（两者通过 ``fusion.mode`` 耦合）。
  - 推理端：``code/reward/relevance/inference/scorer.py`` 按 ckpt 记录的 ``mode`` / ``fusion_mode``
    调用 ``build_model`` 重建网络结构并加载权重，为 agent 图片路径的 relevance gate 提供打分。
  - 依赖：本地 ``HF_HOME`` 缓存中的 ``openai/clip-vit-large-patch14`` 权重（严格 ``local_files_only=True``）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_NAME = "openai/clip-vit-large-patch14"


class CarouselFusion(nn.Module):
    """将同一 carousel 的多张图像特征聚合为与每个 query 对应的相关性余弦分数。

    支持四种融合模式（与 ``relevance_rm_trainer.forward_scores`` 配合）：
      - ``max``  : 无参数 baseline；不在本类 ``forward`` 中执行，而由 ``forward_scores`` 直接做
                   ``cos(query, image).max(dim=-1)``（late interaction）。
      - ``mean`` : 无参数；对有效图向量做 masked mean 后 L2 归一化，再与 query 点积。
      - ``mlp``  : 拼接 ``[mean, max]``（``2*D``）过两层 MLP + LayerNorm + L2 归一化，与 query 点积。
      - ``attn`` : 以 query 为 Q、多张图像 token 为 K/V 做 1 层 cross-attention + FFN，
                   输出 query-conditioned 聚合向量，L2 归一化后与原 query 点积。

    参数：
      mode (str): 融合模式，取值 ``"max" | "mean" | "mlp" | "attn"``。
      dim (int): CLIP 投影特征维度 ``D``（CLIP-L/14 为 768）。
      hidden (int): MLP / FFN 隐层基准宽度，``0`` 表示与 ``dim`` 相同。
      dropout (float): 融合层内部 dropout 概率。
      n_heads (int): ``attn`` 模式的多头注意力头数（需整除 ``dim``）。
    """

    def __init__(self, mode, dim, hidden=0, dropout=0.1, n_heads=8):
        super().__init__()
        self.mode = mode
        hidden = hidden or dim
        if mode == "mlp":
            # 融合 mean-pool 与 max-pool 两路图统计量（拼接后维度 2*dim -> hidden -> dim）：
            # mean 保留整体视觉基调，max 保留最显著局部特征；激活使用 GELU、Dropout 位于
            # 激活之后（post-activation），输出再经 LayerNorm 稳住尺度（与已保存 ckpt 的键名绑定，顺序不能挪）。
            self.mlp = nn.Sequential(
                nn.Linear(dim * 2, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, dim))
            self.norm = nn.LayerNorm(dim)
        elif mode == "attn":
            # 单层 query-conditioned cross-attention 块：batch_first=True 约定输入形状为
            # [B*Nq, L, D] 而非 [L, B*Nq, D]，与 forward 里的 reshape/expand 形状契约直接绑定。
            # Post-LN 残差结构（norm1 接在 q + attn 后，norm2 接在 x + ffn(x) 后），FFN 升维至
            # 2*hidden 再降回 dim；这些子模块命名和顺序直接对应 ckpt state_dict，不能挪动。
            self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, hidden * 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden * 2, dim))
            self.norm2 = nn.LayerNorm(dim)
            self.dropout = nn.Dropout(dropout)

    def forward(self, q, img, image_mask):
        """计算 batch 内每个 (carousel, query) 对的融合余弦分数。

        参数：
          q (Tensor): L2 归一化的 query 文本特征，形状 ``[B, Nq, D]``。
          img (Tensor): L2 归一化的多图视觉特征，形状 ``[B, N_img, D]``。
          image_mask (Tensor): 图像有效位掩码，形状 ``[B, N_img]``，``True`` 表示真实图片，``False`` 表示 padding。

        返回：
          Tensor: 相关性余弦分数，形状 ``[B, Nq]``（值域 ``[-1, 1]``）。
          注：``mode="max"`` 不应调用此方法，会抛出 ``ValueError``。
        """
        if self.mode == "mean":
            # 按 image_mask 对真实图片做均值池化，分母 clamp(min=1.0) 防止全零 mask 除零，
            # 归一化后与 q 做逐 query 点积 -> [B, Nq]。
            m = image_mask.float().unsqueeze(-1)
            c = (img * m).sum(1) / m.sum(1).clamp(min=1.0)
            c = F.normalize(c, dim=-1)
            return torch.einsum("bqd,bd->bq", q, c)
        if self.mode == "mlp":
            # img 已做过 L2 归一化，每个坐标都在 [-1, 1] 内；padding 位置填 -1.0 可保证
            # max-pool 不会选到无效图（-1.0 是单位球坐标下界）。拼接 [mean, maxv] -> [B, 2D]，
            # 过 MLP + LayerNorm 后再次 L2 归一化，确保下游仍是余弦相似度尺度。
            m = image_mask.float().unsqueeze(-1)
            mean = (img * m).sum(1) / m.sum(1).clamp(min=1.0)
            maxv = img.masked_fill(~image_mask.unsqueeze(-1), -1.0).max(1).values
            c = self.norm(self.mlp(torch.cat([mean, maxv], dim=-1)))
            c = F.normalize(c, dim=-1)
            return torch.einsum("bqd,bd->bq", q, c)
        if self.mode == "attn":
            # 将 (B, Nq) 展平到 batch 维，使每个 query 独立作为长度为 1 的 Q 序列 [B*Nq, 1, D]
            # 去 attend 所属 carousel 的 N_img 个图像 token [B*Nq, N_img, D]。
            # key_padding_mask 按 PyTorch 约定 True 表示“忽略/屏蔽”，因此取 ~image_mask。
            b, nq, d = q.shape
            n = img.size(1)
            q_flat = q.reshape(b * nq, 1, d)
            k_flat = img.unsqueeze(1).expand(b, nq, n, d).reshape(b * nq, n, d)
            pad = ~image_mask.unsqueeze(1).expand(b, nq, n).reshape(b * nq, n)
            attn, _ = self.attn(q_flat, k_flat, k_flat, key_padding_mask=pad,
                                need_weights=False)
            x = self.norm1(q_flat + attn)
            x = self.norm2(x + self.ffn(x))
            # 恢复回 [B, Nq, D] 并做 L2 归一化，再与原始归一化 query 做逐元素内积得余弦分 [B, Nq]。
            c = F.normalize(x.reshape(b, nq, d), dim=-1)
            return (q * c).sum(-1)
        raise ValueError(f"unknown fusion mode: {self.mode}")


def build_model(mode, device, clip_name=CLIP_NAME, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                fusion_mode="max", fusion_hidden=0, fusion_dropout=0.1, fusion_heads=8):
    """构建离线 CLIP-L/14 主干、Processor 与 CarouselFusion 融合头并迁移至目标设备。

    参数：
      mode (str): 微调模式：``"lora"`` 在视觉+文本双塔的注意力与 FFN 线性层挂 LoRA；
        ``"full"`` 放开全量 CLIP 参数；其余值（如推理/仅训融合头）冻结全部 CLIP 参数。
      device (str | torch.device): 目标设备（如 ``"cuda"`` / ``"cpu"``）。
      clip_name (str): HuggingFace 本地缓存中的 CLIP 模型名或路径（强制离线加载）。
      lora_r / lora_alpha / lora_dropout: LoRA 秩、缩放系数与 dropout（仅 ``mode="lora"`` 生效）。
      fusion_mode / fusion_hidden / fusion_dropout / fusion_heads: 透传给 ``CarouselFusion``。

    返回：
      tuple[nn.Module, CLIPProcessor, CarouselFusion]: ``(model, processor, fusion)``。
    """
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(clip_name, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(clip_name, local_files_only=True)
    dim = model.config.projection_dim
    if mode == "lora":
        from peft import LoraConfig, get_peft_model
        # target_modules 覆盖 CLIP 视觉塔与文本塔全部自注意力投影（q/k/v/out_proj）及 FFN（fc1/fc2），
        # bias="none" 不微调偏置；保存 ckpt 时 trainer 仅抽取带 "lora_" 前缀的权重。
        cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            bias="none", target_modules=["q_proj", "k_proj", "v_proj",
                                         "out_proj", "fc1", "fc2"],
        )
        model = get_peft_model(model, cfg)
    elif mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = False
    model.to(device)
    fusion = CarouselFusion(fusion_mode, dim, fusion_hidden, fusion_dropout, fusion_heads).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    fusion_trainable = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    print(f"[model] mode={mode} clip={clip_name} fusion={fusion_mode} "
          f"trainable_clip={trainable/1e6:.1f}M trainable_fusion={fusion_trainable/1e6:.3f}M "
          f"total={total/1e6:.1f}M", flush=True)
    return model, processor, fusion
