# `code/reward/relevance/model/`

存放 Relevance 奖励模型的网络结构定义（CLIP 双塔 + LoRA 适配 + 多图融合头）。

## 文件清单

- `relevance_rm.py`：定义默认主干常量 `CLIP_NAME`、多图融合模块 `CarouselFusion` 以及模型工厂函数 `build_model()`。

## 1. 整体结构与类清单（`relevance_rm.py`）

- **主干网络**：默认加载 `CLIP_NAME = "openai/clip-vit-large-patch14"`（CLIP ViT-L/14，投影维度 `dim=768`），可通过 `--clip-name` 切换更大主干（如 `fusion` 实验中的 ViT-H/14）。
- **`CarouselFusion(mode, dim, hidden=0, dropout=0.1, n_heads=8)`**：将同一 carousel 的多张图像特征与 query 特征聚合为相关性 cosine 分数，支持 4 种模式：
  - `max`（无参数基线）：late interaction，直接在 trainer 中计算每张有效图与 query 的 cosine 并取最大值 `cos.max(dim=-1)`。
  - `mean`（无参数）：对有效图像特征做 L2 归一化均值池化后与 query 求点积 `einsum("bqd,bd->bq")`。
  - `mlp`：拼接有效图的 `mean` 与 `max`（`2*dim`），经两层线性层（`Linear(2*dim, hidden)` → `GELU` → `Dropout` → `Linear(hidden, dim)`）与 `LayerNorm(dim)` 映射回 `dim` 并 L2 归一化后与 query 求点积。
  - `attn`：以 query 为 Q、有效图像特征为 K/V 做单层 `nn.MultiheadAttention`（`key_padding_mask=~image_mask`），接残差、`LayerNorm` 与 2 层 FFN（隐层 `hidden*2`），输出归一化后与 query 求点积。
- **温度参数 `log_tau`**：在 `train_relevance_rm.py` 中创建的可学习标量（初值 `log(0.07)`），推理分数 `s = sigmoid(cos / tau)`，`tau` 在 `current_tau()` 中钳位至 `[0.02, 1.0]`。

## 2. LoRA vs 全参（`build_model`）

`build_model(mode, device, ...)` 根据 `mode` 决定参数可训练范围：

| 形态（`mode`） | 修改/解冻的层 | 可训练参数量级（ViT-L/14） | 显存与训练差异 |
|---|---|---|---|
| `lora` | 冻结 CLIP 原权重，仅向双塔注入 `peft.LoraConfig`（`target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]`，默认 `r=16, lora_alpha=32, lora_dropout=0.05, bias="none"`） | 约 7–8M（占 CLIP 总量 ~428M 的 ~2%） | 仅需为 LoRA 与 fusion 保存梯度及 AdamW 状态，显存低，默认 `lr=1e-4` |
| `full` | 解冻 CLIP 全部参数（`requires_grad=True`） | ~428M（全量 CLIP）+ fusion | 需保存全量参数梯度与优化器状态，显存高且对学习率敏感（脚本中用 `1e-5`/`2e-5`） |
| 其他值 | 冻结 CLIP 全部参数（仅训 fusion/`log_tau` 或基线评测） | 0（CLIP 部分） | 仅用于冻结基线对照 |

- **`CarouselFusion` 参数量**：`max`/`mean` 为 `0`；`dim=768` 时 `mlp` 约 `2.4M`，`attn` 约 `4.7M`。

## 3. Fusion 版与单一版输入差异

- 模型输入签名一致：均接收归一化后的 query 嵌入 `q (B, Nq, D)`、图像嵌入 `img (B, N_img, D)` 与有效图掩码 `image_mask (B, N_img)`。
- `max` 模式不经过 `CarouselFusion.forward()`，由 `forward_scores()` 直接计算 `(B, Nq, N_img)` 余弦矩阵，按 `~image_mask` 填 `-1.0` 后取最大值；`mean`/`mlp`/`attn` 则统一调用 `fusion(txt, img, image_mask)`。
- 无论哪种融合模式，`forward_scores()` 均会额外返回均值池化图像特征 `c_mean` 供 `hard_negative_loss` 使用。

## 4. 加载与使用方式

```python
from code.reward.relevance.model.relevance_rm import CLIP_NAME, CarouselFusion, build_model
```

- **训练**：由 `code.reward.relevance.train.train_relevance_rm` 调用 `build_model()`；保存时 `lora` 模式只写 `"lora_"` 键 + `fusion` + `tau`。
- **推理**：由 `code.reward.relevance.inference.scorer` 离线加载 `HF_HOME` 缓存中的 CLIP-L/14，按 ckpt 中的 `mode`/`fusion_mode` 重建模型并载入权重（`peft` 缺失时自动从 `/mnt/local/localcache00/pylibs_peft` 或 `tmp/env/pylibs/peft_py311` 补齐路径）。

## 5. 依赖权重与环境

- **HF 离线缓存**：`HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache`（内含 `openai/clip-vit-large-patch14` 及 `fusion` 实验使用的 ViT-H/14 权重）。
- **LoRA 依赖**：`mode="lora"` 依赖 `peft`；集群训练入口脚本在缺失时会自动安装到 `tmp/env/pylibs/peft_pyXY`（`--no-deps`，不覆盖镜像的 `torch`/`transformers`）。
- **默认加载模式**：推理 `scorer.py` 默认走离线本地缓存（`TRANSFORMERS_OFFLINE=1`、`HF_HUB_OFFLINE=1`），不访问外网。
