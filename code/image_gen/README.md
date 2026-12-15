# 图像生成模型调研与选型（Carousel Baseline）

> **目录说明**：本 area **无训练代码**（仅推理；FLUX 出图冻结）。
> - `inference/`：出图推理与 case 构建代码（`build_cases.py`、`flux2_encode_prompts.py`、`run_local_models.py`、`run_api_models.py`、`toapis_image.py`、`retry_deepseek.py`、`retry_h3_missing.py`）
> - `script/`：入口 shell 脚本（`*.sh`）与 MLX 作业配置（`mlx_config*.yaml`）
>
> **本地权重路径**（均位于 `tmp/models/`，由 `inference/run_local_models.py` 与 `inference/flux2_encode_prompts.py` 读取）：
> - `qwen-image-2.1`：`tmp/models/Qwen/Qwen-Image-2.1`
> - `qwen-image-edit`：`tmp/models/Qwen/Qwen-Image-Edit-2511`
> - `flux-2-dev`：`FLUX2_DEV_DIR` 环境变量，默认 `tmp/models/black-forest-labs/FLUX.2-dev`
> - `flux-3-klein`：`tmp/models/black-forest-labs/flux-3-image-klein`
>
> 更新时间：2026-11-12
> 目的：为「图文规划 Agent + 图像生成模型」baseline 生产链路做模型选型。输入是 `url_parse` 的商品事实 + `carousel_query` 的 query，输出是 1~5 张 9:16 的 carousel 图片。
> 结论会直接用于飞书文档 11 月 11 日「Step 1：搭建 Agent + image_gen model 的生成 pipeline」以及后续「每个组合产生 100 个 carousel」的实验。

---

## 0. 模型 Leaderboard（速查）

> **主排序 = Artificial Analysis `AA-Image-T2I v2.1` Elo**（2026-11-11 抓取）。这是目前唯一同时覆盖闭源/开源、同一投票池的统一口径，所以用它做倒排。
> `AA Edit` 是另一张独立榜（编辑能力），**不能和 T2I 分数混排**；GenEval / DPG / OneIG / HPSv3 是模型方自报，测试集和 judge 不完全一致，只作能力画像。
> `—` = 未公开 / 未上该榜 / 不适用；闭源模型大小未公开，部署成本写 API；开源模型给出**能跑起来**的 H100 80GB 下限。
> `单张 API 价` = 官方/第一方 list price 的 **1K、单张、非 batch** 近似价；`—（自部署 ~$x）` = 无第一方 API，按 H100 80GB $2.5/h、70% 利用率估算的自部署成本，不是云 API 报价。

### 0.1 主榜（按 AA T2I Elo 倒排）

| # | 模型 | 类型 | 发布 | 发布单位 | 模型大小 | 部署（H100） | 单张 API 价（1K） | AA T2I ↑ | AA Edit ↑ | GenEval ↑ | DPG ↑ | OneIG-EN ↑ | HPSv3 ↑ | 其他指标 / 备注 |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | GPT Image 2.6 Sunburst (max) | 闭源 | 2026-11 | OpenAI | 未公开 | —（API） | **$0.045–0.36**（low–high） | **1261** | **1209** | — | — | — | — | Arena T2I 1409 / 编辑 1476；16 参考图；4K |
| 2 | GPT Image 2.5 Sunburst (max) | 闭源 | 2026-09 | OpenAI | 未公开 | —（API） | $0.045–0.36（同 2.6 估） | 1229 | 1200 | — | — | — | — | 上一代旗舰；27–41s |
| 3 | GPT Image 2.6 Flare (max) | 闭源 | 2026-11 | OpenAI | 未公开 | —（API） | **$0.045–0.36**（low–high） | 1226 | 1206 | — | — | — | — | 速度优先；10–15s |
| 4 | GPT Image 2.5 Flare (max) | 闭源 | 2026-09 | OpenAI | 未公开 | —（API） | $0.045–0.36（同 2.6 估） | 1210 | 1183 | — | — | — | — | 上一代快速版 |
| 5 | GPT Image 2 (high) | 闭源 | 2026-04 | OpenAI | 未公开 | —（API） | $0.006–0.211（low–high） | 1190 | 1138 | — | — | — | — | 老一代；仍强 |
| 6 | Nano Banana 2.1 | 闭源 | 2026-10 | Google | 未公开 | —（API） | **$0.0336** | 1176 | 1152 | — | — | — | — | 官方 human Elo 1050；信息图事实性 0.521；14 参考图；4K |
| 7 | Grok Imagine Image 2.0 | 闭源 | 2026-08 | xAI | 未公开 | —（API） | $0.04–0.08（1K–2K） | 1168 | 1117 | — | — | — | — | 写实/风格化；产品一致性一般 |
| 8 | Nano Banana 2 | 闭源 | 2026-02 | Google | 未公开 | —（API） | ~$0.045–0.15 | 1143 | 1125 | — | — | — | — | 上一代；比 2.1 贵 |
| 9 | Seedream 5.5 | 闭源 | 2026-11 | ByteDance | 未公开 | —（API） | **~$0.02** | 1135 | 1159 | — | — | — | — | 官方文字严重损坏 0.4%；100 轮编辑；RGBA |
| 10 | Nano Banana Pro | 闭源 | 2025-11 | Google | 未公开 | —（API） | $0.134（1K/2K） | 1120 | ~1108 | — | — | — | — | 老 Pro；编辑强 |
| 11 | FLUX 3 Image | 闭源 | 2026-10 | BFL | 未公开 | —（API，ToAPIs 未上架） | $0.048 | 1115 | 1119 | — | — | — | — | 闭源大杯；Klein 是其 5.55B 开源版 |
| 12 | Seedream 5.0 Pro | 闭源 | 2026-07 | ByteDance | 未公开 | —（API） | $0.045–0.0675 | 1102 | 1129 | — | — | — | — | LMArena T2I ~1231；10 参考图；2K；40–60s |
| 13 | Qwen-Image 3.0 Pro | 闭源 | 2026-07 | Alibaba | 未公开 | —（API） | $0.04 | 1096 | 1085 | — | — | — | — | ~5s；6 图/次；无官方 benchmark |
| 14 | **Qwen-Image-2.1** | **开源** | 2026-09 | Alibaba | 7.1B DiT + 8B encoder（16.2B 管线） | **1 张**（2K 峰值 ~56.5GiB） | —（自部署 ~$0.002–0.004） | 1046 | 1084 | — | — | — | — | Qwen-Image-Bench 60.28；10 参考图；2K；RGBA；**研究许可（非商用）** |
| 15 | **FLUX 3 Image Klein** | **开源** | 2026-10 | BFL | 5.55B | **1 张**（INT8 可 8GB） | **$0.009**（BFL API）；自部署 ~$0.0015–0.003 | 1043 | 1069 | — | — | — | — | 无 GenEval/DPG；10 参考图；4K；**<$5M 可商用** |
| 16 | **FIBO 2.0** | **开源** | 2026-10 | Bria | 8.13B | **1 张** | $0.032–0.04（Bria/fal） | 1037 | **1086（开源编辑第一）** | — | — | — | — | JSON prompt；编辑 Turbo 4 步；CC BY-NC（非商用） |
| 17 | FLUX.2 [dev] | 开源 | 2025-11 | BFL | 32.2B + 24B encoder | **1 张 FP8 / 2 张 bf16** | —（自部署 ~$0.008） | 1000 | — | 0.87 | 87.6 | — | 9.28 | CVTG-2K 0.893；LongText EN 0.963；非商用 |
| 18 | Ming-Image 0.1 Design | 开源 | 2026-09 | Ant Group | 6.15B DiT（26.4B 全管线 / 52.9GB） | **1 张**（46–64GB 峰值） | —（自部署） | ~995 | — | — | — | — | — | AA UI/UX 1082（开源第一）；MIT；RGBA/拆层 |
| 19 | HunyuanImage 3.0 Instruct | 开源 | 2026-01 | Tencent | 80B MoE（13B 激活；HF 权重 83B） | **3 张（base）/ 8 张（Instruct）** | —（自部署） | 986 | — | — | — | — | — | SSAE/GSB；长 prompt；许可排除 EU/UK/KR |
| 20 | HiDream-O1-Image | 开源 | 2026-05 | HiDream | 8.8B | **1 张** | —（自部署） | 979 | — | **0.90** | **89.83** | — | **10.37** | 像素原生 UiT；MIT；编辑/故事板 |
| 21 | Z-Image Turbo | 开源 | 2025-12 | Alibaba | 6.15B | **1 张** | —（自部署 ~$0.002） | 936 | — | 0.823 | 84.9 | 0.528 | 8.35 | 8 步、亚秒级；**Apache 2.0** |
| 22 | Qwen-Image 20B | 开源 | 2025-08 | Alibaba | 20.4B | **1 张** | —（自部署） | 906 | — | 0.87（RL 0.91） | 88.32 | 0.539 | — | GEdit 7.56 / ImgEdit 4.27；**Apache 2.0** |
| 23 | GLM-Image | 开源 | 2026-01 | Z.ai | 6.9B | **1 张** | —（自部署） | 892 | — | — | — | — | — | MIT；轻量 |

### 0.2 未上 AA 主榜 / 编辑专用（补充）

| 模型 | 类型 | 发布 | 发布单位 | 模型大小 | 部署（H100） | 单张 API 价（1K） | 相关指标 | 备注 |
|---|---|---|---|---|---|---|---|---|
| **MiniMax H3-Image** | 开源 | 2026-11-11 | MiniMax | 33.1B DiT + Qwen3-VL 编码器（全管线 ~135GB） | **2 张 BF16（1K–2K）/ 3 张（4K）；INT8 可 1 张** | **$0.0218**（1K）/ **$0.0688**（4K） | 无官方 GenEval/DPG，未上 AA 图榜；厂商 P50：4K T2I 16.0s（Standard）/ 10.3s（Highspeed），4K 编辑 18.2s / 12.5s；1K 10.6s / 7.7s | 原生 16MP、6 步、16 参考图；License **排除 EU/US/UK/KR**，>$1M 或 Hosted 需授权 |
| Krea 2 Raw/Turbo | 开源 | 2026-06 | Krea | 12.8B | 1 张 | —（订阅/自部署） | 厂商称独立实验室 T2I #1；Turbo ~2s/2K | 社区许可（<$1M、<50 座） |
| Qwen-Image-Edit-2511 | 开源 | 2026 | Alibaba | 20.4B | 1 张 | —（自部署） | Lumenfall 编辑 ~1205；2509 GEdit 7.54 / ImgEdit 4.35 | Apache 2.0；编辑专精 |
| SD 3.5 Large | 开源 | 2024 | Stability | 8B | 1 张 | —（自部署） | GenEval 0.71 / DPG 83.38 | 老基线；LoRA 生态最全 |
| FLUX.2 [pro] / [flex] | 闭源 | 2025-11 | BFL | 未公开 | —（API） | $0.027（pro） | dev 同架构 GenEval 0.87 / DPG 87.6 | 闭源权重 ≠ dev |
| Midjourney | 闭源 | — | Midjourney | 未公开 | —（API） | 订阅制 | 无公开统一 benchmark | 艺术风格强；编辑/文字弱 |

> 说明：
> 1. AA 榜上还有 Ideogram 4.0（1026，开源）、MAI-Image-2.6/2.7（1150–1170，闭源）、Muse Image（1128，闭源）等；未列入是因为 ToAPIs 不可用或权重/许可未确认，不代表它们不存在。
> 2. 闭源厂商普遍不发布 GenEval/DPG；闭源的质量证据主要是 AA/Arena 第三方 Elo。开源模型里只有 Qwen-Image 20B、FLUX.2 [dev]、HiDream-O1、Z-Image、SD3.5 等公布了 GenEval/DPG；**MiniMax H3-Image 也没有公布 GenEval/DPG/OneIG**，目前只有厂商延迟数据和主观质量声明。
> 3. 价格是官方 list price 或第三方整理的近似值；ToAPIs `-official` 与非 official 可能走不同上游，**上线前用同一 prompt 做一次 A/B**。
> 4. ToAPIs 已上架 `minimax-h3-image`（`image-generation`）；本 baseline 的 H3-Image 结果走 ToAPIs relay，输出固定约 16MP。

### 0.3 结论先行

1. **闭源质量天花板仍是 GPT-Image 2.6 Sunburst**：Artificial Analysis（AA）T2I Elo 1261、编辑 Elo 1209，均为当前第一；缺点是慢、贵（1K 高画质约 $0.36/张）。
2. **闭源性价比首选 Nano Banana 2.1**：AA T2I 1176 / 编辑 1152，1K 约 $0.0336/张，支持 14 张参考图、4K、9:16，适合大批量生成和编辑。
3. **开源第一梯队是 Qwen-Image-2.1、FLUX 3 Image Klein、FIBO 2.0**：AA T2I 分别为 1046 / 1043 / 1037，编辑 1084 / 1069 / 1086。与闭源顶级差约 120~215 Elo：T2I 差距大，编辑差距相对小——**用「参考商品图 → 编辑/图生图」路线可以明显缩小差距**，纯文生图路线差距最大。
4. **自部署硬件门槛**：6~8B 级模型 1 张 H100 80GB 足够；Qwen-Image-2.1（16.2B 全管线）1 张 H100 可跑 2K（峰值 ~56.5GiB）；FLUX.2 [dev]（32B）建议 1 张 H100 + FP8 或 2 张 H100 bf16；HunyuanImage 3.0（83B MoE）官方要求 3 张 80GB（base）/ 8 张 80GB（Instruct），不适合作为 baseline。
5. **新开源 MiniMax H3-Image 是「16MP/4K 专用重型模型」**：33.1B DiT + 66.7GB Qwen3-VL 文本编码器，BF16 全管线约 135GB，**2 张 H100 起步、4K 建议 3 张**；6 步蒸馏、原生 16MP、最多 16 参考图。厂商只给了延迟（4K P50 16.0s / 10.3s），**没有 GenEval/DPG/AA 图榜**，且 license 排除 EU/US/UK/KR；除非明确需要 4K/16MP，否则不建议作为当前 1K carousel baseline。
6. **不要用纯文生图**：必须以 URL 解析出的商品主图/图库作为参考图做编辑或图生图，否则商品主体/细节不一致（badcase A1/A2）会大量出现。价格、折扣、CTA 等关键文字建议用 PIL/HTML 叠加，不交给图像模型渲染（避免 B4 文字乱码）。
7. **推荐 baseline 组合**：
   - 高质量闭源组合：`gpt-image-2.6-sunburst-official`（终稿）+ `gemini-nano-banana-2.1`（批量/编辑）+ `doubao-seedream-5-5`（低成本写实）。
   - 开源组合：`Qwen-Image-2.1`（主生成/编辑）+ `Qwen-Image-Edit-2511`（编辑兜底）+ `Z-Image-Turbo`（草稿/快速迭代）；商用发布需注意 Qwen-Image-2.1 是研究许可，正式商用可退回 Apache 2.0 的 Qwen-Image 20B / Edit-2511。
8. **单张 API 价跨度约 18 倍**：Seedream 5.5 `~$0.02` → Nano Banana 2.1 `$0.0336` → Qwen-Image 3.0 Pro `$0.04` → GPT-Image 2.6 高画质 `$0.36`；开源自部署约 `$0.002–0.008`，但要把工程/闲置成本算进去。预算敏感的大批量实验优先 Seedream 5.5 / Nano Banana 2.1；终稿再上 GPT-Image 2.6 Sunburst。MiniMax H3-Image 1K `$0.0218` 不贵，但 4K `$0.0688`/张，是「高分辨率税」而不是通用低价方案。

---

## 1. 任务与选型标准

### 1.1 Baseline pipeline

飞书 11 月 11 日「今日操作」拆出的四步：

```
Step 1  Agent + image_gen 生成 pipeline
        url_parse 商品事实 + carousel_query 的 query
        → 图文规划 Agent 产出分镜（1~5 张 9:16）
        → image_gen 逐张生成
        → carousel

Step 2  在 query 验证集上跑多个「Agent × image_gen」组合，每个组合 100 个 carousel
Step 3  用 DeepSeek API 给生成的 carousel 打 badcase label
Step 4  用 Qwen3-VL 预估，对比 Qwen3-VL 与 DeepSeek 的 badcase 打分效果
        差距小 → 直接使用；差距大 → 再产训练集微调
```

本文只负责 Step 1 中的 **image_gen 选型**，但会给出与 Agent 的接口契约，方便后续直接实现。

### 1.2 数据与输入输出契约

数据根目录（仓库内软链 `tmp/benchmark/`）：

```
tmp/benchmark/20261001_20261030_feed/
├── carousel_info/carousels.json          # 27,394 个 carousel：title、image_urls、external_url、类目、国家
├── carousel_query/
│   ├── carousel_query_gen_res.json       # 验证集 1,000 个 carousel，每个 4 档 × 5 条 query
│   └── carousel_query_gen_train_res.json # 训练集 26,394 个 carousel
└── url_parse/url_parse_res.json          # 5,307 个落地页：product JSON + images(caption/OCR/role)
```

**每个样本的输入**（建议 Agent 的输入 schema）：

```json
{
  "carousel_id": "7694668008500890888",
  "query": "running shoes for flat feet",
  "product": {
    "name": "...",
    "brand": "...",
    "category_path": ["..."],
    "description": "...",
    "selling_points": ["..."],
    "attributes": {"color": "...", "material": "..."},
    "price": {"amount": 89.9, "currency": "AUD", "discount": null}
  },
  "reference_images": [
    {"role": "main", "url": "https://...", "caption": "...", "ocr_text": "..."}
  ],
  "title": "广告 title",
  "country": "AU"
}
```

**Agent 输出**（建议的分镜 schema）：

```json
{
  "n_slides": 4,
  "aspect_ratio": "9:16",
  "slides": [
    {
      "idx": 1,
      "role": "hero",
      "brief": "商品正面主图，干净背景，突出主体",
      "reference_image_idxs": [0],
      "overlay_text": null,
      "gen_prompt": "studio product shot of ..., 9:16, soft light, no text"
    },
    {
      "idx": 3,
      "role": "benefit",
      "brief": "使用场景 + 卖点",
      "reference_image_idxs": [0, 2],
      "overlay_text": "Foldable in 3 seconds",
      "gen_prompt": "..."
    }
  ]
}
```

**输出**：`{carousel_id, query, images: [url/local path × 1~5], agent_meta, gen_model, cost, latency}`。

### 1.3 选型维度

针对 carousel 广告，按重要性排序：

| 维度 | 说明 | 对应 badcase 类型 |
|---|---|---|
| 商品一致性 | 参考商品图 → 生成图的主体、颜色、材质、logo、结构不能变 | A1/A2/A3/A4 |
| 参考图编辑能力 | 支持多参考图、局部编辑、多轮编辑不回退 | A1/A2/B1/B2 |
| 文字渲染 | 短英文/数字要准；长文案建议确定性叠加 | B4/C2 |
| 画面质量 | 物理合理、无畸形、无重复/拼接感 | B1/B2/B3/B5 |
| 9:16 与多图 | 原生支持竖版；一次生成 1~5 张 | — |
| 成本/延迟 | 每个组合 100 个 carousel，后续还要放大 | — |
| 许可 | 商用/研究限制，决定能否上线 | — |

---

## 2. 闭源模型（ToAPIs 中转）

ToAPIs 是 OpenAI 兼容网关，图像生成是**异步任务流**（不是同步返回）：

```bash
# 1) 创建任务
POST https://toapis.cn/v1/images/generations
{"model": "gpt-image-2.6-sunburst-official", "prompt": "...", "n": 1, "size": "9:16", "resolution": "1k"}

# 2) 轮询
GET https://toapis.cn/v1/images/generations/{id}
# 3) completed 后下载 result.data[i].url
```

注意：
- Base URL 用 `https://toapis.cn/v1`（本机 image-gen skill 的实测结论；`.com` 有时超时）。
- `size` 传比例（`1:1`/`3:2`/`16:9`/`9:16`/`3:4`），`resolution` 传 `1k`/`2k`/`4k`；不要传 `1536x1024` 像素值。
- `reference_images` 只接受公开 URL；本地商品图需要先上传图床/对象存储。
- 模型名带 `-official` 的通常走官方渠道；不带的后缀可能是第三方渠道，质量和计费可能不同，**上线前用同一 prompt 对比一次**。

### 2.1 当前 ToAPIs 可用的图像模型（2026-11-11 查询 `/v1/models`）

| 系列 | 模型 ID | 备注 |
|---|---|---|
| OpenAI GPT-Image | `gpt-image-2.6-sunburst-official`、`gpt-image-2.6-flare-official`、`gpt-image-2.6-sunburst`、`gpt-image-2.6-flare` | 2026-11-04 发布；Sunburst 质量优先，Flare 速度优先 |
| OpenAI 上一代 | `gpt-image-2.5-sunburst-official`、`gpt-image-2.5-flare-official`、`gpt-image-2-official`、`gpt-image-2-vip` | 2.5 仍可用，价格/稳定性可能更成熟 |
| Google Gemini Image | `gemini-nano-banana-2.1-official`、`gemini-3-pro-image-official`、`gemini-3.1-flash-image-official`、`gemini-3.1-flash-lite-image-official`、`gemini-2.5-flash-image-official` | Nano Banana 2.1 = 当前主推；Gemini 3 Pro Image = Nano Banana Pro |
| ByteDance Seedream | `doubao-seedream-5-5`、`doubao-seedream-5-0-pro`、`doubao-seedream-5-0`、`doubao-seedream-5-0-lite`、`doubao-seedream-4-5`、`doubao-seedream-4-0` | 5.5 于 2026-11-09 发布；写实/商品场景强 |
| Alibaba Qwen-Image | `qwen-image-3.0-pro`、`qwen-image-3.0` | 闭源，无权重；文字/信息图强，速度快 |
| Black Forest Labs FLUX | `flux-2-pro`、`flux-2-flex`、`flux-kontext-max`、`flux-kontext-pro` | FLUX.2 闭源 API；`flex` 可调步数 |
| xAI | `grok-image-2.0`、`grok-image` | 写实/风格化，产品一致性一般 |
| 其他 | `midjourney`、`vidu-image`、`happyhorse-1.1` | 艺术风格/特定场景，不建议做商品主链路 |

### 2.2 重点闭源模型

#### GPT-Image 2.6（Sunburst / Flare）

- **发布**：2026-11-04，OpenAI。只有两个变体，没有单独的 `gpt-image-2.6`。
- **定位**：Sunburst = 质量/编辑一致性优先；Flare = 速度优先（低画质可到 ~6s）。
- **能力**：T2I + 编辑；最多 **16 张参考图**；15 种比例（含 9:16）；1K/2K/4K；`quality` low/medium/high/xhigh/max；`complexity` low/medium/high；支持 mask/markup 编辑、透明背景、SVG/GIF 输出。参考图上限/比例清单来自 WaveSpeed、Replicate 等第三方整理，最终以 OpenAI 官方 `images/edits` 文档为准。
- **官方 benchmark**：OpenAI 未发布 GenEval/DPG 等表格。
- **第三方**：
  - AA-Image-T2I v2.1：Sunburst (max) **1261**（#1）、Flare (max) **1226**（#3）。
  - AA-Image-Editing v2.1：Sunburst (max) **1209**（#1）、Flare (max) **1206**（#2）。
  - Arena（Medium）2026-11-05：Sunburst T2I #2（1409 分）、编辑 #3（1476）；Flare T2I #4（1384）、编辑 #5（1462）。
- **价格**：$5/1M 文本输入、$8/1M 图像输入、$30/1M 图像输出；1K 图按 quality 约 $0.045（low）~ $0.36（high）；编辑另加 $0.015/张 + $0.015/参考图。
- **延迟**：Flare 1K medium ~13s；Sunburst 1K medium ~30s，高画质可到 45s+。
- **适合**：终稿、商品一致性要求高的主图/细节图、需要多轮编辑不回退的场景。
- **风险**：贵、慢；2.6 在 low/medium 档输出 token 显著增加（1K medium 约 1449 tokens vs 2.5 的 439），成本要按实际 token 核算。

#### Nano Banana 2.1（`gemini-nano-banana-2.1`）

- **发布**：2026-10-06/07，Google；模型卡称基于 Gemini 3.6 Flash。
- **能力**：T2I + 编辑；最多 **14 张参考图**（最多 4 人/10 个物体一致性）；1K/2K/4K；14 种比例（含 9:16）；mask/区域编辑、多轮对话编辑；thinking minimal/medium/high；可选 Google 搜索/图片 grounding。
- **官方 benchmark**：
  - 文生图 human Elo **1050**（NB2 990、NB Pro 935）。
  - 信息图事实性 **0.521**（NB2 0.179、Pro 0.265）。
  - 编辑分类 Elo：多人物一致性 1106、mask/ink 编辑 1049、商品一致性 1024±18、多参考编辑 1066±22。
  - 官方承认弱点：1K 小字会糊、人脸不完全一致、左右混淆。
- **第三方**：AA T2I **1176**（#6）、编辑 **1152**（#8）。
- **价格**：$0.0336/1K、$0.0504/2K、$0.0756/4K；约为 NB2 的一半。
- **延迟**：官方称 sub-20s；实测 1K ~15-20s。
- **适合**：**闭源性价比首选**；批量生成、商品参考图编辑、需要 4K 的终稿。
- **风险**：小字/长文本仍会出错，价格/折扣文字建议叠加。

#### Seedream 5.5 / 5.0 Pro

- **Seedream 5.5**：2026-11-09 发布。三大升级：100 轮编辑稳定（未编辑区域像素级保留）、原生 RGBA 透明输出、材质/文字更自然。官方称文字严重损坏率 0.4%、轻微 1.7%；GSB 写实图生图 +55.62%。AA T2I **1135**、编辑 **1159**（#6）。价格约 $0.02/1K，2K 约 ¥0.28/张；速度慢（1K ~40s）。
- **Seedream 5.0 Pro**：2026-07-08 发布。2K、最多 10 张参考图、点/套索/草图编辑、图层分离、10+ 语言原生文字。AA T2I **1102**、编辑 **1129**；LMArena T2I ~1231（#11）、单图编辑 #4、多图编辑 #2。价格 $0.045~0.0675/图；速度 40-60s。
- **适合**：写实商品场景、需要 RGBA 透明素材、多轮编辑；成本低。
- **风险**：慢；文字渲染在不同测试里结论相反（Arena 认为弱，部分 OCR 测试认为强），必须以自己的商品文案实测。

#### Qwen-Image 3.0 Pro（`qwen-image-3.0-pro`）

- **发布**：2026-07-21，Alibaba；**闭源，无权重、无官方 benchmark 表、无技术报告**。
- **能力**：T2I + 编辑；最长 4500 token prompt；12 语言、20+ 字体；~10px 小字；最大 2048²；一次最多 6 张；支持网页搜索辅助生成。
- **第三方**：AA T2I **1096**（#20）、编辑 **1085**；LMArena T2I ~1254（#10-11）；GenExam 93.7%、UltraText 88.3%。
- **价格**：$0.04/1K、$0.075/2K（Pro）；Standard $0.03/1K；编辑输入 $0.003/图。
- **延迟**：约 5s，是闭源里最快的之一。
- **适合**：文字/信息图密集的 carousel、需要快速迭代、中文/多语言。
- **风险**：闭源无权重；商品一致性不如 GPT/Nano Banana；图片输入编辑能力需实测。

#### FLUX.2 Pro / Flex（闭源 API）

- FLUX.2 系列闭源 API；`pro` 质量优先，`flex` 可调步数/价格。
- 官方（FLUX.2 [dev] 同架构）GenEval 0.87、DPG 87.6、HPSv3 9.28、LongText EN 0.963。
- 价格约 $0.027/图，延迟 ~9s。
- 适合：写实、商业摄影、玻璃/光线/材质；产品一致性中等。
- 注意：闭源 `pro/flex` 与开源 `FLUX.2 [dev]` 不是同一权重，benchmark 不能直接套用。

### 2.3 Benchmark 汇总

#### （a）统一口径：Artificial Analysis Elo（2026-11-11 抓取）

> AA 的 T2I / Editing 是两个独立榜单，Elo 不能跨榜单直接比；同榜单内可以比。

| 模型 | 类型 | AA T2I Elo | AA Editing Elo | 发布 |
|---|---|---:|---:|---|
| GPT Image 2.6 Sunburst (max) | 闭源 | **1261** | **1209** | 2026-11 |
| GPT Image 2.5 Sunburst (max) | 闭源 | 1229 | 1200 | 2026-09 |
| GPT Image 2.6 Flare (max) | 闭源 | 1226 | 1206 | 2026-11 |
| GPT Image 2.5 Flare (max) | 闭源 | 1210 | 1183 | 2026-09 |
| GPT Image 2 (high) | 闭源 | 1190 | 1138 | 2026-04 |
| Nano Banana 2.1 | 闭源 | 1176 | 1152 | 2026-10 |
| MAI-Image-2.6 | 闭源 | 1170 | 1150 | 2026-08 |
| Grok Imagine Image 2.0 | 闭源 | 1168 | 1117 | 2026-08 |
| Nano Banana 2 | 闭源 | 1143 | 1125 | 2026-02 |
| Seedream 5.5 | 闭源 | 1135 | 1159 | 2026-11 |
| Nano Banana Pro | 闭源 | 1120 | ~1108 | 2025-11 |
| FLUX 3 Image | 闭源 | 1115 | 1119 | 2026-10 |
| Seedream 5.0 Pro | 闭源 | 1102 | 1129 | 2026-07 |
| Qwen-Image-3.0-Pro | 闭源 | 1096 | 1085 | 2026-07 |
| **Qwen-Image-2.1** | **开源** | **1046** | **1084** | 2026-09 |
| **FLUX 3 Image Klein** | **开源** | **1043** | **1069** | 2026-10 |
| **Fibo 2.0** | **开源** | **1037** | **1086** | 2026-10 |
| Ideogram 4.0 Quality | 开源 | 1026 | — | 2026-06 |
| Ming-Image-0.1-Design | 开源 | ~995 | — | 2026-09 |
| FLUX.2 [dev] | 开源 | 1000（基准点） | — | 2025-11 |
| HunyuanImage 3.0 Instruct | 开源 | 986 | — | 2026-01 |
| HiDream-O1-Image | 开源 | 979 | — | 2026-05 |
| Z-Image Turbo | 开源 | 936 | — | 2025-12 |
| Qwen-Image (20B) | 开源 | 906 | — | 2025-08 |
| GLM-Image | 开源 | 892 | — | 2026-01 |

**读法**：
- 闭源顶级（1261/1209）→ 开源顶级（1046/1086）：T2I 差 **215 Elo**，编辑差 **123 Elo**。
- 说明「参考图编辑」比「纯文生图」更容易追平；我们的 pipeline 应尽量走编辑路线。
- Nano Banana 2.1 在闭源里性价比最好：T2I 只比 Sunburst 低 85 Elo，价格约 1/10。
- Seedream 5.5 的编辑 Elo（1159）高于 T2I（1135），说明它更偏「改图」而不是「凭空画」。

#### （b）官方/论文 benchmark（GenEval、DPG、OneIG、HPSv3、编辑）

> 这些是模型方自己报告的表格，**不是同一个测试集/同一个 judge**，只能做能力画像，不要跨表排名。

| 模型 | GenEval ↑ | DPG-Bench ↑ | OneIG-EN ↑ | HPSv3 ↑ | 编辑 benchmark | 备注 |
|---|---:|---:|---:|---:|---|---|
| FLUX.2 [dev] 32B | 0.87 | 87.6 | — | 9.28 | — | 官方；CVTG-2K 0.893、LongText EN 0.963 |
| HiDream-O1-Image 8B | **0.90** | **89.83** | — | **10.37** | — | 官方；像素原生 UiT，无 VAE |
| Z-Image Turbo 6.15B | 0.823 | 84.9 | 0.528 | 8.35 | — | 官方；8 步蒸馏 |
| Qwen-Image 20B | 0.87（RL 0.91） | 88.32 | 0.539 | — | GEdit 7.56 / ImgEdit 4.27 | 官方技术报告；OneIG-ZH 0.548 |
| Qwen-Image-2.1 7B+8B | 未公开 | 未公开 | 未公开 | — | Qwen-Image-Bench 60.28 | 官方只发 composite；第三方 GenEval 4/7（prompt 口径问题） |
| FLUX 3 Image Klein 5.55B | 未公开 | 未公开 | 未公开 | — | 厂商内部 Elo #1 open | 无 GenEval/DPG；AA 第三方式为准 |
| MiniMax H3-Image 33.1B | 未公开 | 未公开 | 未公开 | — | 未公开（只有延迟） | 官方发布无质量 benchmark；4K P50 16.0s / 10.3s |
| FIBO 2.0 8.13B | 未公开 | 未公开 | 未公开 | — | AA Editing 1086（#1 open） | JSON 结构化 prompt |
| Krea 2 12.8B | 未公开 | 未公开 | 未公开 | — | 厂商称独立实验室 #1 | 社区许可 |
| HunyuanImage 3.0 83B | 未公开 | 未公开 | 未公开 | — | SSAE / GSB 人工评测 | 官方不用 GenEval/DPG |
| SD 3.5 Large 8B | 0.71 | 83.38 | — | — | — | 老基线；LoRA 生态最全 |

**重要提醒**：
- GenEval/DPG 高 ≠ 广告图好用。它们主要测「对象/属性/数量/位置」，不测商品一致性、logo、材质、价格文字。
- Qwen-Image-2.1 的第三方实测出现「GenEval 4/7」，但作者 ablations 表明大部分是 prompt 格式问题（官方推荐 prompt rewriter），不是能力问题。**不要用单一 benchmark 否定模型**。
- 对 carousel 任务，最有信息量的是 **AA Editing Elo + 自己的 100 条商品一致性评测**，不是 GenEval。

#### （c）Arena / LMArena（补充）

| 模型 | 榜单 | 分数 | 备注 |
|---|---|---:|---|
| GPT-Image-2.6 Sunburst | Arena T2I (Medium) | 1409（#2） | 2026-11-05 |
| GPT-Image-2.6 Sunburst | Arena Editing (Medium) | 1476（#3） | 2026-11-05 |
| Nano Banana 2.1 | Arena T2I | 1325（#5） | 2026-11 快照 |
| Seedream 5.0 Pro | LMArena T2I | ~1231（#11） | 2026-07 |
| Qwen-Image 3.0 Pro | LMArena T2I | ~1254（#10-11） | 2026-08 |
| Qwen-Image-2.1 | AA open board | 1046（#1 open） | 2026-09 |

> Arena 与 LMArena、AA 是三套不同的投票池和归一化方式，分数不能混用。

### 2.4 价格/延迟对比（用于 100 carousel 预算）

按「1 个 carousel 平均 4 张图、每个组合 100 个 carousel = 400 张」估算：

| 模型 | 1K 单价 | 400 张成本 | 延迟/张 | 备注 |
|---|---:|---:|---:|---|
| GPT-Image 2.6 Sunburst | $0.045~0.36 | $18~144 | 30-45s | 高画质最贵 |
| GPT-Image 2.6 Flare | $0.045~0.36 | $18~144 | 10-15s | 低画质快 |
| GPT-Image 2.5 Sunburst | 同上 | 同上 | 27-41s | 成熟稳定 |
| Nano Banana 2.1 | $0.0336 | **$13.4** | 15-20s | 性价比最好 |
| Seedream 5.5 | ~$0.02 | **$8** | ~40s | 最便宜闭源之一 |
| Seedream 5.0 Pro | $0.045~0.0675 | $18~27 | 40-60s | 慢 |
| Qwen-Image 3.0 Pro | $0.04 | $16 | ~5s | 最快 |
| FLUX.2 Pro | ~$0.027 | $10.8 | ~9s | 写实 |
| 自部署 Qwen-Image-2.1 | ~$0.002~0.004 | **$0.8~1.6** | 2-5s（1K） | 不含工程/闲置成本 |
| 自部署 FLUX 3 Klein | ~$0.0015~0.003 | **$0.6~1.2** | 2-4s（1K） | 1 卡可多副本 |
| 自部署 FLUX.2 [dev] | ~$0.008 | **$3.2** | 10-20s | FP8/1 卡 |
| 自部署 HunyuanImage 3.0 | ~$0.05~0.07 | **$20~28** | 20-30s | 4 卡起 |

> 自部署成本按 H100 80GB 约 $2.5/小时、利用率 70% 估算；实际受 batch、步数、分辨率影响。闭源价格按官方 list price，ToAPIs 中转可能有折扣/加价，以控制台为准。

---

## 3. 开源模型

### 3.1 候选总表

> 参数/权重体积以 Hugging Face safetensors 元数据为准（2026-11-12 查询）；「H100 数」是**能跑起来**的推荐下限，不是吞吐最优配置。

| 模型 | 厂商/发布 | 参数 | 权重体积 (bf16) | License | 官方 benchmark | AA T2I/Edit | H100 80GB | 适合 |
|---|---|---|---:|---|---|---|---:|---|
| **Qwen-Image-2.1** | Alibaba / 2026-09 | 7.1B DiT + 8B Qwen3-VL = 16.2B 管线 | ~33 GB | Qwen Research（**非商用**） | Qwen-Image-Bench 60.28 | 1046 / 1084 | **1 张**（2K 峰值 ~56.5GiB） | 综合最强开源；文字、RGBA、10 参考图 |
| **MiniMax H3-Image** | MiniMax / 2026-11-11 | 33.1B DiT + Qwen3-VL 文本编码器 | **~135 GB**（DiT+VAE 68.65 + encoder 66.7） | MiniMax-H3-Image Community（**排除 EU/US/UK/KR；>$1M 或 Hosted 需授权**） | 未公布 GenEval/DPG；厂商 P50 4K 16.0s / 10.3s | 未上 AA 图榜 | **2 张 BF16（1K–2K）/ 3 张（4K）；INT8 1 张** | 原生 16MP、6 步、16 参考图；4K 专用 |
| **FLUX 3 Image Klein** | BFL / 2026-10 | 5.55B | 11.2 GB（FP8 5.6GB） | FLUX Kommunity（<$5M 年收入可商用） | 厂商内部 Elo #1 open | 1043 / 1069 | **1 张**（INT8 可 8GB） | 构图/写实/低显存；10 参考图、4K |
| **FIBO 2.0** | Bria / 2026-10 | 8.13B | 16.3 GB | CC BY-NC 4.0（**非商用**） | AA Editing 1086 #1 open | 1037 / 1086 | **1 张** | 编辑最强开源；JSON prompt；文字弱 |
| **FLUX.2 [dev]** | BFL / 2025-11 | 32.2B + 24B Mistral encoder | ~64GB + ~48GB | FLUX 非商用 | GenEval 0.87 / DPG 87.6 / HPSv3 9.28 | 1000 / — | **1 张 FP8** 或 **2 张 bf16** | 高分辨率、一致性；生态成熟 |
| **HiDream-O1-Image** | HiDream / 2026-05 | 8.8B | 17.6 GB | **MIT** | GenEval 0.90 / DPG 89.83 / HPSv3 10.37 | 979 / — | **1 张** | 像素原生、编辑/故事板；生态较小 |
| **Z-Image Turbo** | Alibaba / 2025-12 | 6.15B | 20.4 GB（bf16）/ 24.6 GB（F32） | **Apache 2.0** | GenEval 0.823 / DPG 84.9 | 936 / — | **1 张** | 8 步、亚秒级；草稿/快速迭代 |
| **Qwen-Image-Edit-2511** | Alibaba / 2026 | 20.4B | 40.9 GB | **Apache 2.0** | 2509: GEdit 7.54 / ImgEdit 4.35；2511 Lumenfall ~1205 | — | **1 张** | 编辑专精、多图参考；商用友好 |
| **Krea 2 Raw/Turbo** | Krea / 2026-06 | 12.8B | ~26 GB | Krea Community（<$1M、<50 座位） | 厂商称独立实验室 #1 | 未上 AA open 榜 | **1 张** | 审美/风格化；2s Turbo |
| **HunyuanImage 3.0** | Tencent / 2025-09（Instruct 2026-01） | 80B MoE（官方口径；HF 权重 83B，13B 激活） | ~166 GB | Tencent Community（**排除 EU/UK/KR**） | SSAE / GSB | 986 / — | **3 张（base）/ 8 张（Instruct）** | 长/复杂 prompt；成本高 |
| **GLM-Image** | Z.ai / 2026-01 | 6.9B | ~14 GB | **MIT** | — | 892 / — | **1 张** | 轻量；质量一般 |
| **Ming-Image-0.1-Design** | Ant Group / 2026-09 | 6.15B DiT（全长管线 26.4B/52.9GB） | ~53 GB repo | **MIT** | AA UI/UX 1082 #1 open | ~995 / — | **1 张 80GB**（46-64GB 峰值） | UI/海报/RGBA/拆层；不写实 |
| **Qwen-Image 20B** | Alibaba / 2025-08 | 20.4B | 40.9 GB | **Apache 2.0** | GenEval 0.87 / DPG 88.32 / OneIG 0.539 | 906 / — | **1 张** | Apache 商用、LoRA 生态；老一代 |
| **Qwen-Image-Edit-2509** | Alibaba / 2025-09 | 20.4B | 40.9 GB | **Apache 2.0** | GEdit 7.54 / ImgEdit 4.35 | — | **1 张** | 编辑；2511 的上一代 |
| **SD 3.5 Large** | Stability / 2024 | 8B | ~16 GB | Stability Community（<$1M） | GenEval 0.71 / DPG 83.38 | — | **1 张** | 老基线；LoRA 多，质量弱 |

### 3.2 重点开源模型详解

#### Qwen-Image-2.1（当前综合最强开源）

- **结构**：32 层 single-stream DiT（7.1B）+ Qwen3-VL 8B 文本/视觉编码器 + 64 通道 RGBA VAE，全管线约 16.2B / 33GB bf16。
- **能力**：T2I + 编辑统一；原生 2K（2048²）；原生透明 RGBA；最多 10 张参考图；支持圈选/涂鸦/独立 mask 局部编辑；人物/商品 identity 保持；文字排版强。
- **许可**：**Qwen Research License，非商用**。这一点很关键：如果后续要上线商用，需要换 Apache 2.0 的 Qwen-Image 20B / Edit-2511，或向阿里申请。
- **性能**：Diffusers 在单张 H100 上 2048² BF16 峰值 **56.5GiB**、耗时 **32.7s**；1024² 约 3-6s（vLLM-Omni/GB300 实测 3.28-4.49s，40 步）。Turbo 版 8 步（2026-10-09）。
- **benchmark**：官方只发 Qwen-Image-Bench composite **60.28**（称高于 Nano Banana 2.0 的 59.82、GPT Image 1.5 的 59.65）；没有 GenEval/DPG/OneIG 表格。第三方单卡实测 GenEval 4/7，但作者 ablations 表明主要是 prompt 格式问题（官方推荐 prompt rewriter）。
- **适合**：开源主生成模型；商品参考图编辑；需要透明背景/2K；文字较多的海报。
- **风险**：非商用许可；2K 显存接近 80GB 上限；社区 LoRA/quant 还不如 SD3.5/FLUX.2 丰富。

#### MiniMax H3-Image（33.1B，原生 16MP，2026-11 新开源）

- **定位/命名**：2026-11-11 开源，权重 `MiniMaxAI/MiniMax-H3-Image`，是 H3 omni 家族的**图像分支**（去掉 audio 层）。注意 `MiniMaxAI/MiniMax-H3` 是 omni/视频基座，不是本模型；ToAPIs 已上架 `minimax-h3-image`（`image-generation` endpoint），本 baseline 直接走 ToAPIs relay，也可走 MiniMax 官方 API 或自部署。
- **结构**：33.1B dense single-stream DiT（50 层、hidden 5376、56 heads、FFN 14336、3D multimodal RoPE）+ H3 的 Qwen3-VL 文本编码器（取第 50 层 hidden states，66.7GB）+ CNN encoder / 24 层 ViT decoder VAE（16× 下采样、24 latent channels）。DiT BF16 66.28GB + VAE 2.34GB，repo 68.65GB；**文本编码器不在 H3-Image repo**，需从 `MiniMaxAI/MiniMax-H3` 的 `text_encoder/` 另下 66.7GB，全管线约 **135GB**；可选 prompt expander PE 17.9GB（NVFP4）。
- **能力**：T2I + 编辑统一；原生 **16MP**，4096² 到 6272×2688（21:9），有效范围 4–20MP，无 upscaler；**6 步蒸馏、CFG=1、不支持 negative prompt**；最多 **16 张参考图**。
- **benchmark**：**没有 GenEval/DPG/OneIG/AA 图像 Elo**。官方发布只给了延迟 P50：1K T2I 10.6s Standard / 7.7s Highspeed；4K T2I **16.0s / 10.3s**；4K 编辑（1 输入图）18.2s / 12.5s；对比图里 Nano Banana 2.1 4K 约 50–51s。官方称 4K「10 秒级、最高 5× 于主流」，但**没有披露测量硬件、并发和第三方复现**，只能当厂商口径；这些是 MiniMax 服务端延迟（可能多卡/专用加速），**不能直接等同单张 H100 自部署延迟**。
- **早期反馈**：16MP 细节偏软、参考图人物相似度易丢、多参考编辑弱于 Qwen-Image-2.1（社区用户反馈，非受控评测）。这些恰好是商品图最关心的点，需自测。
- **部署**：BF16 全管线 ~135GB：1K–2K **至少 2×H100 80GB**（权重就占 135GB，余量很紧），4K **建议 3×H100**；INT8/FP8 量化后可 **1×H100**（社区 ComfyUI INT8 剪枝约 21GB DiT + 25.28GB encoder，约 46GB，但有质量损失）。官方示例的「one GPU」指 H200 141GB 级，H100 80GB 单卡放不下 135GB 权重。官方推荐 SGLang / vLLM-Omni / diffusers / LightX2V / ComfyUI；vLLM-Omni/SGLang 支持 Ulysses 序列并行（示例 4 卡）。
- **价格**：MiniMax API 按 token 计费，1K 约 **$0.0218**/张、4K 约 **$0.0688**/张（Standard）；Highspeed 4K 约 **$0.130**；4K 发布周 5 折到 2026-11-17。
- **许可**：MiniMax-H3-Image Community License；**Applicable Territory 明确排除 EU、UK、韩国、美国**；年化收入 >$1M 或对外提供 Hosted Service 需向 MiniMax 申请书面授权；商用界面需标注 “MiniMax-H3-Image”。不是 OSI 许可。
- **适合**：4K/16MP 海报、印刷、需要极致细节的单图；9:16 原生 **3072×5472**，对高分辨率 carousel 终稿有吸引力。**不适合**当前 768×1344 carousel baseline——算力/显存成本高、无第三方质量榜单、许可地域限制，1K 级 Qwen-Image-2.1 / FLUX 3 Klein 更划算。本 100-case baseline 的 5 个模型中**不含 H3-Image**；它是后续 4K 专项候选。
- **风险**：33B + 66.7GB encoder 的加载/服务工程复杂；6 步固定、无 negative prompt，控制手段少；社区量化版质量参差；许可对美欧英韩不可用。
- **ToAPIs 实测（2026-11-12）**：1K 版 **100/100** 出图，单张 30–60s。传 `size=768x1344` 时输出 **768×1344（本 baseline 用）**；传 `size=9:16` 时输出 **3072×5472（约 16MP）**，已另存为 `minimax_h3_image_16mp.png`。16 条参考图为 AVIF/WebP/GIF 或不可读的 case 通过公开图片代理转 JPEG 补了 8 条、回退纯 prompt 8 条。整体商品场景、品牌文字和 16MP 细节表现强，适合做 4K 专项对照。

#### FLUX 3 Image Klein（最实用的开源小模型）

- **结构**：5.55B DiT（BF16 11.2GB；FP8 5.6GB；INT8 可 8GB VRAM）。
- **能力**：T2I + 编辑 + 多参考（最多 10 张）；原生 4K；base 50 步 + 16 步蒸馏；官方还提供一个 9B prompt upsampler（`flux-3-image-klein-pup`，18.8GB BF16）默认开启——注意「8GB 能跑」只指生成器本身。
- **许可**：FLUX Kommunity License，年收入 <$5M 可免费商用；以上需商业授权。
- **benchmark**：BFL 内部评测称 open-weights #1（T2I/多参考/编辑），比 FLUX.2 [klein] 9B 高 +91 Elo T2I / +70 Elo 编辑，参数少 38%；但**没有 GenEval/DPG**，且是厂商自评。AA 第三方：T2I 1043 / 编辑 1069。
- **速度**：RTX 5090 约 4s/1MP；H100 上 1K 约 2-4s；1 张 H100 可跑多个副本。
- **适合**：**开源性价比首选**；低显存、快速迭代、草稿；商用门槛比 Qwen-Image-2.1 清晰。
- **风险**：没有权威 GenEval/DPG；prompt upsampler 额外占显存；4K 下速度下降。

#### FIBO 2.0（开源编辑第一）

- **结构**：8.13B，FLUX.2 VAE latent + Qwen3-VL-4B 文本编码器（压缩到 256-512 gist token）+ 44 层单流 DiT。
- **能力**：T2I + 编辑统一；Dev（50 步）用于生成/微调；Edit Turbo（4 步）专用于编辑；JSON 结构化 prompt（VGL）。
- **benchmark**：AA Editing **1086**（open #1，与 Qwen-Image-2.1 1083 统计打平）；AA T2I 1037。弱项是文字渲染/版式和组合推理。
- **许可**：CC BY-NC 4.0，**非商用**。
- **部署**：bf16 16GB，1 张 H100；4 步 Turbo 很快。
- **适合**：商品图编辑、局部重绘、需要结构化控制；不适合文字海报。
- **风险**：非商用；JSON prompt 需要适配；生态小于 FLUX/Qwen。

#### FLUX.2 [dev]（32B，老一代但生态成熟）

- **结构**：32.2B transformer + Mistral3 24B 文本编码器；BF16 全量约 112GB（transformer 64GB + encoder 48GB）。
- **能力**：T2I + 编辑 + 多参考；最高 4MP；50 步/guidance 4.0；一致性/高分辨率强。
- **benchmark**：官方 GenEval **0.87**、DPG **87.6**、HPSv3 **9.28**、CVTG-2K 0.893、LongText EN 0.963。
- **部署**：官方在 H100 上需 `--cpu_offloading True`；FP8 checkpoint ~32GB，可单卡 H100；BF16 建议 2 张 H100；4-bit ~18-20GB 可 4090。
- **许可**：FLUX 非商用。
- **适合**：需要成熟 diffusers/ComfyUI 生态、LoRA、高分辨率；作为 Qwen-Image-2.1 的备选。
- **风险**：32B 推理慢、显存大；非商用；比 2026 新模型老。

#### HiDream-O1-Image（MIT，像素原生）

- **结构**：8.8B Pixel-level Unified Transformer（UiT），无 VAE、无独立文本编码器，像素/文本/任务条件共享 token 空间；支持 T2I、编辑、subject-driven、故事板；最高 2048²。
- **benchmark**：官方 GenEval **0.90**、DPG **89.83**、HPSv3 **10.37**；AA T2I 979。
- **许可**：**MIT**（商用最友好之一）。
- **部署**：17.6GB bf16，1 张 H100。
- **适合**：需要 MIT 许可、编辑/故事板、像素级控制；研究/实验。
- **风险**：AA 偏好分不高（979），生态小；实际广告图效果需自测。

#### Z-Image Turbo（Apache 2.0，最快）

- **结构**：6.15B S3-DiT + Qwen3-4B 文本编码器；8 步 Decoupled-DMD 蒸馏。
- **benchmark**：GenEval **0.823**、DPG **84.9**、OneIG EN 0.528 / ZH 0.507、HPSv3 8.35；AA T2I 936。
- **许可**：**Apache 2.0**（商用最友好）。
- **部署**：bf16 20.4GB，1 张 H100；H800 上 1024px 亚秒级，5090 约 3.2s；1 卡可跑很多副本。
- **适合**：草稿、快速迭代、大规模候选初筛；不适合终稿/复杂文字。
- **风险**：质量低于第一梯队；编辑能力弱；复杂 prompt 需增强。

#### Qwen-Image-Edit-2511（Apache 2.0 编辑专精）

- **结构**：20.4B，Qwen-Image 编辑线最新版（2509 → 2511）。
- **能力**：指令编辑、多图参考、局部编辑；文字/商品一致性较好。
- **benchmark**：2509 的 GEdit **7.54**、ImgEdit **4.35**；2511 在 Lumenfall Arena 编辑约 1205-1230（#17 左右），第三方论文常作为开源编辑 baseline。
- **许可**：**Apache 2.0**（商用友好）。
- **部署**：bf16 40.9GB，1 张 H100 80GB；FP8/量化可降。
- **适合**：商品图编辑兜底、需要 Apache 许可的商用链路。
- **风险**：20B 推理比 7B 慢；不是 T2I 专用，纯生成不如 Qwen-Image-2.1。

#### Krea 2（审美/风格化）

- **结构**：12.8B dense DiT（28 层，width 6144）+ Qwen3-VL 文本编码器；Raw（微调基座）+ Turbo（8 步，~2s/2K）。
- **benchmark**：厂商称独立实验室 T2I #1、与 Nano Banana 持平、距 GPT Image 2 风格保真 ~0.14 分；AA open-weights 榜暂未收录（可能与其自定义许可有关，需以 AA 页面为准）。
- **许可**：Krea 2 Community License；年收入 <$1M 且 <50 座位可免费商用；否则需企业授权；强制内容过滤。
- **部署**：bf16 ~26GB，1 张 H100；FP8 10-12GB。
- **适合**：审美/风格化、快速 Turbo 出图；不适合严格商品一致性/文字。
- **风险**：非 OSI 许可；商品/文字能力未知。

#### HunyuanImage 3.0（80B MoE，重）

- **结构**：83B 总参数 / 13B 激活 MoE（64 experts），原生多模态自回归；权重 ~166GB。
- **benchmark**：官方用 SSAE（3500 关键点/12 类）和 GSB 人工评测，不用 GenEval/DPG；AA T2I 986。
- **许可**：Tencent Hunyuan Community License，**排除 EU/UK/韩国**。
- **部署**：官方 ≥3×80GB（base T2I）、≥8×80GB（Instruct/Distil）；Instruct-Distil 8 步，单 4090 W4A8 约 26s；社区 ComfyUI 可在 24GB 上 W4A8 流式跑，但 ~30s/图。
- **适合**：长/复杂 prompt、研究；不适合作为 baseline（成本太高）。
- **风险**：8 卡门槛；许可地域限制；生态不如 Qwen/FLUX。

#### Ming-Image-0.1-Design（UI/海报专用）

- **结构**：6.15B DiT，但全长管线约 26.4B / 52.9GB（含 34GB 多模态文本编码器 + 6.2GB connector）；加载峰值 46-64GiB。
- **benchmark**：AA UI/UX Design **1082**（#17/81，open #1）；AA T2I 995；layout/text rendering 均为 open 前列。
- **许可**：**MIT**。
- **能力**：UI 屏、dashboard、信息图、海报；原生 RGBA；Layer 版可拆 2-9 个可编辑图层。
- **部署**：1 张 H100 80GB；2048²/12 步/CFG 1。
- **适合**：信息图/海报型 carousel；不适合写实商品图。
- **风险**：写实能力弱；「6B」是 DiT，不是全管线；透明背景需要 trigger phrase 且不稳定。

### 3.3 H100 部署估算方法

**显存公式**（粗略）：

```
VRAM ≈ 权重 + 文本/视觉编码器 + VAE + 激活/注意力峰值 + 框架开销
bf16: 2 bytes/param；FP8: 1 byte；INT4: 0.5 byte
80GB 卡实际可用约 70-75GB（留 10-15% 余量）
```

**推荐配置**：

| 模型 | 权重 | 编码器/其他 | 推荐 H100 | 备注 |
|---|---:|---:|---:|---|
| Z-Image Turbo 6.15B | 12.3GB | ~8GB | 1 张 | 可跑 8-16 并发副本 |
| FLUX 3 Klein 5.55B | 11.1GB | 9B PUP 可选 18.8GB | 1 张 | 不开 PUP 可 8GB INT8 |
| FIBO 2.0 8.13B | 16.3GB | Qwen3-VL-4B ~8GB | 1 张 | Edit Turbo 4 步 |
| HiDream-O1 8.8B | 17.6GB | 无独立编码器 | 1 张 | 像素原生 |
| Qwen-Image-2.1 16.2B 管线 | 33GB | 含 8B 编码器 | 1 张 | 2K 峰值 56.5GiB，接近上限 |
| MiniMax H3-Image 33.1B | 66.3GB DiT + 2.3GB VAE | Qwen3-VL 编码器 66.7GB | **2 张 BF16（1K–2K）/ 3 张（4K）；INT8 1 张** | 全管线 ~135GB；6 步固定、CFG=1 |
| Qwen-Image-Edit-2511 20.4B | 40.9GB | 含编码器 | 1 张 | FP8 可降 |
| FLUX.2 [dev] 32.2B | 64.4GB | 24B encoder ~48GB | 1 张 FP8 / 2 张 bf16 | 官方 H100 需 CPU offload |
| HunyuanImage 3.0 83B | ~166GB | — | 3 张 base / 8 张 Instruct | W4A8 可 1 张但慢 |
| Ming-Image 全管线 26.4B | 52.9GB repo | 含 34GB encoder | 1 张 80GB | 峰值 46-64GiB |

**吞吐/成本经验值**（1K、20-40 步、单卡 H100、70% 利用率）：

| 模型规模 | 单图延迟 | 每小时张数 | GPU 成本/张（$2.5/h） |
|---|---:|---:|---:|
| 6-8B | 2-5s | 500-1200 | $0.002-0.005 |
| 16-20B | 5-10s | 250-500 | $0.005-0.010 |
| 32B | 10-20s | 120-250 | $0.010-0.021 |
| 80B MoE | 20-30s | 80-120 | $0.021-0.031 |

> 2K/4K 的算力约 1K 的 3-4 倍/9-16 倍，成本按比例上升。以上是规划值，实际必须用目标 prompt 在目标卡上 benchmark。

**量化/加速建议**：
- 6-8B：FP8/INT8 基本无损；INT4 可用于草稿。
- 20B：FP8 权重 + FP8 编码器；vLLM-Omni / SGLang 可提升并发。
- 32B：FP8 是单卡 H100 的关键；bf16 必须 2 卡或 CPU offload。
- 80B：W4A8 + 流式加载是单卡路线，但 ~30s/图，只适合实验。
- 通用：`torch.compile`、flash-attention、`num_inference_steps` 降到 8-20（蒸馏模型）、batch 推理、多副本装填。

### 3.4 开源模型的选择顺序（针对本项目）

1. **Qwen-Image-2.1**：综合质量最好、10 参考图、2K、RGBA、文字强；唯一硬伤是研究许可。适合作为**实验/数据生产**主力。
2. **FLUX 3 Klein**：质量接近、显存小、商用门槛清晰（<$5M），适合作为**商用 fallback / 草稿**。
3. **FIBO 2.0**：编辑最强，但非商用；适合做**编辑对照/难例**。
4. **Qwen-Image-Edit-2511**：Apache 2.0，编辑专精；适合**商用编辑兜底**。
5. **Z-Image Turbo**：Apache 2.0、极快；适合**大规模初筛/草稿**。
6. **FLUX.2 [dev]**：生态成熟、GenEval/DPG 好；适合**对照实验**，但 32B 成本高。
7. **HiDream-O1**：MIT、GenEval 0.90；适合**许可证友好的实验**，但 AA 偏好分低。
8. **HunyuanImage 3.0**：只建议做**长 prompt 对照**，不建议 baseline。
9. **MiniMax H3-Image**：只在明确需要 **4K/16MP**、能接受 2–3 张 H100 且许可地域允许时评估；当前 1K carousel 不建议，先把它当「4K 专项对照」。

---

## 4. 闭源 vs 开源：差距与取舍

### 4.1 质量差距

| 维度 | 闭源顶级 | 开源顶级 | 差距 | 对我们意味着 |
|---|---|---|---|---|
| T2I 审美/偏好 | GPT-Image 2.6 Sunburst 1261 | Qwen-Image-2.1 1046 | ~215 Elo | 纯文生图差距大，不适合作为主路线 |
| 编辑/参考一致性 | GPT-Image 2.6 Sunburst 1209 | FIBO 2.0 1086 / Qwen-Image-2.1 1084 | ~123 Elo | 编辑路线差距小，是开源可用的切入点 |
| 商品一致性 | GPT-Image 2.6（16 refs、重复编辑一致） | Qwen-Image-2.1（10 refs）/ FLUX 3 Klein（10 refs）/ MiniMax H3-Image（16 refs，但早期反馈 identity 易丢） | 中 | 需要用参考图 + 后验 DINO/CLIP 过滤 |
| 文字渲染 | GPT-Image 2.6 / Nano Banana 2.1 / Seedream 5.5 | Qwen-Image-2.1 / Qwen-Image 20B | 中 | 关键文字仍建议 PIL 叠加 |
| 9:16/多图 | 全部支持 | 全部支持 | 小 | 不是选型瓶颈 |
| 4K | GPT/Nano Banana/Seedream 5.5 | FLUX 3 Klein（4K）/ Qwen-Image-2.1（2K）/ **MiniMax H3-Image（原生 16MP）** | 中 | 1K/2K 足够 carousel；H3-Image 无第三方质量榜单 |

**结论**：开源不是「不能用」，而是「要用对路线」：
- 用**参考图编辑**（商品主图 → 场景图/细节图），而不是纯 prompt 凭空生成。
- 用**确定性文字叠加**，而不是让模型画价格/折扣。
- 用**后验过滤**（DINO/CLIP 商品一致性 + OCR 文字正确性 + Qwen3-VL badcase 判定）把 badcase 挡在上线前。
- 闭源负责**teacher/终稿/难例**，开源负责**规模化候选**。

### 4.2 成本差距

以 400 张（100 carousel × 4 图）为例：

| 方案 | 成本 | 相对 GPT-Image 2.6 高画质 |
|---|---:|---:|
| GPT-Image 2.6 Sunburst high | ~$144 | 1× |
| GPT-Image 2.6 Sunburst medium | ~$44（按 ~$0.11/张估） | 0.31× |
| Nano Banana 2.1 | ~$13.4 | 0.09× |
| Seedream 5.5 | ~$8 | 0.06× |
| Qwen-Image 3.0 Pro | ~$16 | 0.11× |
| MiniMax H3-Image 1K | ~$8.7 | 0.06× |
| MiniMax H3-Image 4K | ~$27.5 | 0.19× |
| 自部署 Qwen-Image-2.1 | ~$1-2 | 0.007-0.014× |
| 自部署 FLUX 3 Klein | ~$0.6-1.2 | 0.004-0.008× |

**但自部署有隐性成本**：GPU 闲置、模型下载/环境、推理服务开发、监控、故障恢复、许可合规。按 1 张 H100 月租 ~$1800 估算，只有当月产量 > ~5-10 万张时，自部署才明显比 Nano Banana 2.1 便宜；如果只是每个组合 100 个 carousel 的实验，**先用闭源 API 更快**。

### 4.3 推荐策略

```
阶段 1（现在，baseline 验证）：
  闭源 API 为主，快速跑通 Agent × image_gen 组合，拿到 100 carousel/组合的对比数据。
  主用 Nano Banana 2.1（性价比）+ GPT-Image 2.6 Sunburst（终稿/上限）+ Seedream 5.5（写实/低成本）。

阶段 2（数据放大/SFT 数据生产）：
  自部署 Qwen-Image-2.1（实验）/ FLUX 3 Klein（商用）跑大批量候选；
  闭源模型只做 teacher 打标/难例复核。

阶段 3（上线）：
  商用许可优先：FLUX 3 Klein（<$5M）或 Qwen-Image-Edit-2511（Apache 2.0）；
  闭源保留高价值终稿；用 reward model + 规则做 gate。
```

---

## 5. Baseline 组合建议（对应 Step 1/2）

### 5.1 Agent 侧

建议把 Agent 拆成「规划」和「生成」两段，避免一个模型同时做分镜和画图：

```
规划 Agent（文本 LLM：DeepSeek-V4 / GPT-5.x / Claude）
  输入：product JSON + query + title + 参考图 caption/OCR
  输出：1~5 张分镜 JSON（role、brief、reference_image_idxs、overlay_text、gen_prompt）
       + 每张的 negative prompt / 风格 token
生成
  逐张调用 image_gen（参考图 + prompt）
后处理
  关键文字用 PIL/HTML 叠加；统一裁切 9:16；可选超分
质检
  DINO/CLIP 商品一致性、OCR 文字、Qwen3-VL badcase 预判
```

**分镜模板**（1~5 张，按 query 意图选择）：
- 1 张：hero（商品主体 + query 核心词）。
- 2 张：hero + benefit/detail。
- 3 张：hero + detail + scene。
- 4 张：hero + detail + scene + social proof/CTA。
- 5 张：hero + detail ×2 + scene + CTA。

**关键原则**：
- 每张都必须带至少 1 张商品参考图（`reference_image_idxs` 非空），否则 A1/A2 风险高。
- 价格/折扣/CTA 文字放 `overlay_text`，不写进 `gen_prompt`。
- 同一 carousel 的所有 slide 共享风格 token（背景色、光线、字体风格），减少 B6 风格不统一。

### 5.2 图像模型组合矩阵

| 组合 | Agent | image_gen | 目的 | 预算/100 carousel |
|---|---|---|---|---:|
| A 高质量闭源 | GPT-5.x / DeepSeek-V4 | `gpt-image-2.6-sunburst-official` | 质量上限、终稿基线 | $44-144 |
| B 性价比闭源 | 同上 | `gemini-nano-banana-2.1-official` | 批量主力、编辑一致性 | ~$13 |
| C 写实低成本 | 同上 | `doubao-seedream-5-5` | 写实商品场景、RGBA | ~$8 |
| D 快速文字 | 同上 | `qwen-image-3.0-pro` | 信息图/文字密集、快速迭代 | ~$16 |
| E 开源主力 | 同上 | 自部署 `Qwen-Image-2.1` | 成本、可控、数据生产 | ~$1-2 + 工程 |
| F 开源商用 | 同上 | 自部署 `FLUX 3 Klein` + `Qwen-Image-Edit-2511` | 商用许可、编辑兜底 | ~$1-3 + 工程 |
| G 快速草稿 | 同上 | 自部署 `Z-Image Turbo` | 大量初筛、分镜验证 | <$1 + 工程 |
| H 4K 专项 | 同上 | MiniMax `H3-Image` API 或自部署 | 4K/16MP 终稿、印刷对照 | ~$27.5（API 4K）/ 2–3 张 H100（自部署） |

**建议先跑 A/B/C/E 四个组合**：A 看上限，B 看性价比，C 看写实，E 看开源可行性。每个组合 100 个 carousel，用同一批 query 验证集（1,000 个里抽 100 个，按 l2 类目分层），保证可比。

### 5.3 评测指标（Step 3/4 用）

| 指标 | 定义 | 目标 |
|---|---|---|
| 商品一致性 | DINOv2/CLIP 相似度（生成图 vs URL 主图）；人工/LLM 判定主体是否一致 | 主体一致率 ≥95%；细节一致率 ≥85% |
| 文字正确率 | OCR 生成图文字 vs 期望 overlay；字符错误率 CER | CER ≤5%（关键价格/折扣 0） |
| badcase 率 | DeepSeek/Qwen3-VL 按 A/B/C/D 类判定 | S0/S1 率 ≤10%（baseline 先看相对值） |
| query 相关性 | 生成 carousel vs query（复用相关性模型/LLM） | 不低于原 carousel 的相关性分布 |
| 审美 | HPSv3 / 人工偏好 | 不低于对照 |
| 多样性 | 5 张图的 embedding 距离/场景差异 | 避免 B5 重复 |
| 成本/延迟 | 每 carousel 的 $ 和秒 | 满足预算 |

**验收线（baseline 阶段）**：
- 每个组合必须 100/100 成功产出 1~5 张 9:16 图，无空图/坏图。
- 商品主体一致率 ≥90%（baseline 先宽松，后续收紧）。
- 关键文字（价格/折扣/品牌）错误率 = 0（用叠加保证）。
- 单 carousel 成本 < $0.5（闭源）/ < $0.05（自部署，不含工程）。
- 人工抽检 30 个 carousel，S0/S1 badcase ≤15%。

---

## 6. 风险与注意事项

1. **许可风险**：Qwen-Image-2.1（研究许可）、FIBO 2.0（CC BY-NC）、FLUX.2 [dev]（非商用）、Krea 2（<$1M/<50 座）、Hunyuan（排除 EU/UK/KR）、**MiniMax H3-Image（排除 EU/US/UK/KR；>$1M 或 Hosted 需授权）**。如果项目要商用，优先 Apache 2.0（Qwen-Image 20B/Edit-2511、Z-Image）或 MIT（HiDream、GLM、Ming），或 FLUX 3 Klein（<$5M）。
2. **ToAPIs 渠道差异**：`-official` 与非 official 可能走不同上游，质量/价格/限流不同；同一 prompt 做一次 A/B，固定渠道后再放量。
3. **模型版本漂移**：闭源模型会静默更新；实验记录必须写 `model_id + 日期 + 参数`，否则无法复现。
4. **参考图版权**：URL 解析出的商品图/落地页图片用于生成时，注意版权和平台政策；生成图不要复刻真实人物/品牌 logo 到未授权场景。
5. **9:16 实测**：虽然主流模型都声称支持 9:16，但不同模型对 9:16 的构图能力不同（容易把商品放太小/裁切）；上线前用 20 条真实商品 prompt 实测。
6. **文字渲染**：即使 GPT-Image 2.6 也有小字错误；价格/折扣/法规断言必须用确定性叠加 + OCR 校验。
7. **多图一致性**：逐张生成容易出现风格/光线/商品角度不一致；建议同一 carousel 用同一参考图 + 固定风格 token + 固定 seed（若 API 支持），或先生成 hero 再用编辑模型派生其他 slide。
8. **benchmark 不是终点**：AA/LMArena 是大众偏好，不等于广告转化；最终要用 Step 3/4 的 badcase 率和下游 CTR 验证。

---

## 7. 参考

### 官方/模型卡
- OpenAI GPT-Image 2.6 API 文档 / 发布信息：<https://developers.openai.com/api/reference/resources/images/methods/edit>
- Google Nano Banana 2.1 模型卡：<https://ai.google.dev/gemini-api/docs/models/gemini-nano-banana-2.1>
- ByteDance Seedream 5.5 发布：<https://seed.bytedance.com/zh/blog/more-realistic-images-more-stable-editing-across-100-rounds-introducing-seedream-5-5>
- Qwen-Image-2.1 HF：<https://huggingface.co/Qwen/Qwen-Image-2.1>
- Qwen-Image 技术报告：<https://arxiv.org/abs/2508.02324>
- FLUX.2 [dev] HF：<https://huggingface.co/black-forest-labs/FLUX.2-dev>
- FLUX 3 Image Klein：<https://bfl.ai/blog/flux-3-image-klein>
- Z-Image Turbo HF：<https://huggingface.co/Tongyi-MAI/Z-Image-Turbo>
- HunyuanImage 3.0 GitHub：<https://github.com/Tencent-Hunyuan/HunyuanImage-3.0>
- HiDream-O1-Image GitHub：<https://github.com/HiDream-ai/HiDream-O1-Image>
- FIBO 2.0 HF：<https://huggingface.co/briaai/Fibo-2.0-dev>
- Krea 2：<https://huggingface.co/krea/Krea-2-Raw>
- Ming-Image HF：<https://huggingface.co/inclusionAI/Ming-Image-0.1-Design>
- GLM-Image HF：<https://huggingface.co/zai-org/GLM-Image>
- Qwen-Image-Edit-2511 HF：<https://huggingface.co/Qwen/Qwen-Image-Edit-2511>
- MiniMax H3-Image HF：<https://huggingface.co/MiniMaxAI/MiniMax-H3-Image>
- MiniMax H3-Image GitHub：<https://github.com/MiniMax-AI/MiniMax-H3-Image>
- MiniMax H3-Image 发布博客：<https://www.minimax.io/blog/minimax-h3-image>
- MiniMax H3-Image 部署（SGLang cookbook）：<https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3-Image>
- MiniMax H3-Image 部署（vLLM-Omni recipe）：<https://recipes.vllm.ai/MiniMaxAI/MiniMax-H3-Image>
- MiniMax H3-Image ComfyUI 教程：<https://docs.comfy.org/tutorials/image/minimax/minimax-h3-image>
- MiniMax H3-Image API 价格/显存分析（第三方）：<https://aireiter.com/zh/blog/minimax-h3-image-api-pricing-review>

### Benchmark/榜单
- Artificial Analysis T2I：<https://artificialanalysis.ai/image/leaderboard/text-to-image>
- Artificial Analysis Editing：<https://artificialanalysis.ai/image/leaderboard/editing>
- Artificial Analysis Open Weights：<https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights>
- LMArena：<https://lmarena.ai/>
- GenEval / DPG-Bench / OneIG-Bench：见各模型技术报告

### 本仓库相关
- 数据说明：`tmp/benchmark/20261001_20261030_feed/README.md`
- Query 生成：`tmp/benchmark/20261001_20261030_feed/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/README.md`
- URL 解析：`tmp/benchmark/20261001_20261030_feed/feature/20261105_url_parse_deepseek-v4.1-flash+gemini-3.6-flash/README.md`
- Badcase 定义：飞书文档 11 月 5 日小节「badcase reward 模型方案」
- ToAPIs 图像生成调用方式：本机 `image-gen` skill（`POST /v1/images/generations` + 轮询）

---

## 附录 A：ToAPIs 当前图像模型清单（2026-11-11）

从 `GET https://toapis.com/v1/models` 拉取，筛出图像相关：

```
gpt-image-2, gpt-image-2-official, gpt-image-2-vip
gpt-image-2.5-flare, gpt-image-2.5-flare-official
gpt-image-2.5-sunburst, gpt-image-2.5-sunburst-official
gpt-image-2.6-flare, gpt-image-2.6-flare-official
gpt-image-2.6-sunburst, gpt-image-2.6-sunburst-official
gemini-2.5-flash-image-official
gemini-3-pro-image-official / gemini-3-pro-image-preview
gemini-3.1-flash-image-official / gemini-3.1-flash-image-preview
gemini-3.1-flash-lite-image-official
gemini-nano-banana-2.1, gemini-nano-banana-2.1-official
doubao-seedream-4-0, doubao-seedream-4-5, doubao-seedream-5-0,
doubao-seedream-5-0-lite, doubao-seedream-5-0-pro, doubao-seedream-5-5
flux-2-flex, flux-2-pro, flux-kontext-max, flux-kontext-pro
qwen-image-3.0, qwen-image-3.0-pro
minimax-h3-image
grok-image, grok-image-2.0
midjourney
vidu-image
```

> `minimax-h3-image` 已出现在 ToAPIs 图像清单中（`image-generation`）；也可走 MiniMax 官方 API（`platform.minimax.io`）或自部署。

## 附录 B：benchmark 名词

| 名词 | 测什么 | 怎么读 |
|---|---|---|
| GenEval | 单/双物体、计数、颜色、位置、属性绑定 | 0-1，越高越好；不测商品一致性 |
| DPG-Bench | 密集长 prompt 的语义对齐 | 0-100；对复杂 prompt 更敏感 |
| OneIG-Bench | 对齐、文字、推理、风格、多样性 | 0-1；分 EN/ZH |
| HPSv3 | 人类偏好（美学/质量） | 越高越好；与广告转化不直接相关 |
| GEdit-Bench / ImgEdit | 指令编辑正确性/保真度 | 0-10 / 0-5；编辑模型专用 |
| AA-Image-T2I / Editing | 盲测人类偏好 Elo | 同榜单内可比；跨榜单不可比 |
| LMArena | 盲测偏好 Elo | 同上 |

## 附录 C：Baseline 生成链路（2026-11-11 已落地的脚本）

| 脚本 | 作用 |
|---|---|
| `code/image_gen/inference/build_cases.py` | 从 1,000 验证 carousel + url_parse 选 100 个 case；DeepSeek 选 2 张参考图 + 写英文 9:16 prompt；下载参考图/原 carousel 首图 |
| `code/image_gen/inference/retry_deepseek.py` | 对 fallback prompt 做并行重试（`max_tokens=4000`） |
| `code/image_gen/inference/toapis_image.py` | ToAPIs 异步图像客户端，支持 `reference_images`、9:16 |
| `code/image_gen/inference/run_api_models.py` | 跑 `gpt-image-2.6-sunburst-official` / `gemini-nano-banana-2.1` / `minimax-h3-image` |
| `code/image_gen/inference/run_local_models.py` | 跑 Qwen-Image-2.1 / Qwen-Image-Edit-2511 / FLUX.2 [dev] / FLUX 3 Klein |
| `code/image_gen/script/infer_imagegen.sh` | arnold/merlin 1×H100 推理入口（心跳、keepalive、diag-first） |
| `code/image_gen/script/mlx_config.yaml` | `mlx job submitv2` 任务配置 |

数据与产物：`tmp/output/20261111_045200_image_gen_baseline_flux-gemini/`（`cases.json` + `images/` + `outputs/`，详见该目录 README）。
可视化：`webs/data-vis` → Dataset → 「单图生成对比」子页。

## 附录 D：下一步 TODO

- [ ] 用 20 条真实商品 prompt 在 ToAPIs 上实测 GPT-Image 2.6 / Nano Banana 2.1 / Seedream 5.5 / Qwen-Image 3.0，记录 9:16 构图、文字、商品一致性。
- [ ] 自部署 Qwen-Image-2.1 + FLUX 3 Klein，跑同一批 prompt，对比 AA 分数与实际体感。
- [ ] 如需 4K/16MP：用 MiniMax H3-Image 在 20 条商品图上做 4K 专项对比（先确认许可地域/商用授权）。
- [ ] 实现 Agent 分镜 schema + 参考图选择 + 文字叠加 + 后验过滤。
- [ ] 在 100 个验证集 carousel 上跑 A/B/C/E 四组，产出 Step 3 的 DeepSeek label。
- [ ] 根据 Step 4 的 Qwen3-VL vs DeepSeek 对比结果，决定是否训练 badcase reward model。
