# Badcase Reward Model — 推理

> 本 area 无训练代码，推理直接用 27B。

按 2026-11-05 方案实现的 badcase 评估推理代码（暂不含训练）。输入是
`url_parse` 的商品事实 + 参考商品图，以及待审核的生成 carousel 图片；输出
`badcase_list`、`reason`、`score`。三路后端可互换：

| backend | 说明 |
|-|-|
| `deepseek` | DeepSeek flash，走 ToAPIs OpenAI 兼容接口 |
| `gemini` | Gemini 3.6 flash，同一接口；作为一致性评估的参照 |
| `qwen` | 自部署 Qwen3.8-27B（原生多模态，transformers） |

## 文件

| 文件 | 作用 |
|-|-|
| `rubric.py` | badcase 类型表、判定 prompt、分数规则、输出解析 |
| `backends.py` | DeepSeek / Gemini API 后端 + Qwen3.8-27B 本地后端 |
| `run_eval.py` | 批量推理入口；JSONL 断点续跑，最终写 `<backend>.json` |
| `evaluate.py` | Qwen / DeepSeek 对 Gemini 的 badcase 类型一致性 + score L1 |
| `normalize_results.py` | 把已有结果统一成 `badcase_list=中文名` + `badcase_codes=code` |
| `scripts/infer_badcase_qwen_worker.sh` | 在 workspace GPU worker 上跑 Qwen |

## Badcase 类型

按飞书文档 11-05 方案：

- **A 商品不一致**：A1 主体不一致、A2 细节不一致、A3 商品缺失/不可辨认、A4 数量/组合不符
- **B 图片本身缺陷**：B1 物理/结构错误、B2 外观形变/商品畸形、B3 图像质量差、B4 文字乱码、B5 重复/拼接、B6 版式/风格
- **C 图文/事实不一致**：C1 卖点/功能无依据、C2 价格/促销错误、C3 品牌/授权错误、C4 产地/材质/规格错误
- **D 合规/安全**：D1 违禁/敏感内容、D2 侵权/肖像、D3 误导性对比/医疗断言
- **E query 相关性**：不归本模型，由相关性 RM 负责

极端类型（出现即 0 分）：`A1 B1 B2 C2 C3 D1 D2 D3`。其余为非极端类型。

## 分数规则

模型先输出 `badcase_list`，最终分数由 `rubric.compute_score` 确定性计算：

```
有极端类型          -> 0.0
否则                -> max(0, 1 - 0.1 × 非极端类型数)   # 类型去重
没有 badcase        -> 1.0
```

模型自己输出的 `score` 保留在 `model_score` 字段；若与规则分数不一致，
`score_rule_adjusted=true`，最终 `score` 以规则为准。这样三路后端可比。

## 输入 / 输出

输入数据（单图生成对比）：
`tmp/output/20261111_045200_image_gen_baseline_flux-gemini/`

- `cases.json`：100 个 case，含 `product`（url_parse 商品事实）、
  `reference_images[].local_path`、`prompt`、`overlay_text`、`query`
- `outputs/<carousel_id>/<gen_model>.png`：已生成的候选图

默认评估页面上的全部模型（`--gen-models` 不传时）：
`original`（原始 carousel 第一张）、`gpt_image_2_6_sunburst`、
`nano_banana_2_1`、`minimax_h3_image`、`qwen_image_2_1`、
`qwen_image_edit_2511`、`flux_3_klein`、`flux_2_dev`。
没有图片的模型会自动跳过；`original` 读取
`images/<carousel_id>/carousel_0.jpg`。

输出：`badcase_eval/<backend>.json`。`badcase_list` 给人看，使用中文类型名；
`badcase_codes` 是机器可读的 taxonomy code（一致性评估用）；`reason` 里的
code 也会在落盘前替换成中文名。

```json
{
  "meta": {"backend": "deepseek", "model": "deepseek-flash", "n_items": 277, ...},
  "items": [{
    "key": "7688059691871571231:qwen_image_2_1",
    "carousel_id": "...",
    "gen_model": "qwen_image_2_1",
    "badcase_list": ["细节不一致", "文字乱码/错误"],
    "badcase_codes": ["A2", "B4"],
    "extreme": false,
    "score": 0.8,
    "model_score": 0.8,
    "reason": "……",
    "evidence": [{"type": "A2", "ref": "...", "obs": "..."}]
  }]
}
```

## 运行

```bash
# DeepSeek flash（8 并发）
python3 -m code.reward.badcase.inference.run_eval --backend deepseek --workers 8

# Gemini 3.6 flash（生成评估 + 一致性参照）
python3 -m code.reward.badcase.inference.run_eval --backend gemini --workers 8

# Qwen3.8-27B（先 smoke 1 条，再全量；worker 上跑）
mlx worker login 1174954 -- bash -lc \
  'bash /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/code/reward/badcase/script/infer_badcase_qwen_worker.sh --limit 1'
```

API key：`TOAPIS_API_KEY`；base URL 默认 `https://toapis.cn/v1`（可用
`TOAPIS_API_BASE` / `--base-url` 覆盖）。模型名可用 `--model` 覆盖。

默认模型：`deepseek-flash` / `gemini-3.6-flash`。如果 `gemini-3.6-flash`
路由超时，可切到同一模型的官方路由（实测 2–3s 的简单请求、~2min 的视觉请求）：

```bash
python3 -m code.reward.badcase.inference.run_eval --backend gemini \
  --model gemini-3.6-flash-official --workers 16
```

Qwen 默认模型路径：
`/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3.8-27B`
（可用 `--qwen-model` / `BADCASE_QWEN_MODEL` 覆盖）。需要
`transformers>=5.3`（`Qwen3_5ForConditionalGeneration`）；worker 上使用
`/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward` 的 Python。

### Worker 1174954 环境准备（一次性）

NAS 单流读很慢，先把 Python 包和模型拷到 worker 本地盘：

```bash
# 1) site-packages（含 torch 2.9.1 + transformers 5.3.0）
mlx worker login 1174954 -- bash -lc \
  'mkdir -p /tmp/bcenv && cp -a /mnt/.../envs/unifiedreward/lib/python3.10/site-packages /tmp/bcenv/'

# 2) accelerate（transformers 的 device_map 需要）
mlx worker login 1174954 -- bash -lc \
  'uv pip install --target /tmp/bcenv/site-packages --no-deps accelerate'

# 3) flash-linear-attention 0.2.2（0.3+/0.6 的包结构不再提供 fla.modules；
#    这是 transformers 5.3 期望的 API）
mlx worker login 1174954 -- bash -lc \
  'uv pip install --target /tmp/fla022 --no-deps flash-linear-attention==0.2.2 && \
   cp -a /tmp/fla022/fla /tmp/bcenv/site-packages/'

# 4) 模型权重拷到本地盘（并行 cp，NAS 多流可到 ~500MB/s）
mlx worker login 1174954 -- bash -lc \
  'mkdir -p /tmp/qwen38 && cd /mnt/.../checkpoints/Qwen/Qwen3.8-27B && \
   for f in *; do [ -f "$f" ] && cp -a "$f" /tmp/qwen38/ & done; wait'
```

`backends.py` 会为 Qwen3.5 的 gated-delta-rule 启用 fla Triton kernel，并用
torch 实现补齐 `causal-conv1d`（否则 transformers 会整体回退到纯 torch）。
首次运行会触发 Triton 编译（数分钟）；脚本把 cache 放在
`/tmp/triton_cache`，后续进程复用。

Qwen 27B 单样本推理较慢（视觉 prefill + 27B decode，首次还会触发 Triton
编译），实测约 3–5 min/张，全量 277 张需要十几小时。方案文档里的在线档是
**Qwen3-VL-8B-Instruct**，同一套接口可直接切换：

```bash
# 8B 全量 / 子集（约 35–70s/张）
bash code/reward/badcase/script/infer_badcase_qwen_worker.sh \
  --qwen-model /tmp/qwen8b --max-new-tokens 500 --image-max-edge 640
```

`AutoModelForImageTextToText` 会按 config 自动分发 27B（qwen3_5）或
8B（qwen3_vl）。当前 data-vis 页面同时展示 Qwen3-VL-8B 和 Qwen3.8-27B
的结果；27B 只跑子集（全量约 3–5 min/张）。

```bash
# 27B 子集，写到 badcase_eval/qwen27b.json，页面会自动读取
bash code/reward/badcase/script/infer_badcase_qwen.sh \
  --qwen-model /tmp/qwen38 --out-name qwen27b \
  --gen-models original,gpt_image_2_6_sunburst,nano_banana_2_1,qwen_image_2_1 \
  --case-ids "$(cat code/reward/badcase/script/case_ids/qwen27b_case_ids.txt)"
```

单卡可以并行跑多个 8B 进程（每进程约 17GB）：

```bash
BAD_CASE_NPROC=2 OUT_DIR=.../badcase_eval/qwen1280 \
  bash code/reward/badcase/script/infer_badcase_qwen.sh
```

常用参数：`--limit N`、`--case-ids id1,id2`、`--gen-models a,b`、`--force`、
`--image-max-edge 1280`；Qwen：`--thinking off|low|medium|xhigh`、
`--max-new-tokens`、`--attn-impl sdpa|flash_attention_2`。

## 一致性评估

```bash
python3 -m code.reward.badcase.eval.evaluate
```

对每个 case 比较 Qwen / DeepSeek 与 Gemini：

- **badcase 类型一致性**：`|交集| / |并集|`（Jaccard），两者都为空记 1
- **score 误差**：`|score_pred - score_gemini|`（L1），报告均值/中位数/P90/RMSE
- 辅助：类型 precision / recall（以 Gemini 为参照）、`is_badcase` 一致率、
  极端类型一致率
- 同时给出按生成模型的拆分

结果写入 `badcase_eval/summary.json` 和 `summary.md`。

## data-vis 展示

`webs/data-vis` 的「单图生成对比」页读取 `badcase_eval/*.json`，在每张生成图
下面展示 Qwen / DeepSeek / Gemini 三行：`score` + `badcase_list`，reason 可展开；
页面顶部展示 Qwen / DeepSeek 对 Gemini 的一致性汇总。
