# `code/image_gen/inference/`

图像生成推理与对比集构建模块（本 area 无训练代码，FLUX 出图冻结）。

## 文件职责

| 文件 | 职责 |
|---|---|
| `build_cases.py` | 从验证集 carousel 与 `url_parse` 构建 100-case 对比集，调用 DeepSeek 选参考图并生成 9:16 prompt |
| `retry_deepseek.py` | 对 `heuristic fallback` 的 case 并行重试 DeepSeek prompt 生成 |
| `toapis_image.py` | ToAPIs 异步图像生成客户端（支持 `reference_images`、9:16） |
| `run_api_models.py` | 批量调用闭源 API 模型（GPT Image 2.6 / Nano Banana 2.1 / MiniMax H3-Image） |
| `retry_h3_missing.py` | 对 MiniMax H3-Image 失败 case 通过 weserv 代理转 JPEG 或纯 prompt 重试 |
| `flux2_encode_prompts.py` | 在单张 H100 上预计算 FLUX.2 [dev] 24B text encoder 的 prompt embeddings |
| `run_local_models.py` | 在 GPU 上运行开源图像模型（Qwen-Image-2.1 / Qwen-Image-Edit-2511 / FLUX.2 [dev] / FLUX 3 Klein） |

## 常用命令

```bash
# 在仓库根目录执行
python3 -m code.image_gen.inference.run_api_models --help
python3 -m code.image_gen.inference.run_local_models --help
python3 -m code.image_gen.inference.build_cases --help
```

## 依赖数据与权重路径

- 输入数据：`tmp/benchmark/20261001_20261030_feed/base_data/carousels.json`、该目录下的 `carousel_image_urls.json`、`feature/20261106_query_gen_*/carousel_query_gen_res.json`、`feature/20261105_url_parse_*/url_parse_res.json`
- 输出产物：`tmp/output/20261111_045200_image_gen_baseline_flux-gemini/`
- 本地模型权重：
  - `tmp/models/Qwen/Qwen-Image-2.1`
  - `tmp/models/Qwen/Qwen-Image-Edit-2511`
  - `tmp/models/black-forest-labs/FLUX.2-dev`（可通过 `FLUX2_DEV_DIR` 覆盖）
  - `tmp/models/black-forest-labs/flux-3-image-klein`

## 模型版本与变体差异

- **FLUX.2 [dev] vs FLUX 3 Klein（两代本地 FLUX）**：`FLUX.2-dev` 为 106GB 权重，支持参考图输入、需先用 `flux2_encode_prompts.py` 预计算 24B text encoder 特征或双卡 `device_map=balanced` 加载；`flux-3-image-klein` 为更轻量的单卡推理变体，无需单独预编码阶段。
- **Qwen-Image-2.1 vs Qwen-Image-Edit-2511**：前者为文生图基线，后者支持基于参考图的图像编辑（由 `run_local_models.py` 统一按 `--models` 分发）。
- **闭源 API（`run_api_models.py`）vs 本地开源（`run_local_models.py`）**：前者走 `toapis_image.py` 异步接口产出对比集，后者直接在 GPU 上跑本地扩散模型推理（包含 Agent GRPO 阶段冻结使用的 FLUX 出图）。
