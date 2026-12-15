# `code/reward/badcase/inference/`

存放 Badcase 推理后端、rubric 规则、批量评测入口及结果规范化工具。本 area 无训练代码，推理直接用 27B（或 API 参照）。

## 文件职责
- `rubric.py`：badcase 类型表（A1-D3）、单图与逐图（per-image）prompt、确定性分数规则及容错解析器。
- `backends.py`：DeepSeek / Gemini（OpenAI 兼容 API）与本地 Qwen3.8-27B / Qwen3-VL-8B 推理后端。
- `run_eval.py`：单图生成对比集批量推理入口，支持 JSONL 断点续跑。
- `normalize_results.py`：将结果统一规范化为中文类型名（`badcase_list`）与 taxonomy code（`badcase_codes`）。
- `merge_shards.py`：合并多卡分片推理产出的 `shard*/qwen.json`。

## 运行方式
```bash
python3 -m code.reward.badcase.inference.run_eval --help
python3 -m code.reward.badcase.inference.run_eval --backend deepseek --workers 8
```

## 依赖数据与权重
- 评测集：`tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json` 与 `outputs/`
- 27B 本地权重：`/mnt/local/localcache00/qwen38`（或 `QWEN27B_MODEL` / `BADCASE_QWEN_MODEL`）

## 后端版本与两档模型差异

- **Qwen3-VL-8B vs Qwen3.8-27B（本地 VLM 两档）**：`8B`（`tmp/models/Qwen/Qwen3-VL-8B-Instruct`）显存占用低，适合单卡快速补齐/冒烟（`infer_badcase_8b_fill.sh`）；`27B`（`/mnt/local/localcache00/qwen38`，约 54GB）需单卡 ~60GB 空闲显存且禁止同卡并发，配合 `QWEN_FAST_PATH=0`、`thinking=off` 做正式逐图审核（`evaluate_per_image()`）。
- **API 后端（DeepSeek / Gemini）vs 本地 Qwen**：均实现统一 `rubric.py` 规则（极端缺陷 0 分，否则 `max(0, 1 - 0.1 * 非极端缺陷数)`），API 后端用于初期对比集构建与交叉校验。
