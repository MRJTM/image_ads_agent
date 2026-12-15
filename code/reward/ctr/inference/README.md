# `code/reward/ctr/inference/` — 推理与打分接口

存放 CTR RM 各版本离线推理、在线打分（供 `code/reward/score_carousel.py` 与 `code/agent` 调用）及模型导出脚本。

## 文件清单

- `infer.py`: v1/big2 CTR RM 推理入口（单条/成对打分、`_struct_vec`、`model_from_ckpt`）
- `score_plan.py`: Plan-only CTR RM 打分模块（供 `code/agent/model/plan_rm.py` / `code/agent` 调用）
- `score_v3.py`: v3 CTR RM bundle 加载与在线打分（含 RapidOCR 抽取）
- `rescore_gen.py`: 使用 v3 模型对生成图集合重新打分
- `export_v3.py`: 将 v3 checkpoint 打包为可部署 `bundle.json`
- `auto_research.py`: 自动化超参/特征探索推理脚本

## `score_plan.py` 跨 Area 调用合同

供 `code/agent`（原 `code/agent/model/plan_rm.py`）使用，请通过绝对包路径导入，不再修改 `sys.path`：

```python
from code.reward.ctr.inference import score_plan as _sp
# 暴露接口：MAX_IMAGES, chunks_of, encode_texts, load_ckpt, DEFAULT_CKPT, _CAT_FIELDS
```

## 运行示例

```bash
# Plan 打分 CLI
.venv/bin/python code/reward/ctr/inference/score_plan.py --help

# v1 推理
.venv/bin/python code/reward/ctr/inference/infer.py --help
```

## 依赖路径

- 默认权重：`tmp/output/20261104_120012_big2_v1_pool/ckpt.pt`、`score_plan.DEFAULT_CKPT`
- v3 部署：`SCORE_CTR_V3_BUNDLE=<path/to/bundle.json>`；OCR 依赖 `SCORE_OCR_PYLIBS` 或 `tmp/env/pylibs/ocr_py311`
