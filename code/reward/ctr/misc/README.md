# `code/reward/ctr/misc/` — 辅助与实验性脚本

存放不属于核心 `data/model/trainer/inference/eval/script` 六层的辅助工具（Plan 英译与质检、推理后处理、RevGen 试验）。

## 文件清单

- `translate_plan_en.py`: 将中文 Plan 批量翻译为英文（用于 `plan_infer_en` 特征实验）
- `qc_plan_translation.py`: 抽检并质检 Plan 翻译结果
- `postprocess_plan_infer.py`: Plan 推理输出 JSON 后处理与清洗
- `pilot_revgen.py`: RevGen 试验性小规模验证脚本
- `revgen.py`: RevGen 核心调用封装

## 运行示例

```bash
.venv/bin/python code/reward/ctr/misc/qc_plan_translation.py --help
```
