# `code/reward/ctr/eval/` — 评测与分析

存放 CTR RM 各版本（v2/v3/v3.1/v3.2/v5）评测 harness、CV 对比、FLUX 渲染一致性检验及文本偏差分析脚本。

## 文件清单

- `eval_common.py`: v1 通用评测工具（AUC、时间切分评测）
- `v3common.py`: v3/v3.1/v3.2 共享辅助模块（数据加载、OCR 标签、模型打分、campaign-equal bootstrap）
- `v32common.py`: v3.2 E1 冻结阈值常量（`THRESH`）与 `sigma0` 定义
- `PREREGISTRATION.md`: v3.2 E1 实验预注册协议文档
- `eval_v3.py`: v3 模型主评测脚本
- `eval_v31.py`: v3.1 新窗口评测脚本
- `eval_v32.py`: v3.2 E1 门禁评测脚本（生成 `tables_v32.{md,csv}` 与 `eval_v32.json`）
- `eval_harness_v2.py`: v2/v4 83d 统一评测 harness（`rescore` / `evaluate`）
- `eval_harness_v5.py`: v5 评测 harness（保持 `evaluate(split_dir, score_paths, B=2000, seed=0, cluster="dyadic", quiet=False)` 签名不变）
- `ctr_rm_v2_eval.py`: v2 评测指标库（`Evaluator`、`wauc`、`holm`）
- `eval_encoder_cmp.py`: Plan 编码器对比评测
- `eval_encoder_cmp_v2.py`: Plan 编码器对比评测 v2（多组对照 + Holm 校正）
- `eval_image_vs_plan_cv.py`: 图像 vs Plan 交叉验证结果汇总评测
- `cv_image_vs_plan.py`: 图像 vs Plan 5-fold CV 实验主脚本
- `cmp_plan_vs_image.py`: Plan 与图像分支多 run 对比工具
- `flux_consist_sample.py`: FLUX 渲染一致性检验抽样与清单生成
- `flux_consist_render.py`: FLUX 渲染一致性检验图像生成
- `flux_consist_feat.py`: FLUX 渲染图 CLIP 特征提取
- `flux_consist_score.py`: FLUX 渲染一致性 Spearman / AUC 评测
- `plan_contrib_auc.py`: Plan 分支边际贡献 AUC 分析
- `plan_rm_cv_eval.py`: Plan RM CV 评测脚本
- `diag_text_shift.py`: 文本特征分布偏移诊断
- `explore_text_dir.py`: 文本方向探索分析
- `text_bias_check.py`: 图内文字对真实 CTR 与 RM 偏好的偏差分析

## 运行示例

```bash
# v5 harness 评测
.venv/bin/python code/reward/ctr/eval/eval_harness_v5.py --help

# 导入 eval_harness_v5.evaluate
.venv/bin/python -c "from code.reward.ctr.eval.eval_harness_v5 import evaluate; print(evaluate)"
```

## 依赖路径

- 评测切分与数据：`tmp/benchmark/20261001_20261030_feed/`、`tmp/benchmark/20260809_20261129_feed/`
- 评测输出：`tmp/output/`
