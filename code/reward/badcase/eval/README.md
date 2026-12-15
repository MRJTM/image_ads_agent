# `code/reward/badcase/eval/`

存放 Badcase 推理后端一致性评估脚本。

## 文件职责
- `evaluate.py`：以 Gemini 结果为参照，计算 Qwen / DeepSeek 的 badcase 类型 Jaccard 一致性、score L1 误差及分模型拆分汇总。

## 运行方式
```bash
python3 -m code.reward.badcase.eval.evaluate --help
python3 -m code.reward.badcase.eval.evaluate
```

## 依赖数据与产物
- 输入：`tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval/<backend>.json`
- 输出：`badcase_eval/summary.json`、`badcase_eval/summary.md`
