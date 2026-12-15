# `code/agent/eval`

本目录存放 GRPO 训练观测指标、周期性验证集评估与离线 checkpoint/消融评测脚本。

## 文件职责

- `metrics.py`：Step 观测指标采集与原子落盘（`step_metrics.jsonl`、`cases.jsonl`）。
- `val_eval.py`：训练期间周期性在固定 holdout 验证集上评估 plan/image reward 与文本健康度。
- `summary.py`：汇总单个 RL run 的 `step_metrics.jsonl` 与 `cases.jsonl` 并输出 `metrics_summary.json`。
- `imgctr_ckpt_eval.py`：对指定 LoRA checkpoint 或 base 模型在验证集上批量出图与打分。
- `abl300_vllm_eval.py`：300-case 消融评估（复用 vLLM rollout + FLUX + 三路/CTR 打分）。
- `rescore_val_images.py`：对已生成的验证集图片重新计算三路 reward。
- `summarize_ckpt_eval.py`：对比 `base` 与各 checkpoint tag 的评测结果并输出配对统计。
- `summarize_abl300.py`：汇总 `abl300_vllm_eval.py` 的评测产物。
- `analyze_imgctr_samples.py`：分析 `imgctr` 评测样本的语言/长度/reward 分布。

## 运行命令

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python -m code.agent.eval.summary --run tmp/output/rl/<run>
.venv/bin/python -m code.agent.eval.imgctr_ckpt_eval --help
.venv/bin/python -m code.agent.eval.abl300_vllm_eval --help
```

## 依赖数据与产物

- 验证集：`tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json`、`tmp/benchmark/20261001_20261030_feed/train_val_test/20261201_rl_cases/val_holdout_cases.json`
- 评测产物：`tmp/output/rl/<run>/`
