# `code/agent` — 广告规划 Agent 基线与 GRPO 强化学习

合并了原 `code/agent/`（规划-生图-打分基线）与原 `code/rl/`（Qwen3-VL-8B × FLUX-3 × CTR/PlanRM 的 GRPO 闭环），按 `data / model / trainer / train / inference / eval / script / tests / misc` 分层。

## 目录结构与职责

| 目录 | 职责 |
|---|---|
| [data/](data/README.md) | 训练集构造、URL/title/product 互斥 holdout 切分、step 间异步双缓冲 |
| [config/](config/README.md) | `planner_policy` 训练超参配置（`planner_policy_default.yaml`） |
| [model/](model/README.md) | Qwen3-VL-8B + LoRA 策略封装（`planner_policy.py`、`PlannerPolicy`）、Plan-only CTR 奖励适配（`plan_rm.py`） |
| [trainer/](trainer/README.md) | GRPO Trainer 实现（`planner_policy_trainer.py` 中的 `GRPOTrainer`）、多卡调度与重叠流水线（无 CLI，入口在 `train/`） |
| [train/](train/README.md) | 串联训练入口（`train_planner_policy.py` 可断点续跑总入口、`train_planner_policy_step.py` 单机/多卡调试入口、`train_planner_policy_multinode.py` 多机 FedAvg） |
| [inference/](inference/README.md) | 规划（API / Qwen3-VL）、FLUX/API 出图、vLLM 采样后端、CTR/Gen 服务封装与打分胶水 |
| [eval/](eval/README.md) | 训练观测指标、周期性 val 评估、checkpoint/消融评测与汇总脚本 |
| [script/](script/README.md) | 一键入口 `.sh`、一次性基线/回填脚本、Arnold YAML 配置、环境自检与 `venv_rl`/`pyenv` |
| [tests/](tests/README.md) | 20 个 `unittest` 测试文件（`python -m unittest discover -s code/agent/tests -t .`） |
| [misc/](misc/README.md) | 可视化构建脚本（`build_viz.py`）与 RL 环境/运行手册/指标说明文档 |

## 跨 area 依赖方向

- `code/agent/inference/score.py`、`code/agent/inference/rollout.py`、`code/agent/inference/ctr_service.py`、`code/agent/trainer/scheduler.py`、`code/agent/script/backfill_ctr_rel.py` → 统一通过 `from code.reward.score_carousel import ...` 调用三路 reward facade（不再往 `sys.path` 塞 `code/reward/`）。
- `code/agent/model/plan_rm.py` → 直接 `from code.reward.ctr.inference.score_plan import ...`（已移除原 `sys.path` 顺序与 `sys.modules` 清理 hack）。
- `code/agent/inference/generate.py` → `from code.image_gen.inference import toapis_image`。

## 常用入口命令

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent

# 1) Agent 基线（plan -> FLUX -> score）
.venv/bin/python -m code.agent.inference.planner --limit 3 --out /tmp/agent_plans
.venv/bin/python code/agent/script/run_baseline.py --limit 3 --no-rewards --run smoke1

# 2) 数据集统计与 holdout 检查
.venv/bin/python -m code.agent.data.dataset --stats

# 3) GRPO 多步训练（dry-run / 正式）
.venv/bin/python code/agent/train/train_planner_policy.py --dry-run --dry-run-steps 5 --dry-step-seconds 1
.venv/bin/python code/agent/train/train_planner_policy.py --config code/agent/config/planner_policy_default.yaml --plan-scope smoke

# 4) 单卡/多卡调试入口
.venv/bin/python code/agent/train/train_planner_policy_step.py --mode sample --limit-cases 1 --group-size 2

# 5) 单元测试
.venv/bin/python -m unittest discover -s code/agent/tests -t . -v
```

## 依赖数据 / 权重 / 产物路径

- 100-case 验证集：`tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json`
- RL 训练集与无泄漏 holdout：`tmp/benchmark/20261001_20261030_feed/train_val_test/20261201_rl_cases/`、`tmp/output/rl/_dataset_cache/`
- 策略底座权重：`/mnt/bn/genai-global-apply-ml/zhijie/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*`
- 出图权重：`tmp/models/black-forest-labs/flux-3-image-klein`、`tmp/models/black-forest-labs/FLUX.2-dev`
- RL 运行产物：`tmp/output/rl/<run>/`（`step_metrics.jsonl`、`samples.jsonl`、`adapter_step*/`）
