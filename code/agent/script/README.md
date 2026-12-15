# `code/agent/script`

本目录存放可直接执行的 Python 流程脚本、集群/本地 Shell 入口、Arnold YAML 配置及 RL 隔离环境。

## 文件职责

### Python 流程与工具脚本
- `run_baseline.py`：Agent 基线总入口（选题 → 规划 → 出图 → `code.reward.score_carousel` 打分 → 落盘）。
- `backfill_ctr_rel.py`：为已有 Agent 基线 run 补算 CTR 与 Relevance 分数（跳过耗时 27B badcase）。
- `summarize_run.py`：汇总 Agent 基线 run 的覆盖率、三路分数分布与高频缺陷。
- `restore_photo.py`：基于 `qwen-image-edit` / `flux-3-klein` 的单图修复小工具。
- `smoke_test.py`：真实 case 的 `GenService` + `CTRService` 端到端自检。
- `check_logprob_equiv.py`：CPU 上验证 `PlannerPolicy.completion_logprobs` 切片与梯度检查点等价性。
- `vllm_equiv_check.py`：HF vs vLLM 采样与 LoRA 热加载 logprob 一致性校验。
- `replay_guards.py`：离线回放 `step_metrics.jsonl` 对比停训护栏触发点。
- `parse_metrics.py`、`parse_guard.py`、`keepalive.py`：指标/护栏解析与进程保活辅助脚本。

### Shell 入口与配置
- `launch_agent_worker.sh`、`infer_planner_policy_score.sh`、`score_planner_policy_only.sh`、`score_planner_policy_local27b.sh`：Agent 基线 worker 包装与推理/补分入口。
- `train_planner_policy_debug.sh`、`train_planner_policy_4dp.sh`、`eval_planner_policy_adapter.sh`、`eval_planner_policy_abl300.sh`、`eval_planner_policy_imgctr_ckpt.sh`：GRPO 训练与评测 Arnold 入口。
- `eval_planner_policy_step.sh`、`diag_agent_guards_12case.sh`、`diag_agent_gpu_verify.sh`、`eval_planner_policy_f8_base.sh`、`train_planner_policy_vllm_2step.sh`、`launch_vllm_guarded.sh`：单步验证、护栏回归与 vLLM 启动守护脚本。
- `configs/*.yaml`：Arnold / MLX 作业提交配置（训练超参配置已迁至 `../config/`）。
- `envs/check_env.py`、`envs/venv_rl/`、`pyenv/sitecustomize.py`：RL 隔离验证环境快照及 GPU 容器 `dist-packages` 屏蔽配置（**环境快照目录，非训练/推理入口**）。

## 运行命令

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python code/agent/script/run_baseline.py --help
.venv/bin/python code/agent/script/backfill_ctr_rel.py --help
.venv/bin/python code/agent/script/replay_guards.py --help
code/agent/script/envs/venv_rl/bin/python code/agent/script/envs/check_env.py
```
