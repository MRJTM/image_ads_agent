# `code/agent/trainer` — GRPO 训练器、调度器与执行路径差异

本目录包含 GRPO 核心训练器（`planner_policy_trainer.py` 中的 `GRPOTrainer`）与流水线调度器（`scheduler.py`）。本目录无独立 CLI，由 `code/agent/train/` 下的入口调用。

## 1. `GRPOTrainer` 与 `scheduler.py` 的分工

- **`planner_policy_trainer.py`（算法与更新层）**：
  - 负责 GRPO 数学与参数更新：plan 解析（`parse_plan`）、组内 advantage 计算（`group_advantages` / `penalized_advantages`）、PPO-clip `_case_loss`、KL 惩罚、梯度累积与 `optimizer.step()`。
  - 提供 `GRPOTrainer.run_step()` 与模块级 `run()` 入口，并负责 checkpoint 落盘（`train_state()` + `save_adapter()`）。
- **`scheduler.py`（调度与护栏层）**：
  - 负责多卡重叠流水线：协调 GPU0 策略采样/反向与 GPU1..N FLUX 渲染并行重叠。
  - 内置运行时护栏与监控：内容护栏（`ContentGuard` / `PlanGate`）、相关性门控与 GPU SM 利用率采样器（`SMMonitor`）。
  - 提供调度版 `run_step()` 与 `run()` 入口，内部调用 `GRPOTrainer._case_loss` 等算法原语。

## 2. 串行 Step 路径 vs 游标/FedAvg 多机路径差异

| 对比项 | 串行 Step 路径（`train_planner_policy.py` → `train_planner_policy_step.py`） | 游标 / FedAvg 多机路径（`train_planner_policy_multinode.py` / 4DP） |
|---|---|---|
| **进程与调度** | 编排器每步拉起一个 `train_planner_policy_step.py --max-steps 1` 子进程，通过 `--offset` 与 `train_state.json` 续训 | 每个 rank/pod 常驻一个长生命周期进程，内部按 `cases` 分片游标推进 |
| **`clip` / `step` / `zero_grad`** | 均在 `GRPOTrainer.run_step()` 内完成（`grad_clip` 裁剪、按 case 反向、`optimizer.step()` + `zero_grad()`） | 同样由各 rank 内部的 `GRPOTrainer` 执行本地 `clip/step/zero_grad`；`FedAvgSync` 每 `SYNC_EVERY` 步通过共享盘聚合各 rank 的 LoRA adapter 权重并广播回各 rank |
| **LR 设置** | 由 `train_planner_policy.py` 传入 `--lr`，`train_planner_policy_step.py` 写入 `settings.json` / `settings_history.jsonl` | 各 rank 读取相同配置与 `RL_LR_SOURCE` / `LR_OVERRIDE_FILE`，并在各自 rank 目录记录 `settings.json` |
| **非有限值（NaN/Inf）保护** | `_case_loss` 对无效/空输入及非有限 loss 返回零梯度安全字典；`is_degenerate_step()` 触发 `DEGENERATE_STOP` 停训 | 同等 `_case_loss` 保护；若某 rank 触发 `RunGuard` 退化或 infra 停训，通过 `stop_kind` 标记决定是否从 `adapter_best` 回退续训 |
| **Ckpt 写入内容** | 每步写 `adapter_stepNNN/`、按 `save_every` 留档，并由编排器维护 `train_state.json`；`GRPOTrainer.train_state()` 含 optimizer/RNG 状态 | rank0 负责写全局 `adapter_stepNNN/` 与 `adapter_best/`，FedAvg 同步目录写各 rank 分片与 merged adapter |

## 3. 为什么不继承 `transformers.Trainer`

- 本仓库策略模型封装为自定义 `PlannerPolicy`（非直接按 `PreTrainedModel` 训练），checkpoint 采用自定义 PEFT `save_adapter` + optimizer/RNG `torch.save` 状态格式，被 eval harness 与断点续训逻辑直接依赖；
- `transformers.Trainer` 的 AMP / 梯度累积语义会改变数值行为，导致历史 run 不可比。因此保留自实现的 `GRPOTrainer` 与原样训练循环。

## 4. 反向依赖清单（`inference/`、`eval/` → `train_planner_policy_step.py`）

当前 `inference/` 与 `eval/` 共有 3 个文件反向 import 了 `code.agent.train.train_planner_policy_step`（原 `run_debug.py`）：

1. `code/agent/inference/eval_adapter.py`：
   - 使用：`print_gpu_inventory`、`gpu_stats`、`parse_gpu_plan`、`auto_flux_replicas`、`Heartbeat`、`print_memory`、`load_resume_adapter`、`start_flux_clients`
2. `code/agent/eval/abl300_vllm_eval.py`：
   - 使用：`start_flux_clients`
3. `code/agent/eval/imgctr_ckpt_eval.py`：
   - 使用：`load_resume_adapter`、`start_flux_clients`

**后续拆分方案**：
- 将上述硬件/进程辅助工具（`gpu_stats`、`parse_gpu_plan`、`Heartbeat`、`start_flux_clients`、`load_resume_adapter`、`print_memory`）下沉至 `code/agent/inference/runtime.py`（或 `code/agent/script/runtime_utils.py`）。
- 拆分后 `train/` 只保留 CLI 编排与训练循环，彻底消除 `inference/`、`eval/` 对 `train/` 的反向依赖。

## 5. 目录文件与快速验证

- `planner_policy_trainer.py`：`GRPOTrainer` 与核心 GRPO 损失/更新实现。
- `scheduler.py`：多卡重叠调度器、内容/相关性护栏与 SM 监控。

### 调用边界说明

- `train_planner_policy_step.py` 根据 `--overlap` 开关决定走 `planner_policy_trainer.run()`（串行）还是 `scheduler.run()`（异步重叠）。
- 两个入口均复用 `GRPOTrainer._case_loss()` 与 `group_advantages()`，保证数值行为一致。
- 所有护栏事件（如 `kl_high` / `low_sm` / `rel_gate`）均通过 `step_metrics.jsonl` 落盘，供 `train_planner_policy_multinode.py` 与 `eval/metrics.py` 消费。
- 串行模式下步间显存完全释放，多机/4DP 模式下通过 `FedAvgSync` 定期同步 LoRA 权重。

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python -c "import code.agent.trainer.planner_policy_trainer, code.agent.trainer.scheduler; print('OK')"
```
