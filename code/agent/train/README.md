# `code/agent/train` — 训练入口、多形态对比与配置驱动

本目录存放 `planner_policy` 的全部训练 CLI 入口与多机同步模块。所有入口**共享同一套 `GRPOTrainer` 与 `scheduler.py`**，不复制训练数学逻辑，通过 CLI 参数与 `code/agent/config/planner_policy_default.yaml` 控制运行形态。

## 1. 三个训练入口差异对照

| 入口文件 | 定位与适用场景 | 并行方式 | 关键参数 | 对应启动脚本 | 主要产物 |
|---|---|---|---|---|---|
| `train_planner_policy.py` | 多步可断点续训总编排器（每步拉起一次 `train_planner_policy_step.py` 子进程） | 单机多卡（按 step 子进程隔离显存与状态） | `--config`、`--plan-scope {smoke,epoch}`、`--cases`、`--max-steps`、`--resume`、`--dry-run` | `train_planner_policy_debug.sh`（单步编排模式） | `tmp/output/rl/<run>/train_state.json`、`train_progress.jsonl`、`adapter_step*/` |
| `train_planner_policy_step.py` | 单节点一步/调试执行入口（采样 → 出图 → 打分 → 更新） | 单机单卡 / 单机多卡（`--gpu-plan`、`--flux-replicas`、`--rollout-backend {hf,vllm}`） | `--mode {sample,rollout,train,acceptance}`、`--reward-mode {image,plan_rm}`、`--limit-cases`、`--group-size`、`--resume-from` | `train_planner_policy_debug.sh`、`train_planner_policy_vllm_2step.sh`、`eval_planner_policy_step.sh` | `step_metrics.jsonl`、`samples.jsonl`、`settings.json`、`adapter_step*/` |
| `train_planner_policy_multinode.py` | 多节点 / 4DP 联邦平均同步协议模块（被 `train_planner_policy_step.py` 在 `--num-nodes > 1` 时调用） | 多机 DDP / 单机 4DP 多进程（`LOCAL_DP=4`，共享盘 `FedAvgSync`） | `--num-nodes`、`RL_NODE_ID`、`SYNC_EVERY`、`RL_SYNC_ROOT` | `train_planner_policy_4dp.sh`、`train_planner_policy_debug.sh`（多节点模式） | 各 rank 目录产物、`adapter_best/`、FedAvg 同步合并权重 |

## 2. 「同一套 Trainer + 配置驱动」设计

- **配置与代码解耦**：
  - 默认超参集中于 [../config/planner_policy_default.yaml](../config/planner_policy_default.yaml)。
  - 按 `dataset` / `model` / `train` / `parallel` / `out` 5 个 section 组织，通过 `code/tools/train_config.py` 解析并校验未知键，同时兼容旧扁平 YAML 格式。
- **覆盖优先级**：
  - 命令行显式参数 > 环境变量 > YAML 配置 > 代码 `DEFAULTS`。
- **编排与执行分离**：
  - `train_planner_policy.py` 仅负责解析配置、分配未消费 `case_id` 并以子进程方式驱动 `train_planner_policy_step.py`。
  - 单机调试、4DP 与多机 FedAvg 共享完全一致的 `GRPOTrainer` 更新与护栏逻辑，避免重复实现产生数值漂移。

## 3. 四种调试模式说明（`train_planner_policy_step.py --mode`）

- `sample`：仅在策略卡上采样规划文本（不启动 FLUX，适合快速检查 prompt 与输出格式）。
- `rollout`：策略采样 + FLUX 出图 + CTR/相关性打分（不更新权重）。
- `train`：完整 GRPO 训练步（`adv=(r-mean)/(std+1e-6)`，PPO-clip `eps=0.2`，执行反传与 adapter 落盘）。
- `acceptance`：一次加载模型后顺序跑完 `sample` / `rollout` / 1-step 训练验收流程。

## 4. 常用验证命令（无 GPU / dry-run）

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python code/agent/train/train_planner_policy.py --help
.venv/bin/python code/agent/train/train_planner_policy_step.py --help
.venv/bin/python code/agent/train/train_planner_policy.py \
  --config code/agent/config/planner_policy_default.yaml \
  --dry-run --dry-run-steps 3 --dry-step-seconds 0.1
```

## 5. 环境隔离与容器约束

- **双解释器隔离**：
  - 主 `.venv` 固定 `transformers==4.57.6`（Qwen3-VL / FLUX.2）。
  - `flux-3-klein` 通过 `FluxClient` 拉起 `code/agent/inference/flux_worker.py` 子进程并挂载 `tmp/env/pylibs/imagegen_py311`。
- **容器内存与心跳**：
  - 开发机 cgroup 内存上限 16 GiB，真实 8B 策略训练/评估需在 GPU worker 上运行。
  - `train_planner_policy_step.py` 通过 `KEEP_BUSY`（`code/image_gen/script/launch_keep_gpu_busy.sh`）维持卡 SM 利用率，避免平台回收。
  - 更多环境与运维细节见 [ENV.md](../misc/ENV.md) 与 [RUNBOOK.md](../misc/RUNBOOK.md)。

## 6. 目录文件与产物路径

- `train_planner_policy.py`：多步可续训编排入口（负责读取 YAML 配置、分派 `case_id` 并调用单步子进程）。
- `train_planner_policy_step.py`：单节点一步 GRPO 执行与调试入口（支持 `hf` / `vllm` 采样后端与 `image` / `plan_rm` 奖励模式）。
- `train_planner_policy_multinode.py`：多节点 / 4DP FedAvg 同步协议模块（负责 `FedAvgSync`、`start_barrier` 与断点发现）。
- 默认输出根目录：`tmp/output/rl/<run>/`（含 `train_state.json`、`step_metrics.jsonl`、`samples.jsonl`、`settings.json`、`adapter_step*/`）。
- 正式训练或调试前建议先执行第 4 节的 `--dry-run` 验证配置解析与步数规划。
- 若使用 `train_planner_policy_4dp.sh` 启动单机 4DP 训练，请确保 `GPU_PLAN` 按两卡一组配对（如 `0:policy,1:vllm,...`）。
- 更多集群提交示例见 `code/agent/script/configs/mlx_*.yaml` 与 `grpo_8gpu.yaml`。
