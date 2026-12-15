# `code/agent/config/` 训练配置

本目录存放 **`planner_policy` 训练的超参配置文件**（`<模型名>_<配置名>.yaml`），供 `code/agent/train/train_planner_policy.py --config <yaml>` 读取。

- `planner_policy_default.yaml`：GRPO 多步训练默认配置（由原 `script/configs/grpo_train.yaml` 迁移并按 section 改写）。

## YAML 结构

按 5 个 section 组织（`train_planner_policy.py` 通过 `code/tools/train_config.py` 解析，也兼容旧的扁平键值写法；**未知键直接报错退出**）：

- `dataset`：`cases`、`cases_file`、`plan_scope`、`cases_per_step`
- `model`：`flux_model`、`flux_steps`、`imgs_per_plan`、`max_new_tokens`
- `train`：`max_steps`、`group_size`、`lr`、`clip`、`temperature`、`top_p`、`kl_coef`、`seed`、`save_every`
- `parallel`：`policy_batch`、`case_batch`、`flux_replicas`、`policy_logprob_batch`、`policy_logprob_chunk`、`gpu_plan`
- `out`：`out_root`、`run_name`、`python`

## 查看全部参数名 & 命令行覆盖

查看入口全部 CLI 参数名（YAML 键即去掉 `--`、`-` 换成 `_`）：

```bash
.venv/bin/python code/agent/train/train_planner_policy.py --help
```

覆盖优先级：**命令行参数 > YAML 配置 > 代码 `DEFAULTS` 默认值**。例如：

```bash
.venv/bin/python code/agent/train/train_planner_policy.py \
  --config code/agent/config/planner_policy_default.yaml \
  --plan-scope smoke --max-steps 2 --lr 5e-7
```

## 与 `code/agent/script/configs/` 的区别

- `code/agent/config/`（单数）：**训练超参配置**（模型、数据、优化、并行布局），喂给 `train_planner_policy.py --config`。
- `code/agent/script/configs/`（复数）：**Arnold / MLX 作业提交配置**（`mlx_*.yaml`、`grpo_8gpu.yaml`、`grpo_bench_8gpu.yaml`），定义镜像、资源规格、环境变量与启动脚本命令，不作为 `--config` 传给 Python 入口。
