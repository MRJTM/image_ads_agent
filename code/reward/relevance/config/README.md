# `code/reward/relevance/config/`

存放 `relevance_rm` 训练的 YAML 超参配置文件（命名：`<模型名>_<配置名>.yaml`），供 `code/reward/relevance/train/train_relevance_rm.py --config <yaml>` 读取。

## 配置清单

- `relevance_rm_finetune.yaml`：LoRA vs full 与 loss 权重对比实验配置。
- `relevance_rm_fusion.yaml`：多图融合策略（max / mean / mlp / attn）对比实验配置。
- `relevance_rm_hard.yaml`：in-batch hard negative 与 focal pair 消融实验配置。
- `relevance_rm_scale.yaml`：数据规模（25% / 50% / 100%）缩放实验配置。

## 格式与规则

- 顶层只允许 6 个 section：`dataset`、`model`、`train`、`eval`、`out`、`parallel`。
- 每个键对应 `train_relevance_rm.py` 的 CLI 参数名（去掉开头的 `--`，`-` 换成 `_`）。
- 查看全部合法参数名：
  ```bash
  .venv/bin/python -m code.reward.relevance.train.train_relevance_rm --help
  ```
- **命令行覆盖规则**：命令行上显式传入的参数会覆盖 YAML 中的同名配置；未写进 YAML 的参数沿用代码默认值。训练开始后会在 `run_dir` 下写出 `config_resolved.yaml` 记录最终生效配置。
- **与 `script/configs/` 的区别**：本目录放「模型与训练超参」；`code/reward/relevance/script/configs/` 放「MLX/Arnold 作业提交配置」（资源、镜像、入口命令）。
