# CTR 训练配置（`code/reward/ctr/config/`）

本目录存放 CTR 奖励模型各入口的训练配置 YAML，命名格式为 `<模型名>_<配置名>.yaml`。

## 用法

```bash
# 使用配置启动训练（以 v5 为例；定稿配置是 ctr_rm_v5_final.yaml，见下）
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 --config code/reward/ctr/config/ctr_rm_v5_final.yaml train

# 命令行上另给的参数覆盖 YAML 中的同名配置
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 --config code/reward/ctr/config/ctr_rm_v5_smoke.yaml train --steps 4 --out tmp/output/20261210_000000_smoke_override
```

## v5 定稿：`ctr_rm_v5_final.yaml`（2026-12-14）

显式写死定稿结构，不再依赖「默认值恰好就是定稿」：

- `modality_dropout: 0.0` / `plan_xattn: false` / `gate: false`（三个融合开关全关，n=2 消融全是否）；
- `text: A+B` / `ocr: "off"` / `text_encoder: clip`（文本塔锁 CLIP，SigLIP 文本 3-seed 全负）；
- `seeds [42,43,44]` / `steps 9200`，其余超参与 `ctr_rm_v5_both_formal.yaml` 逐键相同（单测会校验这条）。

可训参数 **4,566,628**、`fused_dim` **768** 由 `../tests/test_v5_final_freeze.py` 以硬编码常量看守。
证据：`shared_context/code_dev/20261213_062700_both_fusion_struct.md`（结构开关）与
`shared_context/code_dev/20261214_122945_sigtext_unify.md`（文本底座）。

## 编写规则

- 只允许使用 6 个顶层 section：`dataset`、`model`、`train`、`eval`、`out`、`parallel`（CTR 不需要 `parallel`）。
- 每个键对应对应训练入口的 CLI 参数名（去掉开头的 `--`，`-` 写成 `_`，例如 `--eval-every` 写成 `eval_every`）。
- 浮点数请带小数点或使用 `1.0e-4` 形式，避免被 PyYAML 当成字符串；布尔字符串 `"off"` / `"on"` 请加引号。
- 未写的键沿用代码默认值；写错键名会直接报错并列出所有合法键。
- 训练启动后会在输出目录写入 `config_resolved.yaml`（YAML 经过命令行覆盖后的最终生效配置）。

## 查看某入口全部合法参数名

```bash
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 train --help
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v4 train --help
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v1 --help
```

## 与 `script/configs/` 的区别

- `code/reward/ctr/config/`（单数）：**训练超参配置**（数据/模型/优化器/评测），喂给 `train_<模型名>.py --config ...`。
- `code/reward/ctr/script/configs/`（复数）：**Arnold / MLX 作业提交配置**（镜像、GPU 资源、队列、入口 `.sh` 脚本）。
