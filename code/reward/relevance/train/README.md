# `code/reward/relevance/train/`

存放 CLIP-L/14 相关性训练的唯一 CLI 入口：`train_relevance_rm.py`。

## 文件清单

- `train_relevance_rm.py`：相关性奖励模型训练入口，负责解析 `--config` 与 CLI 覆盖、构建分组数据集与模型、组装 `TrainingArguments` 并驱动 `Trainer.train()`。

## 1. 同入口、配置驱动设计

四个实验方向（`finetune`、`fusion`、`hard`、`scale`）**共用同一个训练入口 `train_relevance_rm.py`**，通过 `--config code/reward/relevance/config/<name>.yaml` 加载对应超参，并在 `.sh` 脚本中叠加少量命令行覆盖（如 `--run-name`、`--mode`、`--fusion`、`--train-ids-file`、`--hard-pair-gamma` 等）。

**为什么不需要四套训练代码**：
1. 四个方向的网络骨架（CLIP + `CarouselFusion` + `log_tau`）、数据加载（`build_groups` + `GroupDataset`）与损失/评测循环（`Trainer`）完全同构。
2. 差异全部集中在数据源子集、融合头开关、loss 权重与训练步数上，均已抽象为 CLI/YAML 参数。
3. 单一入口配合 `config_resolved.yaml`（训练启动时自动落盘到 `run_dir`）可保证数值口径与日志格式一致，避免多套脚本分叉漂移。

## 2. 四份 YAML 配置关键超参对照

所有配置位于 `code/reward/relevance/config/`，公共默认：`val_json=carousel_query_gen_res.json`、`max_images=4`、`eval_max_images=8`、`num_workers=8`、`select_metric=pairwise`、`amp=true`。

| 配置与对应脚本 | 训练集 & `train_ids_file` | 模型与融合 | Loss 权重 | 训练设定与产物 |
|---|---|---|---|---|
| `relevance_rm_finetune.yaml`<br>（`train_relevance_rm_finetune.sh`） | `..._train.json`<br>`url_disjoint.json`<br>（脚本设 `max_train_groups=8000`） | `mode=lora`<br>`fusion=max` | `λ_pair=0.5`<br>`λ_list=0.2` | `epochs=1, batch=8, lr=1e-4`（脚本覆盖 `full` 用 `1e-5`/`2e-5` 及 loss 消融）；输出 `tmp/output/<run>/` |
| `relevance_rm_fusion.yaml`<br>（`train_relevance_rm_fusion.sh`） | `..._train_res.json`<br>`url_disjoint_p50.json` | `mode=lora`<br>`fusion=max`（脚本扫 `max`/`mean`/`mlp`/`attn`） | `λ_pair=0.5`<br>`λ_list=0.2` | `epochs=2, batch=8, lr=1e-4`（H14 覆盖为 `batch=4, grad_accum=2`）；输出 `tmp/output/<run>/` |
| `relevance_rm_hard.yaml`<br>（`train_relevance_rm_hard.sh`） | `..._train_res.json`<br>`url_disjoint_p50.json` | `mode=lora`<br>`fusion=max`（脚本透传 `$FUSION`） | `λ_pair=0.5, λ_list=0.2`<br>`hard_pair_gamma=1.0`<br>`λ_hard=0.2, margin=0.05` | `epochs=2, batch=8, lr=1e-4`（脚本分别置 0 对比 `control` / `hard_pair` / `hard_neg` / `hard_both`） |
| `relevance_rm_scale.yaml`<br>（`train_relevance_rm_scale.sh`） | `..._train_res.json`<br>`url_disjoint.json` | `mode=lora` | `λ_pair=0.5`<br>`λ_list=0.2` | `epochs=2, batch=8, lr=1e-4`（脚本通过 `--train-ids-file` 切换 `p25` / `p50` / `100%`） |

## 3. 运行方式

```bash
# 查看全部参数（与 YAML 键一一对应，- 写成 _）
.venv/bin/python -m code.reward.relevance.train.train_relevance_rm --help

# 使用 YAML 配置启动，并用 CLI 覆盖局部参数
HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache \
.venv/bin/python -m code.reward.relevance.train.train_relevance_rm \
  --config code/reward/relevance/config/relevance_rm_finetune.yaml \
  --run-name smoke --max-train-groups 100 --max-val-groups 50 --num-workers 0
```

## 4. 依赖数据与产物

- **依赖数据**：`tmp/benchmark/20261001_20261030_feed/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/` 与 `tmp/cache/data/images/`。
- **输出产物**：`<out_dir>/<run_name>/` 下生成以下文件：
  - `config_resolved.yaml`：YAML 配置经 CLI 覆盖后的最终生效配置
  - `args.json` / `train_log.txt`：完整 CLI 参数快照与训练/评测日志
  - `best.pt`：按 `select_metric` 选出的最优模型 checkpoint
  - `metrics.json` / `predictions.csv` / `*.png`：验证集指标、逐条预测及混淆矩阵/排序一致性图
- **配置校验单测**：修改配置或入口参数后可运行 `.venv/bin/python -m unittest code.reward.relevance.tests.test_relevance_config` 验证所有 YAML 解析与 CLI 覆盖。
