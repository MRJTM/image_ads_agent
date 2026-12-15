# `code/reward/ctr/trainer/` — HF 形态 Trainer 与训练循环差异

本目录提供 HuggingFace `Trainer` API 形态的自有训练器实现，入口在 `../train/`，不可直接作为 CLI 运行。

## 为什么不继承 `transformers.Trainer`

1. 本仓库 CTR Reward Model 不是 `PreTrainedModel`；
2. checkpoint 是自定义 `torch.save` 格式且被 eval harness 依赖；
3. HuggingFace `transformers.Trainer` 的 AMP / 梯度累积语义会改变数值，导致历史 run 不可比。

因此按 HF Trainer API 形状自有实现（`TrainingArguments` / `TrainerCallback` / `TrainerControl` / `Trainer`），并将训练循环原样搬入 `Trainer.train()`，保证数值逐行等价。

## 设备约束（owner 硬规则：训练入口禁止 CPU 兜底）

Trainer 本身与设备无关（单测直接用 `cpu`），但**训练入口**不允许静默回落 CPU：

- `--device` 默认是 `cuda`；`--device auto` 在无 CUDA 时直接报错，不再返回 cpu；
- `--device cpu` 必须同时给 `--allow-cpu`，否则报错；给了会打印 `[WARN] 使用 CPU 训练`；
- CPU 只允许单测与 ≤20 步合成 smoke，200 步等价验证也必须跑在 GPU 调试机上。

`ctr_rm_trainer.py` 只负责训练循环，不解析 `--device`；这条约束落在 `../train/` 各入口的 `pick_device` / `cmd_train` 与 `tests/test_v5_model.py::test_device_no_cpu_fallback`。

## 文件清单

- `ctr_rm_trainer.py`：`TrainingArguments`、`TrainerCallback`、`TrainerControl`、`Trainer` 与 `lr_factor`（5% 线性 warmup + cosine）；以及断点续训的 `save_state()` / `load_state()` / `resolve_resume()` / `ResumeMismatch`。

## 各版本训练循环对照（`Trainer` vs 自带循环）

目前**仅 v5（`train_ctr_rm_v5.py`）使用 `ctr_rm_trainer.py`**；v1–v4 及 `plan_rm_cv.py` 均使用各自脚本内的原生训练循环：

| 版本 / 入口 | 训练循环位置 | Batch / 累积 / 精度 | 梯度裁剪 / LR 调度 | 选模与 Checkpoint 写入字段 |
|---|---|---|---|---|
| **v5（主线）** `train_ctr_rm_v5.py` | `ctr_rm_trainer.Trainer.train()` | `batch=128`（无梯度累积）；fp32 训练 + frozen Qwen 表 bf16 | `clip_grad_norm_(5.0)`；`lr_factor`（`warmup=0.05` 线性升 + cosine） | 按 val `inter_auc` 严格更优保存 `ckpt.pt`：`model`、`config`、`vocab`、`id_fields`、`dims`、`step`、`val`、`train`、`created_at` |
| **v1** `train_ctr_rm_v1.py` | `train_ctr_rm_v1.main()` 内联循环 | `batch=256`（无梯度累积）；fp32 | 无显式 grad clip；固定学习率 AdamW（无 warmup/cosine） | 默认禁用早停（写末步 `ckpt.pt`）；`--internal-val-frac>0` 时按 `--select-metric` 存 `best.pt`：`model`、`vocab`、`struct_dim`、`feature_flags`、`config` |
| **v1-noattr (83d)** `train_ctr_rm_v1_noattr.py` | `cmd_train()` 内联循环 | `batch=128`（无梯度累积）；fp32 | `clip_grad_norm_(5.0)`；5% warmup + cosine | 无 val / 无早停，取末步存 `ckpt.pt`：`model`、`model_kind`、`struct_dim`、`dim`、`vocab`、`cat_fields`、`settings` |
| **v2 / v3 / v3.2** `ctr_rm_v2/v3/v3_2.py` | 各模块 `run_one()` 内联循环 | `batch=128`（无梯度累积）；fp32 | `clip_grad_norm_(5.0)`；5% warmup + cosine | 固定预算取末步存 `best.pt`：`model`（`state_dict`）、`model_kind`、`struct_dim`、`settings` 等（v3/v3.2 含 `text_mode`/`proj_dim`） |
| **v4 (83d / step3 / listwise)** `train_ctr_rm_v4*.py` | `ctr_rm_v4.run_pairwise` / `run_listwise` | pairwise `batch=128`；listwise 按 unit 数打包 `batch_units=128`；fp32 | `clip_grad_norm_(5.0)`；5% warmup + cosine | 固定步数取末步存 `ckpt.pt`：`model`、`model_kind`、`struct_dim`、`dim`、`attr_dim`、`vocab`、`cat_fields`、`config`、`settings` |
| **plan-only CV** `plan_rm_cv.py` | `plan_rm_cv.run_one()` 内联循环 | `batch=128`（无梯度累积）；fp32 | `clip_grad_norm_(5.0)`；5% warmup + cosine | 按 fold val AUC 选优存 `best.pt`：`model`、`cfg`、`struct_dim`（按代码推断） |

## `Trainer` 关键实现细节

1. **优化器与采样**：`Trainer.train()` 默认创建 `AdamW(self.model.trainable_parameters())`，通过传入的 `stream.next()` 获取每步 batch 索引，不引入 `DataLoader` 多进程随机性。
2. **日志与评测回调**：每 `logging_steps` 写 `train_log.jsonl`，每 `eval_steps`（及末步）调用 `train_fn` / `val_fn` 写 `val_log.jsonl`，并通过 `TrainerCallback` 触发 `on_step_end` / `on_save` 等钩子。
3. **Checkpoint 安全保存**：仅在 `BestTracker.update(step, val_inter_auc)` 返回 `is_best=True` 时调用 `save_model()` 覆盖 `ckpt.pt`（不保存冻结 Qwen 大表，保持轻量）。
4. **控制流钩子**：`TrainerControl` 暴露 `should_evaluate`、`should_log`、`should_save`、`should_training_stop`，支持回调在不改主循环的前提下中止训练或追加监控。
5. **随机数与可复现性**：每个 seed 在外部设好 `torch`/`numpy`/`random` 种子并关闭异步 DataLoader，保证同配置下多臂可逐位对齐。

## `TrainingArguments` 常用字段

- `output_dir`：单 seed 模型与日志输出目录（如 `<out>/<arm>/seed_42/`）
- `per_device_train_batch_size`：训练 batch 大小（v5 默认 `128`）
- `learning_rate` / `weight_decay` / `max_grad_norm`：优化器与梯度裁剪超参
- `num_train_steps` / `warmup`：`lr_factor` 调度总步数与线性 warmup 比例
- `eval_steps` / `logging_steps`：验证集评测与 loss 记录步频
- `state_every`：每隔多少步原子写一次 `trainer_state.pt`；`0`（默认）= 跟 `eval_steps` 一致

## 断点续训：`trainer_state.pt`

调试/正式 pod 会被平台按 2h 滚动 SM 或 ~5h 硬上限回收，因此训练支持「全状态」断点续训。与 `ckpt.pt` 不同，这个文件**不是**选模产物，只用于崩溃后恢复。

### 何时写、写到哪

- 每 `state_every` 步写一次（默认 = `eval_steps`，v5 正式配置即 200 步），末步也会写；
- 文件名固定 `<output_dir>/trainer_state.pt`（常量 `STATE_FILE`），先写 `trainer_state.pt.tmp` 再 `os.replace()` 原子替换——进程在写盘中途被杀只会留下 `.tmp`，不会损坏已提交的文件；
- 写盘发生在该步的日志/评测之后，所以**已提交的历史与 checkpoint 里的 `global_step` 严格对应**；
- 训练跑满 `num_train_steps` 后：`TrainingArguments.clean_state=True`（两个训练入口默认开）会删掉 `trainer_state.pt`——完成与否看 `done.json`，状态文件只在「中途被杀」时有意义，留着白占共享盘；直接构造 `Trainer` 时默认 `clean_state=False`，便于单测/调试保留现场。提前 `should_training_stop` 的训练不删，保证还能续。

### 文件内容

`torch.save` 的 dict（`format="ctr_rm_trainer_state"`、`version=2`）：

| key | 内容 |
|---|---|
| `fingerprint` | 配置 + 模型结构指纹（见下） |
| `state` | 训练循环状态：`global_step`、`best_step`、`best_metric` |
| `model` / `optimizer` / `base_lrs` | 模型 `state_dict`、AdamW 状态、每个 param group 的基准学习率 |
| `best_tracker` | `BestTracker` 的 `mode/best_step/best_val/n_evals` |
| `log_history` | Trainer 内部的 `log_history` |
| `stream` | `PairStream` 的 `rng.bit_generator.state` **以及** `_perm` / `_cur`（当前 epoch 置换与游标） |
| `rng` | Python / numpy / torch CPU / torch CUDA 全局 RNG 状态 |
| `elapsed_s` / `buffers` | 累计耗时、`run_loss`、`grad_norm`、`n_eval`、`n_ckpt` 等统计量 |
| `created_at` | 写入时间（仅供人看） |

只存 `rng` 不存 `_perm`/`_cur` 是不够的：`PairStream` 当前 epoch 的置换在内存里，恢复后第一步的 batch 就会变，续训无法逐位一致。

### 指纹覆盖什么（不一致就拒训）

`config_fingerprint()` 记录：`state_version`、`model_class`、`model_structure_md5`（`state_dict` 的键 + 形状 + dtype 的 md5）、`n_model_tensors`、`num_train_steps`、`per_device_train_batch_size`、`learning_rate`、`weight_decay`、`warmup`、`max_grad_norm`、`seed`、`eval_steps`、`logging_steps`、`n_train_pairs`。

这些字段任意一个变化，「不中断」的训练轨迹本身就已经不同，续训不能再声称逐位一致，所以一律视为不匹配。

### 怎么续

```python
from code.reward.ctr.trainer.ctr_rm_trainer import resolve_resume
path, why = resolve_resume("auto", out_dir, redo=False)   # auto：有文件就续，没有返回 (None, 原因)
trainer.train(resume_from_checkpoint=path, resume_auto=True)
```

`Trainer.train(resume_from_checkpoint=..., resume_auto=False)` 的行为：

1. `_read_state()` 读盘并校验 `format` 与指纹；不通过 → 抛 `ResumeMismatch`（`resume_auto=False`）或打印 `[resume] auto 忽略 ... 并从头开始：<原因>` 后从 0 步开始（`resume_auto=True`）；
2. 通过 → `_apply_state()` 恢复 model / optimizer / base_lrs / best / 计数器 / `PairStream` / 全局 RNG；
3. 丢弃 `train_log.jsonl`、`val_log.jsonl` 里 `step > global_step` 的**未提交尾巴**（上次落盘之后写的），已提交历史一条不删，然后以 `"a"` 追加；
4. 主循环 `for step in range(start_step, steps)`，`lr_factor(step, steps, warm)` 按**全局步**计算，所以 lr 轨迹与不中断完全一致。

`ckpt.pt` 与 `done.json` 不参与续训；被杀时它们可能落后甚至不存在。

### 什么时候会拒绝续训（不会静默从头开始）

- 文件不存在（`auto` 会打印「不存在」原因）；
- 文件不是本格式（旧 checkpoint、`ckpt.pt` 指错、被截断/损坏 → `torch.load` 或 `format` 校验失败）；
- 指纹不一致：改了 `num_train_steps`、batch、lr/wd/warmup、seed、`eval_steps`、训练 pair 数，或模型结构（层/维度/dtype）变了；
- 显式传 `--resume <path>` 时以上任一情况直接抛 `ResumeMismatch`；只有 `--resume auto` 才会「打印理由 + 从头开始」；
- `--redo` 会忽略 `auto` 的已有状态文件。

### 逐位一致的前提

- 同一硬件/软件栈：换 GPU 型号、卡数变化、换 torch 版本、non-deterministic kernel 都可能引入末位差异；卡数从 N 变 M 时只恢复 0 号卡 CUDA RNG 并打印警告；
- `trainer_state.pt` 与日志必须在共享盘（pod 本地盘会随回收丢失）；
- 续训时不要动 `config_resolved.yaml` 里的训练超参（指纹会拦住，但 `auto` 会退化成从头跑，白跑）。

## 用法（由 `../train/` 调用）

```python
from code.reward.ctr.trainer.ctr_rm_trainer import Trainer, TrainingArguments

args = TrainingArguments(
    output_dir=out_dir,
    per_device_train_batch_size=128,
    learning_rate=1e-4,
    num_train_steps=9200,
)
trainer = Trainer(model=model, args=args, train_dataset=..., optimizer=opt, val_fn=val_fn, train_fn=train_fn)
trainer.train()
```

## 注意事项

- **v5 定稿（2026-12-14）不改变训练循环**：定稿配置是 `../config/ctr_rm_v5_final.yaml`（三融合开关全关、
  `text A+B`、`ocr off`、`text_encoder clip`、`seeds [42,43,44]`、9200 步）。因为三个开关全关时不构造任何新模块、
  不额外消耗 RNG，`Trainer.train()` 与 `ctr_rm_v5_both_formal.yaml` 同一 seed 下逐位等价（300 步冒烟
  `metrics.json` 全字段 + 三个 scores 数组 + ckpt 张量逐位相同）；结构常量由 `../tests/test_v5_final_freeze.py` 看守。
- 本目录不包含 CLI 入口，训练请统一通过 `../train/` 下的脚本启动。
- 若需调整优化器或调度逻辑，需同步核对 `train_ctr_rm_v5.py` 中 `frozen_hp_md5` 与单测对齐。
