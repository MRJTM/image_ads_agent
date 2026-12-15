# `code/reward/relevance/trainer/`

本目录是 HF 形态 Trainer 实现（`relevance_rm_trainer.py`），入口在 `../train/`（禁止在本目录放 CLI 或直接运行）。

## 文件清单

- `relevance_rm_trainer.py`：提供 `TrainingArguments`、`TrainerCallback`、`TrainerControl`、`Trainer` 以及 `forward_scores`、`compute_loss`、`hard_negative_loss`、`current_tau`、`fit_thresholds`、`assign_levels` 与评测/画图工具。

## 1. 为什么不继承 `transformers.Trainer`

本仓库模型不是 `PreTrainedModel`（由 CLIP 双塔 + `CarouselFusion` + 可学习 `log_tau` 组成），ckpt 为自定义 `torch.save` 格式且被 eval harness 与 `scorer.py` 依赖；同时 HF 的 AMP / 梯度累积语义会改变数值，导致历史 run 不可比。因此照 HF 的 API 形状（`TrainingArguments` / `TrainerCallback` / `TrainerControl` / `Trainer`）自有实现并保留原训练循环。

## 2. 损失函数与四个训练变体的差异

总损失在 `compute_loss()` 中计算：
`L = L_reg + λ_pair · L_pair + λ_list · L_list + λ_hard · L_hard`

- **`L_reg`**：`smooth_l1_loss(score, y, beta=huber_delta=0.1)`，监督 `score = sigmoid(cos / tau)` 拟合审计分。
- **`L_pair`**：同一 carousel 内满足 `y_i - y_j > pair_margin(0.1)` 的 query 对，计算 `-logsigmoid((s_i - s_j) / pair_tau)` 并按 `dy = y_i - y_j` 加权。当 `hard_pair_gamma > 0` 时，乘以 focal 权重 `(1 - sigmoid(ds / pair_tau))^gamma` 聚焦误序难对。
- **`L_list`**：同一 carousel 的有效 query 上，对 `y / list_tau` 与 `score / list_tau` 做 softmax KL 散度。
- **`L_hard`（`hard_negative_loss`）**：仅当 `lambda_hard > 0` 时开启，使用均值池化图特征 `c_mean` 在 batch 内寻找「同 `l2` 类目、不同 `campaign_id`」的最难负样本，计算 `softplus(neg - pos + hard_margin)`。

| 变体 | `mode` / `lr` / `epochs` | Loss 权重差异 | 其他训练设置差异 |
|---|---|---|---|
| `finetune` | `lora`(`1e-4`) vs `full`(`1e-5`/`2e-5`)，`epochs=1` | 消融 `reg`(`0/0`)、`pair`(`0.5/0`)、`list`(`0/0.2`)、`default`(`0.5/0.2`) | `max_train_groups=8000`；首组 run 设 `--eval-baseline` |
| `fusion` | `lora`、`1e-4`、`epochs=2` | 固定 `λ_pair=0.5, λ_list=0.2` | 对比 `max`/`mean`/`mlp`/`attn` 与 L14/H14（H14 用 `batch=4, grad_accum=2`） |
| `hard` | `lora`、`1e-4`、`epochs=2` | 对比 `control`、`hard_pair`(`gamma=1.0`)、`hard_neg`(`λ_hard=0.2`)、`hard_both` | `hard_margin=0.05`，其余同基线 |
| `scale` | `lora`、`1e-4`、`epochs=2` | 固定 `λ_pair=0.5, λ_list=0.2` | 仅变训练集比例（25%/50%/100%），`scale_25` 跑 `--eval-baseline` |

> 代码不设早停（early stopping），固定跑完 `num_train_epochs`，每轮结束后评估并保留最优轮。

## 3. 训练循环细节与产物保存

- **空 batch 与梯度累积**：
  - `collate` 返回 `None` 时，训练与评测循环均直接 `continue` 跳过。
  - 训练步按 `loss / gradient_accumulation_steps` 反传，每累积满步数执行 `clip_grad_norm_(params, 1.0)` + `optimizer.step()`；epoch 末尾若有余数步（`n_steps % gradient_accumulation_steps != 0`）会补做一次更新。
  - 优化器为 `AdamW`（`weight_decay=1e-4`），`--amp` 仅在 CUDA 下启用 `bfloat16` autocast。
- **选模指标与 ckpt（`save_model`）**：
  - 每个 epoch 用 `calib_dataset` 拟合 4 档阈值（`fit_thresholds`）并在 `eval_dataset` 上计算 4 类准确率、macro F1 与 within-carousel pairwise 一致性。
  - 按 `select_metric`（配置中均为 `pairwise`，可选 `accuracy`）选最优轮并覆盖写 `best.pt`。
  - `best.pt` 包含：`model`（`lora` 模式仅存含 `"lora_"` 的参数字典；`full` 模式存完整 `state_dict`）、`fusion`、`fusion_mode`、`clip_name`、`mode`、`tau`、`args`、`metrics`。
  - 同步写出 `metrics.json`、`predictions.csv` 及 4 张图（`confusion_matrix.png`、`confusion_matrix_cv.png`、`pairwise_consistency.png`、`score_by_level.png`）。

## 4. 评测口径与回调接口

- **5 折 OOF 阈值交叉验证（`cv_predict` / `cv_accuracy`）**：除在 `calib_dataset` 上拟合单一阈值外，评测还会按 `carousel_id` 做 5 折交叉验证，报告 `accuracy_cv` 与 `confusion_matrix_cv` 以避免阈值过拟合。
- **HF 形态回调（`TrainerCallback`）**：支持 `on_train_begin`、`on_step_end`、`on_evaluate`、`on_save`、`on_train_end` 钩子；`save_state()` / `load_state()` 支持保存与恢复优化器及 `state`。
- **调用边界**：仅由 `code.reward.relevance.train.train_relevance_rm` 驱动训练，以及由 `code.reward.relevance.eval.plot_finetune_results` 复用绘图函数。
- **输入输出约定**：`train()` 结束时若未产生有效 `best` 模型将抛出 `SystemExit("no best model")`，正常则返回 `(best_metric, metrics_dict, rows)`。
- **日志输出**：所有 `[baseline]` / `[train]` / `[eval]` / `[save]` 进度均同步追加写入 `<output_dir>/train_log.txt`。
