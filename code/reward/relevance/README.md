# Relevance reward model

## 正式使用版本（2026-11-11 起）

**以后相关性 reward 打分/排序统一使用本版本：直接 fine-tune 100% URL-disjoint 的 CLIP-L/14 双塔（max-cos）。**

- **Checkpoint**：`tmp/output/20261109_071016_relevance_clip_scale/runs/base_100/best.pt`
  （LoRA adapter，约 39MB；`mode=lora`，`tau=0.062106`）。
- **训练数据**：`carousel_query_train_ids_url_disjoint.json` 全部 19,859 个 carousel × 20 query，2 epoch。
- **训练 setting**：CLIP-L/14；LoRA r=16 / α=32 / dropout=0.05，注入
  q/k/v/out_proj + fc1/fc2；lr=1e-4；Huber(δ=0.1) + 0.5·pairwise
  (margin=0.1, τp=0.1) + 0.2·listwise (T=0.15)；batch-groups=8、grad-accum=1、
  max-images=4、max-queries=20、bf16、1×H100。
- **推理 setting**：carousel 最多 8 张图；query 走 text tower、每张图走 image tower；
  `max_cos = max_i cos(query, image_i)`；reward `s = sigmoid(max_cos / 0.062106)`；
  4 类阈值（作用在 `max_cos` 上）`[-0.1126188, 0.0019526, 0.0725794]`：
  `max_cos >= 0.0725794` → 高相关，`>= 0.0019526` → 中相关，
  `>= -0.1126188` → 低相关，否则不相关。如果直接用 `s` 分档，阈值需做
  `sigmoid(t / 0.062106)` 变换。
- **验证结果**（999 个可用 carousel × 20 query）：
  - 整体：4 类准确率 **0.6689**（acc_cv），pairwise **0.9061**。
  - 多图（n_images≥2，288 个可用 carousel）：4 类准确率 **0.7035**，pairwise **0.9216**。
  - 单图（n_images=1）：4 类准确率 0.6538，pairwise 0.8999。
- **说明**：正式版本是 **max-cos + 直接 fine-tune**；mean/MLP/attention 融合、
  H14 encoder、hard_neg 都是实验版本，不作为默认。hard_neg 在同数据下能把多图
  acc 提升 +1.39pp，但仍低于本 100% 版本的 0.7035（-1.86pp），所以不替换正式版本。
  后续如果跑通 100% + hard_neg 并显著超过上述指标，再更新本段。
- **加载方式**：`torch.load(best.pt)` 后，把 `ckpt["model"]`（432 个 LoRA 权重）
  加载到相同 LoRA 配置的 CLIP-L/14；`ckpt["tau"]` 和
  `ckpt["metrics"]["thresholds"]` 直接使用；max-cos 不需要额外的 fusion 模块。
- **新版本验收线**：整体 acc_cv / pairwise、以及多图 acc / pairwise 至少超过
  **0.6689 / 0.9061** 和 **0.7035 / 0.9216**，且 bootstrap CI 不跨 0，才替换本版本。

## 当前内容

- `clip_baseline_eval.py`：CLIP-only 相关性 baseline。冻结 CLIP ViT-L/14，query 走 text tower，carousel 取预计算 image features 的最大 cosine；零训练。
- 验证集：1,000 个 carousel × 20 条 query（高/中/低/不相关各 5 条），来自
  `tmp/benchmark/20261001_20261030_feed/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_res.json`；
  GT score 在 `carousel_query_gen_scores.json`。

## 运行

```bash
python3 code/reward/relevance/eval/clip_baseline_eval.py
```

默认输出到 `tmp/output/<date>_<time>_relevance_clip_baseline/`：

- `predictions.csv`：每条 query-carousel 的 GT label/score、预测 cosine、映射后的 0–1 分、预测等级。
- `metrics.json`：4 类准确率、per-class P/R/F1、混淆矩阵、within-carousel pairwise 排序一致性（整体 / 分等级对 / 分 gap）、score 分布。
- `confusion_matrix.png`、`pairwise_consistency.png`、`score_by_level.png`。
- `query_text_emb_l14.npz`：query 文本特征缓存（重跑时只编码新增 query）。

## 当前 baseline 结果（2026-11-06）

- 实际评测 19,980 对（999/1,000 个 carousel 有 CLIP 图像特征；1 个缺特征跳过）。
- 4 类准确率 **0.4997**，macro F1 **0.4886**；不相关召回 0.889，low/medium/high 召回 0.301/0.425/0.384。
- within-carousel 排序一致性整体 **0.8144**；按等级差：1 档 0.7375、2 档 0.8484、3 档 0.9768。
- 最弱：medium>low 0.5991、high>medium 0.6602；最强：相关等级 > 不相关 0.953–0.977。

## 环境

- CLIP-L/14 从本机共享 HF cache 读取：`HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache`（脚本已设默认值，可用环境变量覆盖）。
- 图像特征直接复用 `tmp/benchmark/20261001_20261030_feed/feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz`，不需要重新跑视觉编码。

## CLIP 微调（relevance SFT）

`train_relevance_rm.py` 在 baseline 的双塔 CLIP-L/14 上做 relevance 微调：

- query 走 text tower，carousel 的每张图走 vision tower，query 与 carousel 的分数取
  所有图片 cosine 的最大值，`s = sigmoid(max_cos / τ)`，τ 可学习。
- loss：`L = Huber(s, y) + λ1·L_pair + λ2·L_list`
  - `L_pair`：同一 carousel 内、GT score 差 > margin 的 query 对，按 score 差加权做
    pairwise logistic ranking；
  - `L_list`：同一 carousel 的 20 条 query 上，对 GT score 的 softmax 分布做 listwise KL。
- 两种模式：`--mode lora`（peft LoRA，r=16，注入 q/k/v/out_proj + fc1/fc2）与
  `--mode full`（全量微调）。

训练集默认用 `carousel_query_gen_train.json` / `..._train_scores.json`；脚本支持
`--train-ids-file`，正式实验传 `carousel_query_train_ids_url_disjoint.json`，去掉与
验证集共享 external_url 的 carousel，避免品牌/商品记忆导致虚高。

```bash
# 单机 smoke（CPU 也能跑，但很慢）
HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache \
python3 -m code.reward.relevance.train.train_relevance_rm \
  --mode lora --max-train-groups 100 --max-val-groups 50 \
  --epochs 1 --batch-groups 2 --max-images 2 --num-workers 0

# 使用 YAML 训练配置（可叠加命令行覆盖）
python3 -m code.reward.relevance.train.train_relevance_rm \
  --config code/reward/relevance/config/relevance_rm_finetune.yaml \
  --run-name smoke --epochs 1

# 正式任务：1×H100，LoRA/full + loss 配比 grid
mlx job submitv2 --path code/reward/relevance/script/configs/mlx_relevance_ft_1g.yaml
```

每个 run 输出到 `<out-dir>/<run-name>/`：`metrics.json`、`predictions.csv`、
`baseline_metrics.json`（首个 run）、`confusion_matrix.png`、`best.pt`（LoRA 只存
adapter 权重 + τ）。入口脚本按 val within-carousel pairwise accuracy 选最优 tuning
配置，再用全部 URL-disjoint 数据跑 2 epoch。

环境：CLIP-L/14 读共享 HF cache；`peft` 缺失时入口脚本会装到
`tmp/env/pylibs/peft_pyXY`（`--no-deps`，不覆盖镜像的 torch/transformers/numpy）。
