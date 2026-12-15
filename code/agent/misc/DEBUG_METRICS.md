# GRPO 训练 debug 指标说明

`code/agent/eval/metrics.py` 只做观测：包装 `GRPOTrainer._plan_loss` 与 `run_step`，
从训练循环本来就会写出的 `samples.jsonl` 里回读明细。**不改 GRPO 数学、reward
计算和采样逻辑**。

## 产物位置

```
tmp/output/rl/<run>/
  step_metrics.jsonl     每 step 一行（累计所有指标）
  cases.jsonl            每 case × 每 plan 一行
  samples.jsonl          rollout 原始明细（旧有）
  sm_trace.jsonl         nvidia-smi 采样（旧有，SM_TRACE=on 时）
  metrics_summary.json   summary.py 汇总结果
  viz/viz_manifest.json  给可视化页面的累计 manifest
  cases/<case_id>/step<k>_plan<i>_img<n>.png   持久化出图
```

`train_planner_policy_step.py --mode train` 会自动挂上 collector；非 train 模式（`rollout` /
`acceptance` / `bench`）只落持久图，不写上面三份指标文件。

## step_metrics.jsonl 字段

进度与耗时（单位秒，`null` 表示该后端没有这个量）：

| 字段 | 定义 | 来源 / 算法 | 异常阈值 |
|---|---|---|---|
| `step` | 训练步号 | 训练循环 | — |
| `cases` | 本 step case 数 | 统计 | — |
| `plans` | 本 step plan 数（含解析失败） | `samples.jsonl` 行数 | 期望 `cases × group_size` |
| `images` | 成功落盘图片数 | `image_records` 中存在的文件 | 期望 `plans × imgs_per_plan` |
| `elapsed` | 整步墙钟 | `step_seconds` | — |
| `gen_seconds` | policy 采样耗时 | scheduler/grpo | 占比 >50% 说明 decode 慢 |
| `logprob_seconds` | 旧/新 logprob 前反向 | `_case_loss` | 异常大说明 batch/chunk 配置差 |
| `flux_seconds` | FLUX 渲染耗时（各 replica 累加） | rollout | 占比 >50% 是常见瓶颈 |
| `ctr_seconds` | CTR reward 推理耗时 | `score_plan` | 占比 >30% 说明 reward 模型太重 |
| `drain_seconds` | 最后一批采样结束→step 结束 | scheduler marks | **>60s 说明出图副本不够**（见排障） |
| `step_seconds` | 整步墙钟（重复 `elapsed`） | 训练循环 | — |

优化相关：

| 字段 | 定义 | 异常阈值 |
|---|---|---|
| `mean_reward` / `std_reward` | 本 step 所有 plan 的 reward 均值/总体标准差 | `std≈0` 说明组内无信号 |
| `reward_min` / `reward_max` | 最小/最大 reward | 长期 min=max 说明 reward 饱和 |
| `adv_spread` | `max(adv)-min(adv)`；`adv=(r-mean)/(std+1e-6)` 按 case 组内标准化 | ≈0 → 优势坍塌 |
| `loss` | PPO-clip loss（各 case 求和后按 case 数平均） | NaN/持续增大异常 |
| `ratio_mean` | `exp(new_lp-old_lp)` 的 token 均值（所有 completion 平均） | 偏离 1 太远见 `clip_frac` |
| `ratio_max` | 单个 token 的最大 ratio | >`1+eps` 很多 → 策略跳变 |
| `clip_frac` | 被 PPO 截断的 token 比例：`ratio` 落在 `[1-eps,1+eps]` 之外 | **>0.2** 说明单步更新过大 |
| `kl` | 每 token `exp(logr)-logr-1`（`logr=old-new`）的均值；`kl_coef=0` 时为 0 | 突增说明分布漂移 |

策略是否真的更新：

| 字段 | 定义 | 异常阈值 |
|---|---|---|
| `lora_norm_before` / `lora_norm_after` | 该 step 前后 LoRA 参数全局 L2 范数 | — |
| `lora_delta` | `after-before`（兼容旧名 `lora_norm_delta`，finalize 时回填） | **=0 说明没有更新** |

采样健康度：

| 字段 | 定义 | 异常阈值 |
|---|---|---|
| `parse_fail_rate` | `plan` 解析失败 plan 数 / 总 plan 数 | **>5%** 说明格式回归 |
| `plan_tokens_mean` | completion token 数均值 | 接近 `max_new_tokens` 说明没停 |
| `prompt_words_mean` | 仅解析成功 plan 的图片 prompt 词数均值 | 过低说明 prompt 退化成空话 |
| `dup_rate` | 同 case 内 G 条 plan 两两文本 Jaccard≥0.85 的比例，再对 case 平均 | **>0.5** 说明组内塌缩、无探索 |

资源（来自 `SmSampler` 的 step 窗口；不开 SM_TRACE / 无 nvidia-smi 时为 `null`）：

| 字段 | 定义 |
|---|---|
| `peak_mem_mib_per_gpu` | `{gpu: 本 step 显存峰值 MiB}` |
| `sm_mean_per_gpu` | `{gpu: SM 利用率均值 %}` |
| `sm_frac_ge_40` | `{gpu: SM≥40% 的采样占比}`，平台回收阈值关注 <0.35 |

reward hacking 监控：

| 字段 | 定义 | 异常阈值 |
|---|---|---|
| `corr_reward_vs_tokens` | 本 step 所有 plan 的 reward 与 token 数的 Pearson 相关 | **abs(r)>0.9** 高度可疑 |
| `corr_reward_vs_imgs` | reward 与出图数（`images_count`）的 Pearson 相关 | 同上 |
| `ctr_mean` / `ctr_std` | reward 分布均值/标准差（reward 即 CTR 相对分，失败为 0） | 与 `mean_reward/std_reward` 对照 |

> 大多数 reward 是**同广告内相对分**，跨 case 的均值没有绝对意义；趋势和组内
> 标准差才是有效信号。

## cases.jsonl 字段

每 case × 每 plan 一行：

| 字段 | 含义 |
|---|---|
| `case_id`, `step`, `plan_idx` | 主键 |
| `tokens` | completion token 数 |
| `prompt_words` | 该 plan 所有图片 prompt 的词数 |
| `ctr` | plan 组级 CTR reward（失败 plan 为 0） |
| `adv` | 组内标准化优势 |
| `parse_ok` | plan 是否解析成功 |
| `images_count` | 成功落盘图片数 |
| `images` | 持久化绝对路径列表 |
| `render_seconds` | 该 plan 图片生成累计秒数 |

## viz/viz_manifest.json

每 step 覆盖写（原子替换），累计所有 step：

```json
{"run": "...", "step_count": 2, "cases_count": 4, "group_size": 4,
 "imgs_per_plan": 2,
 "groups": [{"case_id": "...", "site": "evlofitness.com", "query": "...",
             "ref_images": ["/abs/ref_0.jpg"],
             "step": 0, "reward_mean": 2.67, "reward_std": 1.13,
             "samples": [{"plan_idx": 0, "plan_titles": ["..."],
                          "plan_subtitles": ["prompt1", "prompt2"],
                          "prompts": ["prompt1", "prompt2"],
                          "images": ["/abs/step0_plan0_img1.png"],
                          "ctr": 1.1, "adv": -1.34, "tokens": 68,
                          "parse_ok": true}]}]}
```

说明：当前 policy 的输出 schema 只有一段 `plan` 文本 + 每图 `prompt`，没有独立的
标题/副标题字段，因此 `plan_titles = [plan 文本]`、`plan_subtitles = prompts`
（一一对应 `prompts`）。若后续 policy schema 增加标题字段，只需改
`metrics._merge_viz`。

## 汇总

```bash
python code/agent/eval/summary.py --run tmp/output/rl/<run>
```

输出 `metrics_summary.json` 和终端表：各阶段耗时占比、瓶颈（>50%）、reward
趋势（首末值/slope）、吞吐（图/分钟、plan/小时、step/小时）、逐步表格、告警。

> `overlap=1` 时 policy 采样与 FLUX 渲染并行，各阶段秒数之和会大于墙钟；
> 表格里的“share”是**已计量阶段耗时内部**的占比，不是墙钟占比。

## 排障指引

- `drain_seconds > 60`：GPU0 采样早就结束，还在等 FLUX 出图。检查
  `flux_replicas_config` 是否远小于计划数；增加 FLUX replica 或调大
  `--case-batch` 让更多 plan 同时在飞。
- `flux_seconds` 占 >50%：正常渲染瓶颈。看 `samples.jsonl` 的
  `image_records[].seconds`，单图 >20s 通常是步数 `FLUX_STEPS` 太高或权重没在本地盘。
- `clip_frac > 0.2` 或 `ratio_max` 远大于 `1+eps`：策略单步跳变。降 `--lr`，
  检查 reward 尺度（同 case 组内是否混入了不同量纲）。
- `dup_rate > 0.5`：组内 G 条 plan 几乎一样，GRPO 没有可比较的信号。升
  `--temperature`、检查 prompt 模板或 policy 是否过拟合。
- `corr_reward_vs_tokens` 绝对值高：模型在靠变长/变短刷分。看
  `prompt_words_mean` 与 `plan_tokens_mean` 是否同步漂移。
- `std_reward≈0` / `adv_spread≈0`：组内 reward 全相同，loss 梯度为 0；确认 CTR
  是否返回了常数（reward model 未加载时 `score=None` 会全部记 0）。
- `lora_delta=0`：本 step 没有有效梯度或优化器没执行；先看 `loss` 是否有限、
  `parse_fail_rate` 是否 100%。
- `parse_fail_rate > 5%`：抽样格式回归。`samples.jsonl` 的 `plan_errors` 有具体
  原因；必要时降 temperature 或检查 chat template。
- 资源字段全 `null`：`--sm-trace off`、nvidia-smi 不可用，或走的是串行
  `GRPOTrainer`（该方法没有 step 级 SM 窗口；`run_serial` 事后补的
  `sm_gpu{i}_mean/frac40/mem_peak_gpu{i}` 会被 finalize 回填成聚合字段）。
- `images` 少于 `plans × imgs_per_plan`：有 plan 解析失败或出图失败。看
  `cases.jsonl` 对应行的 `images_count` 和 `samples.jsonl` 的 `errors`。