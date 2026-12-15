# code/agent 环境说明（GRPO：Qwen3-VL-8B × FLUX）

本文件只描述**环境**，不涉及 `planner_policy.py / rollout.py / planner_policy_trainer.py / train_planner_policy_step.py` 的实现。

## 1. 两套 venv 的分工

| venv | 路径 | Python | 用途 | 内容 |
|---|---|---|---|---|
| 主 venv | `$M/.venv` | 3.11 | 历史 + 实际跑 RL/图像生成 | torch 2.6.0+cu124、transformers 4.57.6、torchvision 0.21.0、peft 0.22.0、accelerate 1.16.0、safetensors 0.8.0、sentencepiece 0.2.3、protobuf 7.36.2、pillow 13.0.0 |
| RL 隔离 venv | `$M/code/agent/script/envs/venv_rl` | 3.11 | **环境自检 / 依赖隔离验证** | 自己装 6 个包（peft/accelerate/safetensors/sentencepiece/protobuf/pillow），torch/transformers 从主 venv **只读继承** |

`$M = /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent`（= `/mlx_devbox/users/caozhijie.07/algo_code/image_ads_agent`，同一文件系统）。

> 现状说明：主 `.venv` 在本次工作前就已经有 peft/accelerate（RL 侧代码直接用它）。
> `venv_rl` 是为「不污染主 venv、可独立复现」准备的验证环境；两边导入的包版本一致。

## 2. venv_rl 的可复现创建方式

```bash
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd "$M"

# 1) 建 venv（base python3.11 没有 torch，--system-site-packages 继承不到主 .venv）
python3.11 -m venv --system-site-packages code/agent/script/envs/venv_rl

# 2) 显式把主 .venv 的 site-packages 加进 sys.path（只读继承 torch/transformers/torchvision）
echo "$M/.venv/lib/python3.11/site-packages" \
  > code/agent/script/envs/venv_rl/lib/python3.11/site-packages/_inherit_main_venv.pth

# 3) 只补装缺的包；--ignore-installed 防止 pip 因继承路径判定"已安装"而跳过，
#    --no-deps 防止把 torch/transformers 重新拉一遍
code/agent/script/envs/venv_rl/bin/python -m pip install --no-cache-dir --no-deps --ignore-installed \
  "peft==0.22.0" "accelerate==1.16.0" "safetensors==0.8.0" "protobuf==7.36.2" "pillow==13.0.0"

# 4) sentencepiece 0.2.3 内网镜像 (bytedpypi) 没有，走公网 pypi 单装
code/agent/script/envs/venv_rl/bin/python -m pip install --no-cache-dir --no-deps --ignore-installed \
  --index-url https://pypi.org/simple "sentencepiece==0.2.3"
```

结果：`venv_rl` 自身约 67 MB（不含继承的 torch），主 `.venv` 包数不变（359）。

### 关键坑
- `python3.11 -m venv --system-site-packages` 继承的是 **base interpreter** 的 site-packages，
  不是主 `.venv`。base 里只有 pip/setuptools，所以必须用 `_inherit_main_venv.pth` 显式桥接。
- `.pth` 是只读继承：在 venv_rl 里 pip 安装不会写回主 `.venv`。
- 不要给 venv_rl 装 CPU 版 torch：GPU 节点需要主 `.venv` 的 cu124 构建。

## 3. 模型权重与离线路径

| 名称 | 路径 |
|---|---|
| Qwen3-VL-8B-Instruct | `/mnt/bn/genai-global-apply-ml/zhijie/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd0.../` |
| HF cache 根 | `/mnt/bn/genai-global-apply-ml/zhijie/hf_cache`（`HF_HOME` / `HF_HUB_CACHE=$HF_HOME/hub`） |
| FLUX.2-dev | `$M/tmp/models/black-forest-labs/FLUX.2-dev` |
| FLUX-3-klein overlay | `$M/tmp/env/pylibs/imagegen_py311`（transformers 5.x + diffusers 0.42.1） |

Qwen3-VL-8B 权重是**实打实**的 17 GB / 4 个 safetensors 分片（`model.safetensors.index.json` 完整），
不是空壳。`check_env.py` 只读 config/processor，不加载权重。

离线时建议：
```bash
export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## 4. GPU 上跑训练时的环境变量

### 4.1 主进程（Qwen3-VL 策略 + GRPO）
```bash
export PATH=$M/code/agent/script/envs/venv_rl/bin:$PATH   # 或直接用 .venv/bin/python
export HF_HOME=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache
export QWEN_VL_DIR=/mnt/bn/genai-global-apply-ml/zhijie/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
export POLICY_DEVICE=cuda:0
export CTR_DEVICE=cuda:0
export HEARTBEAT=1
# 注意：父进程不要设置 PYTHONPATH 到 imagegen_py311，
# 否则 transformers 5.x overlay 会覆盖主进程需要的 4.57.6。
```

### 4.2 FLUX 出图子进程（由 rollout.FluxClient 拉起）
```bash
export GEN_DEVICE=cuda:1
export FLUX_MODEL=$M/tmp/models/black-forest-labs/FLUX.2-dev
export KLEIN_PYLIBS=$M/tmp/env/pylibs/imagegen_py311
export HB_SIZE=16384 HB_SLEEP=0.35
```
`flux_worker.py` 自己把 `KLEIN_PYLIBS` 插进 `sys.path`；父进程的 `PYTHONPATH` 保持干净。

### 4.3 批量/心跳
```bash
$M/code/image_gen/script/launch_keep_gpu_busy.sh 2 <logdir>
```

### 4.4 2026-11-30 修复引入的开关（默认全为新行为，置 `0` 回退旧行为）

| 变量 | 默认 | 作用 | 回退（=0）后 |
|---|---|---|---|
| `PLAN_RM_NIMG_FROM_CHUNKS` | `1` | RM 的 `n_img` 用 `min(len(chunks),8)/8`，与 CTR 训练集口径一致 | 用 `len(imgs)/8`（本轮线上恒为 0.25） |
| `PLAN_RM_JOIN_META` | `1` | 按 `carousel_id` 关联 `feature/<date>_plan_infer_gemini-3.8-flash/plan_pairs/pairs_ctr20.csv`，补 country / adgroup_text_language / adgroup_optimize_goal / inventory_type / ad_type / is_smb_advertiser / age_norm | 这些字段留空、age=0 |
| `PLAN_RM_TRAIN_QUERY` | `1` | query chunk 用 `plan_infer/<cid>.json` 的 Gemini 改写 query；`tower_query` 固定 `"[FEED]"`（与训练一致） | 用真实搜索词、query tower 用真实 query |
| `PLAN_RM_TITLE_VOCAB` | `1` | title 若不在训练缓存 `tmp/cache/data/text_emb.npz` 的 key 里（或为空），按训练口径当作 `[FEED]` | 真实 title 直接编码、空 title 回退 query |
| `RL_LORA_INIT_SEED` | `20261130` | 建 LoRA 前给 torch 全局 RNG 播种，保证各 rank 初始权重逐字节相同 | `0` = 不播种（各 rank 独立随机初始化）；此时指纹不一致只告警，**不会**报错退出 |
| `RL_LORA_INIT_CHECK` | `1` | 启动后比对各 rank 的 adapter 指纹，不一致直接报错退出 | `0` = 只打印告警不中断 |
| `RL_FEDAVG_RESET_OPT` | `1` | FedAvg 合并成功后清空 AdamW `state`（动量/方差） | `0` = 保留旧动量（合并后动量错配） |
| `RL_RECOMPUTE_OLD_LP` | `1` | old_logprobs 改用当前 HF 权重在 `no_grad` 下重算，首个 update 的 ratio 精确为 1 | `0` = 继续用 vLLM 返回的 old_logprobs（step0 clip 5~6%） |
| `RL_TIS` | `1` | 打开 TIS：每 token 乘 `min(exp(hf-vllm), RL_TIS_CAP)`（detach） | `0` = 只保留 old_lp 重算（ratio=1），不乘重要性权重 |
| `RL_TIS_CAP` | `2.0` | 截断重要性权重 `exp(hf-vllm)` 的上限（detach，不回传梯度） | 调大/调小该上限即可 |
| `LORA_DROPOUT` | `0.0` | RL 侧 LoRA dropout；训练口径里没有 dropout | `LORA_DROPOUT=0.05` 恢复旧值 |

新增指标：`mismatch_kl`（`mean(log p_vLLM - log p_HF)`，KL(q‖p) 的 k1 估计）、`tis_clip_frac`（`exp(hf-vllm) > RL_TIS_CAP` 的 token 占比），
一起写进 `run_step` 的 stats、`_case_loss` 返回 dict 与 `format_metrics` 输出（overlap 与非 overlap 两条路径都会聚合）。

### 4.5 2026-12-01 img-ctr reward 口径修复引入的开关（默认 = 新的严格行为）

| 变量 | 默认 | 作用 | 回退/放宽 |
|---|---|---|---|
| `IMG_REQUIRE_ALL` | `1` | 图像线：plan 的前 `imgs_per_plan` 张图（plan 本身少于该数则按 plan 张数）必须**本次渲染全部 ok** 才做 CTR 打分；部分失败 → `render_partial`，落动态 floor，并计入 `img_fail_rate` / `img_partial_n` | `0` = 只用本次 ok 的图打分（仍不会读到陈旧文件） |
| `IMG_REL_GATE_ON_ERROR` | `fail` | relevance gate 不可用 / 抛异常 / 返回 error 时直接抛 `RelGateError` 停训（训练和 val 同口径）；启动时 `relevance_readiness_probe` 先用合成图探活 | `degrade` = 继续，但该样本 `rel_pass=None` 保留 CTR，step 行写 `rel_gate_active=0` / `rel_error_n` / `rel_error_rate`，由 RunGuard 停 |
| `RL_UTIL_REL_ERR_MAX` | `0.2` | RunGuard `rel_gate` 判据：`rel_gate_active==0` 或 `rel_error_rate` 超过该值连续 `RL_UTIL_PATIENCE` 步 → 停训（只看带这些字段的图像线行，plan-ctr 行不受影响） | `0` = 只看 `rel_gate_active` |
| `IMG_REL_FAIL_BONUS` | `0.5` | 低相关样本 reward = 组 floor + 该值（原硬编码 0.5） | — |
| `IMG_REL_UNJUDGED` | `floor` | `degrade` 模式下未判定（`rel_error`）的样本**不算 legit**：状态 `rel_unjudged`，落组 floor，不参与 floor 计算（reward 层 fail-closed） | `ctr` = 保留 CTR 分（旧的 fail-open，须显式打开） |
| `RL_UTIL_MISMATCH_KL_P95_MAX` | `0.05` | RunGuard `tis_trust` 判据：`mismatch_kl_p95`（逐条补全 \|mean(logp_vLLM−logp_HF)\| 的 p95）超过该值连续 `RL_UTIL_PATIENCE` 步 → 停。`RL_RECOMPUTE_OLD_LP=1` 下 PPO ratio≈1、clip 不再触发，vLLM/HF 差距是唯一剩下的信任域信号 | `0` = 关闭该项 |
| `RL_UTIL_TIS_CLIP_MAX` | `0.05` | 同上：`tis_clip_frac` 超过该值连续 patience 步 → 停 | `0` = 关闭该项 |
| `RL_ALLOW_LORA_DROPOUT` | `0` | train 模式 `--lora-dropout`>0 直接 SystemExit（old_lp 在 eval 无 dropout 下重算，new_lp 在 train 下带 dropout，ratio/TIS 量到的是 dropout 噪声） | `1` = 允许（不推荐） |
| `VLLM_STRICT` | `1` | vLLM `prompt_mismatch` / `prompt_id_diff`（每个请求都查，不再只查第一次）、`logprob_truncated`、`no_token_ids` 一出现就抛 `VllmIntegrityError`（`rl_fatal`，不会被当成 case 级错误拉黑，且违例被锁存，重试/异步回退也会继续抛） | `0` = 旧行为：只告警 + 计数，prompt 只查第一次 |

其他变化（无开关）：
- `RolloutEngine.render_plan` 每次渲染用唯一目录 `step_XXX/<cid>/pYY_<uuid10>/`，生成前删除目标文件；`ok` 必须 worker 报 ok **且** 文件存在；CTR 只吃本次 ok 的图（`rec["scored_images"]`），relevance 判同一批图。
- 训练（`scheduler.run_step`）和验证（`val_eval._eval_val_shard`）都走 `scheduler.evaluate_img_group`：`finish_plan(CTR) → apply_relevance_gate → assign_img_group_rewards(纯函数, floor)`；val 也做 `IMG_GATE` 预渲染门。
- 新增 step 指标：`img_partial_n`、`rel_gate_active`、`rel_error_n`、`rel_error_rate`；样本行 `img_status`（ok/rel_fail/render_fail/render_partial/render_error/gate_fail/parse_fail）。
- 新增 step 指标：`mismatch_kl_p95`、`mismatch_kl_max`（`_case_loss` 返回 `mismatch_kl_samples`）。
- `IMG_REL_GATE_ON_ERROR` 也接受 `stop`（= `fail`）。
- val 可跨 checkpoint 比较的指标（仅图像线）：`val_reward_abs`（legit → 原始 CTR，任何失败 → 固定 `IMG_FAIL_REWARD`）、`val_raw_ctr_legit_mean`、`val_fail_rate` 及 `val_fail_rate_{parse,gate,render,rel}`；`val_base_cases.json` 的配对 `score` 在图像线改为 abs 口径（`score_shaped` 保留旧的 shaped 均值）。`val_reward` 现在带训练同款动态 floor，**不要用它比较不同 checkpoint**。
- 新增 val 指标（仅图像线）：`val_img_fail_rate`、`val_img_partial_n`、`val_img_gate_fail_rate`、`val_rel_pass_rate`、`val_rel_gate_active`、`val_rel_error_rate`、`val_floor_mean`；`val_score` 为未 shaping 的原始 CTR 均值；`val_base_cases.json` 的 `rel_pass` 为真实通过率。
- 若训练数据确有缺 query/title 的 case，`fail` 模式下 relevance 会返回 error 而停训：要么清数据，要么显式 `IMG_REL_GATE_ON_ERROR=degrade`。

### 4.6 2026-12-01 img-ctr RL P0 修复引入的开关（全面 review P0-1/2/3）

“图像线默认”是指 rollout 没有 plan_rm 时的默认值；plan-RM 线的默认值保持修复前的行为，除非显式设置对应变量。

| 变量 | 默认 | 作用 | 回退 |
|---|---|---|---|
| `IMG_FAIL_ADV_PENALTY` | `1.0`（只作用于图像线） | 每个非 ok 样本在组内归一化**之后**再减去该值（σ 单位），保证失败样本 ≤ −1σ，整组失败时每条也仍有 −1 的信号。scheduler 通过 `bundle["_adv_penalty"]` 交给 `_case_loss`（`grpo.penalized_advantages`） | `0` = 纯组内相对 advantage |
| `IMG_FLOOR_STD_K` | `1.0` | 动态 floor = `min(legit) − max(IMG_FLOOR_MARGIN, k·std(legit))` | `0` = 固定 margin |
| `IMG_GATE_PLAN_CJK_MIN` | `0.5` | 图像线预渲染门新增 `plan` 字段中文占比检查（去掉标点后的 `gate_cjk_ratio`），不达标判 gate_fail，不出图 | `0` = 不查 |
| `RL_LR_WARMUP_STEPS` / `RL_LR_DECAY` / `RL_LR_DECAY_STEPS` / `RL_LR_MIN_RATIO` | `0` / `none` / `0`（=max_steps）/ `0.1` | 线性 warmup，之后按 linear/cosine 衰减到 base·min_ratio。每步 step 行的 `lr` 记的是实际 lr | 都不设 = 恒定 lr（旧行为） |
| `RL_KL_TARGET` / `RL_KL_COEF_MIN` / `RL_KL_COEF_MAX` | `0`（关）/ `0.01` / `1.0` | 自适应 KL：kl>1.5×target 时系数翻倍，kl<target/1.5 时减半；step 行记 `kl_coef_next` | `0` = 固定 `KL_COEF` |
| `RL_BEHAVIOR_CLIP` / `RL_BEHAVIOR_CLIP_EPS` | `auto`（图像线开，plan-RM 关）/ `=eps` | PPO clip 改为对**行为策略**（vLLM 采样器）算 ratio：R=π_θ/π_vLLM，此时不再叠加 TIS 权重。原因：old_lp 重算以后 ratio≡1、clip 从不触发，信任域等于没有；改成对行为策略后 clip 才真正起作用。新指标 `behavior_clip_frac` | `0` = 旧的 old_lp 重算 + TIS |
| `RL_DEGEN_WINDOW` / `RL_DEGEN_WINDOW_MIN` / `RL_DEGEN_BAD_RATE` | `10` / `5` / `0.3`（round4 起；原 0.1，见 §4.8） | PolicyGuard 滑窗断路器：最近 10 步里有 ≥5 步 parse+gate+policy-render 失败率 >阈值就停 | 置 `0` 关闭；plan 行只有显式设置才生效 |
| `RL_STOP_KL_MAX` / `RL_STOP_KL_PATIENCE` | `0.3` / `5` | 每 token kl 超过阈值连续 N 步就停 | 同上 |
| `RL_STOP_PLAN_CJK_MIN` / `RL_STOP_CJK_PATIENCE` | `0.6` / `5` | 训练侧新指标 `plan_cjk_p50`（另有 `plan_cjk_mean`）低于阈值连续 N 步就停 | 同上 |
| `RL_STOP_VAL_DROP` / `RL_STOP_VAL_CJK_MIN` / `RL_STOP_VAL_PATIENCE` | `1.0` / `0.6` / `2` | `val_reward_abs`（没有就用 `val_reward`）比历史最好值低超过 DROP，或 `val_cjk` 低于阈值，连续 N 次 val 就停 | 同上 |
| `RL_SAVE_BEST` | `auto`（图像线开） | 每次 val 刷新最好值时，原子地写 `adapter_best/`（附 `BEST.json`：step/score/metric） | `0` |
| `RL_KEEP_LAST` | `2` | 保留最近 K 个 `adapter_stepNNN`（另外保留 best） | — |
| `RL_SAVE_TRAIN_STATE` | `auto`（图像线开） | 每个 adapter 目录里写 `train_state.pt`：AdamW state、lr/kl_coef、python/torch/numpy/cuda RNG | `0` |
| `RL_RESUME_TRAIN_STATE` | `1` | resume 时如果 adapter 里有 `train_state.pt` 就恢复 | `0` |
| `RL_RESUME_ON_DEGENERATE` | 图像线 `best`，plan-RM 线 `allow` | run 或 adapter 带 policy 类 `DEGENERATE_STOP` 标记时：`best` 回退到 `adapter_best`，case 游标设为 best.step+1，标记改名为 `.resolved_<ts>`；没有 best 就拒绝启动。`refuse` 一律拒绝。`allow` 照常 resume（旧行为） | — |

停止标记：`DEGENERATE_STOP` 的 payload 新增 `kind`（`policy` 或 `infra`，见 `train_planner_policy_step.stop_kind`）。guard 停止那一步保存的 adapter 目录里也会写一份标记。low_sm、slow_step、rel_gate 这类 infra 停止不会触发 resume 回退。
回放工具：`code/agent/script/replay_guards.py <step_metrics.jsonl> [--out dir]`。用它回放 11-30 的 run：旧规则在 step 650 停（low_sm），新规则在 step 498 停（kl_high）。
`train_state.pt` 和 `adapter_best` 只在 PHASES/cursor 主循环（`run_multinode`）里实现；`sched_mod.run` 和旧的 `GRPOTrainer.run_step` 链路没有。

### 4.7 2026-12-01 round3 修复（review 20261201_051023）

| 变量 | 默认 | 作用 |
|---|---|---|
| `RL_DUAL_CLIP_C` | 开 behavior clip 时为 `3`；不开时关闭 | dual-clip：a<0 时目标下界为 c·a，负 advantage token 的梯度权重最多为 c。review 的 R=148 例子里，梯度从 74 降到 0。设 `0` 关闭；在 TIS 模式下显式设置才会生效 |
| `RL_UTIL_BEHAVIOR_CLIP_MAX` / `RL_UTIL_BEHAVIOR_RATIO_P99_MAX` | `0.05` / `2.0`（round4 起图像行为 `0.1` / `2.5`，见 §4.8） | `tis_trust` 新增两项判据：`behavior_clip_frac` 和 `behavior_ratio_p99`（取各 case p99 的最大值；另有 `behavior_ratio_max`） |
| `VLLM_STRICT` | `auto` | **图像线**（`train_planner_policy_step.py` 导出 `RL_REWARD_PATH=image`）：每个请求都查，有违例就停。**plan-ctr 线**（`RL_REWARD_PATH=plan_rm` 或未设置）：保持旧行为，只告警、计数，prompt 只查第一次。`1`/`0` 可以强制开或关 |
| `RL_UTIL_MISMATCH_KL_P95_MAX` 等 4 个 `tis_trust` 阈值 | 同上 | `tis_trust` 默认只看图像行。plan-RM 行要显式设置其中任意一个 env 才会生效（plan-ctr 默认行为恢复到修改前） |

其他（无开关）：
- **P1-A**：
  - `render_error`、`rel_unjudged`，以及由 worker/异常报错导致的 `render_fail`/`render_partial` 都算 **infra**（`scheduler.render_failure_is_infra`）。
  - infra 样本通过 `bundle["_adv_mask"]` 排除：不进 PG loss，advantage=0，不参与组内 mean/std，也不扣 −1。
  - 只有 policy 能控制的失败才扣分：parse、gate、rel_fail，以及 "empty prompt"、"文件缺失但没有任何 worker 报错" 这类 render 失败。
  - 新指标 `img_infra_fail_n` / `val_img_infra_fail_n`。val 的 `val_reward_abs` 仍按 −20 计这类样本。
- **P1-B**：
  - 回退到 best 时，step > best.step 的 `adapter_stepNNN` 会被移到 `abandoned_<ts>/`，prune、entry 和 `find_resume_point` 都看不到它们。
  - 保存 step adapter 之前先删掉同名旧目录，不会带上旧的 `DEGENERATE_STOP` 或 `train_state.pt`。
  - fresh run（非 resume）不再读旧的 `adapter_best/BEST.json`。
- **dropout**：`--lora-dropout` 默认 0.0 对 plan-ctr 也生效（这是 11-30 的改动，见 §4.4）。历史上 dropout=0.05 的 plan-ctr run 和现在的不可直接比较。
- **smoke 提交包**：`tmp/output/_archive_submits/imgctr_smoke_r3_20261201/`（原提交包目录已于 2026-12-05 归档），只准备、没提交。

### 4.8 2026-12-01 round4 修复（round3_verify P1-E / P2 + smoke 校准）

阈值按 smoke `tmp/output/rl/imgctr_smoke_r3_20261201_w873d` 校准，只改**图像线**默认；plan-RM 行仍是修改前的值（显式设置 env 时两条线都用显式值）。

| 变量 | 默认 | 作用 |
|---|---|---|
| `RL_DEGEN_BAD_RATE` | `0.3`（原 `0.1`；只作用于图像行） | smoke 健康步的 unhealthy 最高 0.28。unhealthy 现在 = parse + gate + **policy 类** render 失败（新字段 `img_fail_rate_policy`），infra render 失败不再计入 |
| `RL_UTIL_BEHAVIOR_CLIP_MAX` / `RL_UTIL_BEHAVIOR_RATIO_P99_MAX` / `RL_UTIL_MISMATCH_KL_P95_MAX` | 图像行 `0.1` / `2.5` / `0.12`；plan 行 `0.05` / `2.0` / `0.05` | smoke：behavior_clip_frac 均值 0.053–0.058、最高 0.069；ratio_p99 最高 1.83；mismatch_kl_p95 最高 0.093。`RL_UTIL_TIS_CLIP_MAX` 仍为 0.05 |
| `RL_UTIL_IMG_INFRA_MAX` | `0.5` | RunGuard 新判据 `img_infra`：图像行 `img_infra_fail_rate` 超过该值连续 `RL_UTIL_PATIENCE` 步 → **infra 类**停止（resume 不回退到 best）。`0` 关闭 |
| `IMG_INFRA_WARN_RATE` | `0.1` | 单步 infra 失败占比超过该值时打印 WARNING |
| `RL_LR_DECAY_STEPS_FORCE` | `0` | 衰减周期默认**跟随 max_steps**；`RL_LR_DECAY_STEPS` 只有在 FORCE=1（或 total_steps 未知）时才生效，不一致时 run.log / probe.log 有 WARNING |
| `RL_FINAL_VAL` | `auto`（图像线开，plan-RM 关） | 最后一步（max_steps−1）无论 `RL_VAL_EVERY` 都跑一次 val，并保存 `adapter_stepNNN` |
| `RL_RESET_BEST` | `0` | fresh run（非 resume）遇到已有 `adapter_best/BEST.json` 时默认**保留**，只有更高的 val 才覆盖；设 `1` 才从头记 best |
| `LR_OVERRIDE_FILE`（entry） | 空（**不再**默认读 `tmp/output/rl/lr_override.txt`） | 显式设置才生效。probe.log 记 `LR_EFFECTIVE=<lr> source=env\|default\|override_file`，`train_planner_policy_step.py` 在每个 rank 目录写 `settings.json`（覆盖）和 `settings_history.jsonl`（追加），含实际 lr、来源、衰减周期、图像线阈值 |

其他（无开关）：
- **P1-E**：回退到 best 时把 `adapter_best` 复制成 `adapter_step{best.step}`（含 train_state，不带标记），这样在写出第一个新 checkpoint 之前重启，entry / `find_resume_point` 也会从 best.step+1 继续。entry 在 `RESUME=1` 且没有任何完整 `adapter_step*` 时退回 `adapter_best`（`_adapter_step_from_path` 从 `BEST.json` 读 step）。
- **safety filter**：render 报错里含 safety / nsfw / content filter / content policy / moderation / policy violation / inappropriate（不区分大小写）时算 **policy** 失败（扣 −1σ，进组统计），不再当 infra 屏蔽。
- 新 step 字段：`img_fail_rate_policy`、`img_infra_fail_rate`。

## 5. 自检

```bash
# 版本（不触发 GPU）
code/agent/script/envs/venv_rl/bin/python -c \
  "import torch,transformers,peft,accelerate;print(torch.__version__,transformers.__version__,peft.__version__,accelerate.__version__,torch.cuda.is_available())"

# processor/多图 chat template（CPU 可跑；首次 import torch 在 FUSE 上约 3–5 min）
code/agent/script/envs/venv_rl/bin/python code/agent/script/envs/check_env.py
# 期望末行：CHECK_ENV_OK，且 ASSERT_OK multi-image processor
```

`check_env.py` 支持 `--model-dir` 或环境变量 `QWEN_VL_DIR` / `QWEN3VL_DIR` 覆盖模型目录。

## 6. devbox 没有 GPU，以下只能在 GPU worker 上确认

1. `torch.cuda.is_available() == True`，且 `torch.version.cuda == 12.4` 与驱动匹配；
2. 8B bf16 + LoRA + AdamW + CTR 的实际显存峰值（预估 22–28 GB/卡）；
3. FLUX 子进程 `transformers==5.x` overlay 与 GPU1 显存共存；
4. `peft` 的 LoRA 注入目标模块名在 Qwen3-VL 上匹配（`q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`）；
5. bf16 反向与 `torch.cuda.amp`/`accelerate` 组合是否出现 NaN（GRPO ratio/clip 数值稳定性）。

## 7. 主 `.venv` 未被改动

安装前后 `ls .venv/lib/python3.11/site-packages | wc -l` 均为 **359**，
`diff` 无输出；venv_rl 的安装全部落在地自己的 67 MB 目录内。

## 8. 本机实测（2026-11-21，devbox 无 GPU）

```
torch 2.6.0+cu124 | transformers 4.57.6 | peft 0.22.0 | accelerate 1.16.0
cuda_available False | cuda_build 12.4
```

```
processor_class  Qwen3VLProcessor
image_processor  Qwen2VLImageProcessorFast
tokenizer_class  Qwen2TokenizerFast
chat_template    vision_start=2  image_pad_placeholders=2
input_ids        (1, 306)
pixel_values     (1120, 1536)  dtype=torch.float32
image_grid_thw   [[1, 28, 20], [1, 28, 20]]
in input_ids     vision_start=2  image_pad=280
ASSERT_OK multi-image processor
CHECK_ENV_OK
```

权重：4 个 safetensors 分片共 16.3 GiB（4.57 + 4.58 + 4.66 + 2.53），
`model.safetensors.index.json` 完整，不是空壳。

已知无害警告：`peft 0.22.0` 提示 Transformers < 5.6 将弃用（FutureWarning），不影响导入/训练。
