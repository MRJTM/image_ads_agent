# `code/agent/model` — 策略模型与 Plan 奖励适配

本目录负责 GRPO 闭环中的策略模型封装（`planner_policy.py`）与 Plan-only CTR 奖励适配（`plan_rm.py`）。

## 1. 策略模型：`PlannerPolicy`（`planner_policy.py`）

- **基座与权重解析**：
  - 封装 `Qwen3-VL-8B-Instruct`，通过 `find_qwen_dir()` 自动解析本地权重快照路径。
  - 优先读取环境变量 `QWEN_VL_DIR`，默认查找 `/mnt/bn/genai-global-apply-ml/zhijie/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*`。
- **多模态输入对齐**：
  - `PlannerPolicy.build_prompt(case)` 直接复用 `code.agent.inference.planner`。
  - 将广告主图与候选参考图（`candidates`）按真实多模态输入送入处理器，`encode(messages, images)` 生成张量，保证训练分布与推理管线完全一致。
- **核心接口表面**：
  - `sample(case, G, ...)`：对同一 `case` 采样 `G` 条规划文本并记录生成 token 与 logprobs。
  - `completion_logprobs(inputs, token_ids)`：前向重算可微的逐 token logp（支持梯度检查点），供 GRPO loss 反传。
  - `lora_norm()`：统计当前全部 `lora_` 参数的全局 L2 范数，用于训练监控与 FedAvg 校验。
  - `save_adapter(path)`：仅保存 LoRA adapter 权重与配置（不重复落盘 8B 基座）。

## 2. LoRA / Adapter 与全参策略形态差异

| 维度 | LoRA / Adapter 形态（当前默认） | 全参（无 LoRA）形态 |
|---|---|---|
| 实现方式 | `PlannerPolicy.load()` 通过 `lora_target_modules(model)` 仅对 LLM 线性层注入 PEFT LoRA（默认 `lora_r=16, lora_alpha=32, lora_dropout=0.0`），视觉塔默认冻结（`train_vision=False`） | 若绕过 LoRA 直接训练基座，需更新全部 8B 参数并保存完整模型权重 |
| 显存与优化器 | 仅优化器维护 LoRA 参数（可训练参数约千万级），单卡即可承载 8B 策略训练与反传 | 单卡难以容纳 8B 全参梯度与 Adam 状态，必须跨卡切分 |
| 多机与续训 | 多机 FedAvg（`train_planner_policy_multinode.py`）与单步编排（`train_planner_policy.py`）仅同步/加载轻量的 `adapter_step*/` | 多机参数同步通信量极大，单步子进程重启加载成本高 |
| vLLM 在线热加载 | `VllmPolicy` 可通过 `/v1/load_lora_adapter` 热加载最新 `adapter_step*` | 不支持轻量 adapter 热切换，每次权重更新需整模重载 |
| 视觉塔扩展 | 可通过 `train_vision=True` 放开视觉编码器参与微调 | — |

## 3. 奖励来源的三种形态与接入点

1. **img-ctr reward（图像线，`--reward-mode image`）**：
   - 接入点：`code/agent/inference/rollout.py` 与 `ctr_service.py` → `code.reward.score_carousel.score_case`。
   - 机制：组合图像 CTR、相关性与美学/badcase 三路打分，需启动 `FluxClient` 渲染出图后评分。
   - 后端控制：受环境变量 `SCORE_CTR_BACKEND`（如 `big2` / `v3`）控制。
2. **Plan-only CTR RM（`PlanRM`，`--reward-mode plan_rm`）**：
   - 接入点：`code/agent/model/plan_rm.py`（`PlanRM`）→ `code.reward.ctr.inference.score_plan`。
   - 机制：复用 `CTRRewardModelV1` + CLIP 文本塔 + struct one-hot，直接对规划文本打分，不启动 FLUX。
   - 安全检查：`check_ctr_backend_for_reward_mode()` 会在 `plan_rm` 模式下拒绝误设 `SCORE_CTR_BACKEND`。
3. **早期 PlanRM 变体（CTR 侧）**：
   - 位置：`code/reward/ctr/model/plan_rm_cv.py`（`PlanRMDataCV`）与 `plan_rm_xattn.py`。
   - 定位：属于 `code/reward/ctr` 侧历史离线结构探索模型。

## 4. `plan_rm.py` 与 `reward/ctr/model/plan_rm_*.py` 的关系

- **`code/agent/model/plan_rm.py`**：是 agent 侧的打分适配层，提供 `PlanRM.score_records`、`score_case_plans`、`score_group_plans` 与 `warmup`，负责将 agent 的 `case` 与 `plan` JSON 转成 `score_plan.py` 所需特征字典（`case_fields` / `plan_record` / `struct_vec`）。
- **`code/reward/ctr/model/plan_rm_*.py`**：是 reward 侧早期独立探索的模型变体（`plan_rm_cv.py`、`plan_rm_xattn.py`），现作为独立模块保留在 `code/reward/ctr/model/` 中，不直接参与当前 `PlanRM` 的在线打分调用链。

## 5. 类名与加载路径速查

- **策略模型**：`code.agent.model.planner_policy.PlannerPolicy`
  - 推理期无权重轻量构造：`PlannerPolicy(model_dir=..., device="cpu", load=False)`（仅加载 tokenizer/processor 构造 prompt）。
  - Adapter 保存与恢复：训练每步调用 `save_adapter(path)` 写出 PEFT LoRA 权重；断点续训或评测通过 `train_planner_policy_step.load_resume_adapter()` 加载。
- **Plan 奖励模型**：`code.agent.model.plan_rm.PlanRM`
  - 依赖特征与 meta：`tmp/benchmark/20261001_20261030_feed/feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs/pairs_ctr20.csv`、`tmp/cache/data/text_emb.npz`。
  - 通过 `warmup()` 预热并校验特征缓存与模型加载延迟。

## 6. 目录文件与验证命令

- `planner_policy.py`：`PlannerPolicy` 策略模型封装。
- `plan_rm.py`：`PlanRM` 奖励模型适配层。

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python -c "import code.agent.model.planner_policy, code.agent.model.plan_rm; print('OK')"
```
