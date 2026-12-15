# GRPO 多步训练 RUNBOOK

## 一条命令提交（文件已备好，不要从 agent 会话执行）
```bash
mlx job submitv2 -f code/image_gen/script/mlx_config_grpo_train.yaml
```
规模只改 yaml 的 `envsList`：**冒烟** `PLAN_SCOPE=smoke CASES=4 MAX_STEPS=2`；
**全量一遍** `PLAN_SCOPE=epoch CASES=0`（=100 case，自动 4 cases/step → 25 步），
`MAX_STEPS` 留空即自动。`RUN_NAME` 空则自动生成；续训时 `RESUME=1` 且填上次 `RUN_NAME`。

## 看进度
- 目录：`tmp/output/rl/<RUN_NAME>/`；启动行 `[train] plan scope=.. cases=.. steps=..`。
- `train_progress.jsonl`：每步追加 `step / wall_seconds / reward_mean / n_cases / n_images / consumed_total`，`tail -f`。
- `train_state.json`：`completed_steps`、`next_step`、`consumed_case_ids`、`adapter`（tmp+mv 原子写）。
- `steps/step_NNN/run.log`：单步全量日志；`step_metrics.jsonl` 看 `step_seconds / gen_seconds / flux_seconds / parse_fail_rate`。
- `probe.log`：`DIAG_OK`（加载成功）、`STAGE_DONE`、`ALL_DONE`。

## 卡住判据
- `train_progress.jsonl` 超过 15–20 分钟没有新行，且 GPU0 SM 长期 <5%；
- `steps/step_NNN/run.log` 停在 `[rl.load] policy_load_seconds` / `flux_load_seconds` 之前；
- `probe.log` 无 `DIAG_OK`，或出现 `STAGE_FAIL` / `PY_IMPORT_FAILED`。

## 续训（不重复消费 case）
1. 重新提交同一 yaml：`RUN_NAME=<原目录名>`、`RESUME=1`；
2. `train.py --resume` 从 `next_step` 继续，case 偏移 = `len(consumed_case_ids)`；
3. 本机验证：`python code/agent/train/train_planner_policy.py --dry-run --resume --dry-step-seconds 1`。

## 取图做可视化
- 每步图在 `steps/step_NNN/samples.jsonl` 的 `images`（绝对路径）；`/tmp/grpo_rollout/step_NNN/` 是渲染落盘处，先拷走再回收。
- `adapter_stepNNN/` 是每 `SAVE_EVERY` 步的 LoRA 快照，可 `peft` 加载做前后对比。
- 预计总时长看 `train_summary.json` 的 `projection`：`basis` 写明“按 X s/step 外推”，
  不含模型加载与权重 staging 的固定开销。

## vLLM 采样后端（P1b，`--rollout-backend vllm`，on-policy 热加载 LoRA）
采样走 vLLM 0.11.1 的 OpenAI chat server，训练/logprob 仍在 HF+peft。
**0.11.1 起 Qwen3-VL-8B 可热加载 LoRA**（0.11.0 不行；见
`tmp/output/rl/vllm2_20261124/RESULTS.md`），所以不再 merge/重启引擎：
```bash
python code/agent/train/train_planner_policy_step.py --mode train --limit-cases 1 --group-size 16 \
  --max-steps 3 --flux-steps 8 --gpu-plan 0:policy,1-6:flux \
  --rollout-backend vllm --vllm-port 8127 \
  --vllm-venv /mnt/local/localcache00/venv_vllm2/bin/python \
  --vllm-gpu 0 --vllm-model /mnt/local/localcache00/qwen3vl8b
```
- 引擎一律经 `scripts/launch_vllm_guarded.sh` 启动（`--enable-lora --max-loras 2
  --max-lora-rank 16 --enforce-eager --max-model-len 8192 --max-num-seqs 16`，
  `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`，`GPU_UTIL=0.40`），日志在
  `<run>/vllm_guard/`。默认与 policy 同卡（`--vllm-gpu` 可改），
  `ALLOW_SHARED=1` 与显存上限由后端自动加。
- **每步前同步权重**：scheduler 在第 s 步训练结束后写
  `<run>/adapter_stepNNN`；第 s+1 步采样前 `POST /v1/load_lora_adapter`
  加载它（0.2s 级），请求里的 `model` 切到该 adapter 名，旧的先 unload。
  因此 **step s 用 step s-1 训练后的权重采样 = on-policy**。
- `step_metrics.jsonl` 新增 `vllm_sync_seconds`（仅 load/unload，
  不计入 `step_seconds`）、`vllm_adapter_load_seconds`、`vllm_adapter`。
  **`--save-every` 必须是 1**，否则第 s+1 步找不到 s 的 adapter。
- 多图 prompt 与 HF 逐字一致：`VllmPolicy` 会打 `[vllm] PROMPT_MATCH tokens=..`
  或 `PROMPT_MISMATCH hf=.. vllm=..`，出现 mismatch 不要用这轮 reward。
- `--vllm-model` 必须是**节点本地盘**副本；共享盘 FUSE 加载 16G 权重会要几小时。

## 32 卡（4×8）多节点：同步数据并行 + LoRA FedAvg

每个 pod 跑**同一个** entry（`NUM_NODES=4`），每个 pod 一个长跑
`train_planner_policy_step.py` 进程（模型只加载一次，**不走 train_planner_policy.py 的每步子进程**）：

```bash
mlx job submitv2 -p code/image_gen/script/mlx_config_grpo_32gpu_p1.yaml
```

- **rank 发现**：各 pod 写 `tmp/output/rl/<RUN>/nodes/<hostname>.json`
  （hostname/ip/token/时间），等文件数达到 `NUM_NODES`（默认 300s）后按
  hostname 排序定 rank；同时把全部 `ARNOLD*` 环境变量打进日志。超时依次
  回退到 `ARNOLD_WORKER_*` 主机列表、`NODE_RANK`，并打 `DEGRADED` 警告。
  token 取 `ARNOLD_TRIAL_ID`/`RUN_TOKEN`，重启后不会把上一轮的节点文件算进来。
- **数据分片**：对完整 case 列表做 `case_index % NUM_NODES == rank`，
  4 份互不重叠、并集等于全集。
- **每步**：`--cases-per-step` 个 case（rank 内顺序游标推进），每 case
  G 条 plan、每条 plan `IMGS_PER_PLAN` 张图。分片耗尽 = 1 epoch 结束。
- **FedAvg**：每 `SYNC_EVERY` 步，各 rank 把 LoRA 写到
  `sync/stepNNN/rankR/`；rank0 等齐后等权平均到 `sync/stepNNN/merged/`，
  所有 rank（含 rank0）把 merged 载回 policy，并热加载进本机 vLLM。缺文件
  则本轮跳过（`fedavg_skipped=1`），继续用本地权重训练，不崩。
  `SYNC_EVERY=0` 退化成 4 个独立 run。
- **输出**：`tmp/output/rl/<RUN>/rank<r>/{step_metrics.jsonl,steps/,adapter_stepNNN}`；
  汇总行同时追加到 `<RUN>/step_metrics.jsonl`（带 `rank` 字段）。旧
  adapter 与旧 sync 轮次自动清理（各保留最近 2 份），避免写满共享盘。
- **图片**：多节点默认不把渲染图拷回共享盘（`persist_images=off`），
  只在节点本地 `/tmp/grpo_rollout`，且只保留最近两个 step 的目录。

### 规模口径（代码实际行为）
- 训练集 26,394 case / 4 rank → 每 rank 6,599 case（index 0..26392）。
- `CASES_PER_STEP=2`、全局每步 8 个 case；每 rank 1 epoch = ⌈6599/2⌉ = **3,300 步**。
- 配置里的 `MAX_STEPS=52788` 是“4 × 13,197 = 不分片时 4 个 rank 的总步数”口径；
  运行期检测到超过分片 1 epoch 会**截断到 3,300 步**并在日志里写明。
- 按单步 ~50s 估计：3,300 × 50s ≈ 45.8h ≈ **1.9 天/epoch**（不含首次
  staging 与模型加载）。

### 校验
```bash
# CPU dry-run：验证 rank 发现 + 4 份分片不重叠（不碰 GPU）
python code/agent/train/train_planner_policy_step.py --dry-run --num-nodes 4 --cases-per-step 2 \
  --cases tmp/output/rl/_dataset_cache/train_cases.json --limit-cases 0 \
  --out-root /tmp/rl_dry --run-name dry4
```
单节点回归仍是 `--num-nodes 1`（旧布局不变）。