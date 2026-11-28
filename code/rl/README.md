# code/rl — Qwen3-VL-8B × FLUX-3 × CTR 的 GRPO 调试闭环

本目录只做 2×H100 上的算法闭环验证，不改动 `code/agent/{planner,generate,run_baseline}.py`，
全部通过 import 复用。

## 结构

```
policy.py        Qwen3-VL-8B + LoRA（仅 LLM linear；视觉塔默认冻结）
rollout.py       plan -> 每图 prompt/ref -> FLUX 出图 -> score_ctr -> plan reward
flux_worker.py   FLUX-3 的独立进程（JSON-lines 协议，固定在 GPU1）
grpo.py          GRPO：组内标准化 -> ratio/clip -> LoRA 反向
run_debug.py     2 卡入口（train / sample / rollout 三种模式）
configs/mlx_grpo_debug.yaml   Arnold 2×H100 任务配置
scripts/entry_grpo_debug.sh   Arnold 入口
```

## 为什么是两个解释器

主 `.venv` 固定 `transformers==4.57.6`（Qwen3-VL 与 FLUX.2 都依赖它），
而 FLUX-3-klein 需要 `transformers==5.22.2 + diffusers==0.42.1`
（`tmp/pylibs/imagegen_py311` 已验证 overlay）。两者同进程会互相覆盖，
所以 `rollout.FluxClient` 用子进程启动 `flux_worker.py`，子进程里
`generate.py::_load_klein()` 把 overlay 插到 `sys.path`，父进程继续用 4.57.6。
**没有新建 `.venv-rl`**，主 venv 只补装了 `peft==0.22.0 accelerate==1.16.0`（`--no-deps`）。

## 卡与显存

| GPU | 内容 | 显存（实测/预估） |
|---|---|---|
| 0 | 8B bf16 策略 + LoRA + AdamW + CTR(CLIP-L/14 + 437M) + 心跳 | ~22–28 GB |
| 1 | FLUX-3-klein + VAE + text_encoder + 心跳 | ~22–24 GB |

心跳用 `code/image_gen/scripts/keep_gpu_busy.sh 2 <out>`，默认 `HB_SIZE=16384
HB_SLEEP=0.35`（约 25% SM 垫底；训练/出图本身会再叠加）。`run_debug.py` 在退出时
按 `hb_keepgpu_marker` 精准清理自己启动的心跳。

## 跑法

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
source .venv/bin/activate   # 或直接用 .venv/bin/python

# 1) 策略单测：1 case, G=2（只需 GPU0）
python code/rl/run_debug.py --mode sample --limit-cases 1 --group-size 2

# 2) rollout 单测：1 plan, 2 张图（GPU1 出图 + GPU0 CTR）
python code/rl/run_debug.py --mode rollout --limit-cases 1 --imgs-per-plan 2

# 3) 1 步 GRPO
python code/rl/run_debug.py --limit-cases 1 --group-size 2 \
  --imgs-per-plan 1 --max-steps 1

# 4) 默认调试闭环
python code/rl/run_debug.py --limit-cases 4 --group-size 4 \
  --imgs-per-plan 2 --max-steps 2

# 5) 全验收（一次加载跑完 sample / rollout / 1-step / 全流程）
python code/rl/run_debug.py --mode acceptance --limit-cases 4
```

集群入口（推荐，避免开发机无 GPU）：

```bash
mlx job submitv2 --path code/rl/configs/mlx_grpo_debug.yaml
# 日志/产物：outputs/rl/<run>/run.log、step_metrics.jsonl、samples.jsonl、adapter_step*/
```

CLI + 环境变量都支持：`QWEN_VL_DIR`、`FLUX_MODEL`、`CTR_DEVICE`、
`POLICY_DEVICE=cuda:0`、`GEN_DEVICE=cuda:1`、`KLEIN_PYLIBS`、`HEARTBEAT`、
`HB_SIZE`、`HB_SLEEP`、`REWARD_MODE`。

## 算法口径

- 每个 case 采 G 条 plan；每条 plan 最多渲染 `--imgs-per-plan` 张图
  （plan 本身不足则用全部）。
- reward 默认 `carousel`：`score_ctr(case, [所有图])["score"]`；也可
  `REWARD_MODE=per-image-mean` 对每张图分别打分再平均。
- 失败（解析失败 / 出图失败 / CTR 返回 None）记 reward=0，并在
  `samples.jsonl` 里记录 `errors`，绝不中断训练。
- 组内标准化 `adv=(r-mean)/(std+1e-6)`；PPO-clip `eps=0.2`；
  按 completion token 归一；默认无 KL（`--kl-coef 0`）。
- 一个 step = 处理完所有 `--limit-cases` 个 case 后做一次 AdamW step。
- 出图 seed 为 `sha1(case_id:plan_idx:img_key)`，跨进程可复现；
  图片只写 `/tmp/grpo_rollout/<step>/<case>/<plan>/imgN.png`。

## 已知限制

1. FLUX 子进程首次加载要读共享盘上的 klein 权重（~20GB），约 1–3 分钟；
   Qwen 8B 在共享盘上 import + 加载约 2–4 分钟。调试任务总时长里这部分不可忽略。
2. CTR reward 是「同广告内相对分」，不是跨广告可比的 pCTR；本阶段只用它排序。
3. 视觉塔默认冻结；`--train-vision` 只解除 requires_grad，不挂 LoRA，显存会明显上升。
4. 没有做 reference-model / KL；后续要加时用 `--kl-coef`。
5. `imgs-per-plan` 是上限：plan 里只有 1 张图时不会强行生成第 2 张。
6. 开发机容器 cgroup 内存上限 16 GiB（`/sys/fs/cgroup/memory.max`），
   8B 模型即使 bf16 也装不下（fp32 加载直接被 OOM kill），且 `import torch`
   在 FUSE 上要 2.5 min，所以 policy 相关检查只能在 GPU worker 上跑。
7. GPU 容器里 `.venv/bin/python` 是悬空软链（指向开发机的 uv python），
   `entry_grpo_debug.sh` 会自动回退到镜像的 `/usr/bin/python3.11` 并把
   `.venv/lib/python3.11/site-packages` 放到 `PYTHONPATH`（同为 cp311）。
8. accelerate 1.16.0 在 GPU 镜像里有两条坑：① 若 `transformers.generation` 先
   `import accelerate.hooks`，会 `cannot import name 'dispatch_model'`（循环导入）；
   ② 它通过 `accelerate.commands.config.sagemaker` 去 import 镜像自带的 boto3，
   而那份 boto3 和 venv 的 urllib3/cryptography 版本不配，会崩在
   `OpenSSL._lib.GEN_EMAIL`。`policy.load()` 已内置规避：先 `import accelerate`，
   并把 `boto3` 替换成带 `__spec__` 的空 stub；DIAG 也按同一路径自检。
9. 光靠 stub 不够：镜像的 `dist-packages` 里还有 `soxr`（numpy 1.x 编译），
   `transformers.audio_utils` 只要探到 `librosa` 就会 `import soxr`，直接
   `numpy.core.multiarray failed to import`。`code/rl/pyenv/sitecustomize.py` 在
   解释器启动时把 `dist-packages` 从 `sys.path` 摘掉（site 在 `.pth` 之后才 import
   sitecustomize，所以 venv 的 `.pth` 副作用保留），`entry_grpo_debug.sh` 回退分支
   已把它加进 `PYTHONPATH`。