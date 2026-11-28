# code/rl 环境说明（GRPO：Qwen3-VL-8B × FLUX）

本文件只描述**环境**，不涉及 `policy.py / rollout.py / grpo.py / run_debug.py` 的实现。

## 1. 两套 venv 的分工

| venv | 路径 | Python | 用途 | 内容 |
|---|---|---|---|---|
| 主 venv | `$M/.venv` | 3.11 | 历史 + 实际跑 RL/图像生成 | torch 2.6.0+cu124、transformers 4.57.6、torchvision 0.21.0、peft 0.22.0、accelerate 1.16.0、safetensors 0.8.0、sentencepiece 0.2.3、protobuf 7.36.2、pillow 13.0.0 |
| RL 隔离 venv | `$M/code/rl/envs/venv_rl` | 3.11 | **环境自检 / 依赖隔离验证** | 自己装 6 个包（peft/accelerate/safetensors/sentencepiece/protobuf/pillow），torch/transformers 从主 venv **只读继承** |

`$M = /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent`（= `/mlx_devbox/users/caozhijie.07/algo_code/image_ads_agent`，同一文件系统）。

> 现状说明：主 `.venv` 在本次工作前就已经有 peft/accelerate（RL 侧代码直接用它）。
> `venv_rl` 是为「不污染主 venv、可独立复现」准备的验证环境；两边导入的包版本一致。

## 2. venv_rl 的可复现创建方式

```bash
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd "$M"

# 1) 建 venv（base python3.11 没有 torch，--system-site-packages 继承不到主 .venv）
python3.11 -m venv --system-site-packages code/rl/envs/venv_rl

# 2) 显式把主 .venv 的 site-packages 加进 sys.path（只读继承 torch/transformers/torchvision）
echo "$M/.venv/lib/python3.11/site-packages" \
  > code/rl/envs/venv_rl/lib/python3.11/site-packages/_inherit_main_venv.pth

# 3) 只补装缺的包；--ignore-installed 防止 pip 因继承路径判定"已安装"而跳过，
#    --no-deps 防止把 torch/transformers 重新拉一遍
code/rl/envs/venv_rl/bin/python -m pip install --no-cache-dir --no-deps --ignore-installed \
  "peft==0.22.0" "accelerate==1.16.0" "safetensors==0.8.0" "protobuf==7.36.2" "pillow==13.0.0"

# 4) sentencepiece 0.2.3 内网镜像 (bytedpypi) 没有，走公网 pypi 单装
code/rl/envs/venv_rl/bin/python -m pip install --no-cache-dir --no-deps --ignore-installed \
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
| FLUX.2-dev | `$M/models/Flux/FLUX.2-dev` |
| FLUX-3-klein overlay | `$M/tmp/pylibs/imagegen_py311`（transformers 5.x + diffusers 0.42.1） |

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
export PATH=$M/code/rl/envs/venv_rl/bin:$PATH   # 或直接用 .venv/bin/python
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
export FLUX_MODEL=$M/models/Flux/FLUX.2-dev
export KLEIN_PYLIBS=$M/tmp/pylibs/imagegen_py311
export HB_SIZE=16384 HB_SLEEP=0.35
```
`flux_worker.py` 自己把 `KLEIN_PYLIBS` 插进 `sys.path`；父进程的 `PYTHONPATH` 保持干净。

### 4.3 批量/心跳
```bash
$M/code/image_gen/scripts/keep_gpu_busy.sh 2 <logdir>
```

## 5. 自检

```bash
# 版本（不触发 GPU）
code/rl/envs/venv_rl/bin/python -c \
  "import torch,transformers,peft,accelerate;print(torch.__version__,transformers.__version__,peft.__version__,accelerate.__version__,torch.cuda.is_available())"

# processor/多图 chat template（CPU 可跑；首次 import torch 在 FUSE 上约 3–5 min）
code/rl/envs/venv_rl/bin/python code/rl/envs/check_env.py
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