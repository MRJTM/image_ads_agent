# `code/` 目录总览（v2 结构）

仓库根目录下所有算法、训练、推理与数据代码的统一包结构（绝对包导入前缀 `code.*`）。

## Area 总表

每个 area 的详细说明、运行命令与依赖请从对应 `README.md` 进入：

| Area | 有无训练代码 | 定位与职责 | 从哪读起 |
|---|---|---|---|
| `code/reward/ctr/` | **有**（Pairwise / V5 CTR RM） | 广告点击率预估与 CTR Reward Model（含 plan 特征与多模态融合） | [code/reward/ctr/README.md](reward/ctr/README.md) |
| `code/reward/relevance/` | **有**（相关性 RM） | 广告 query-商品图文相关性 Reward Model | [code/reward/relevance/README.md](reward/relevance/README.md) |
| `code/reward/badcase/` | **无**（只推理） | Carousel badcase 检测与 VLM 评测（无 trainer/train/model） | [code/reward/badcase/README.md](reward/badcase/README.md) |
| `code/agent/` | **有**（GRPO RL + SFT） | 图文规划 Agent（规划 carousel 分镜、调用 FLUX 生图、GRPO 训练与评测） | [code/agent/README.md](agent/README.md) |
| `code/image_gen/` | **无**（只推理） | 图像生成对比集构建与闭源 API / 开源本地模型推理 | [code/image_gen/README.md](image_gen/README.md) |
| `code/data_process/` | **无**（只数据） | Feed 数据拉取、pair 构造、落地页解析与 query 生成 | [code/data_process/README.md](data_process/README.md) |
| `code/tools/` | **无**（工具） | 产物目录校验、整理与训练配置读取（`check_outputs_layout.py`、`reorg_outputs.py`、`train_config.py`） | `code/tools/` |

## 层规范表（`trainer/` 与 `train/` 分工）

| 子目录 | 定位与职责 |
|---|---|
| `data/` | 数据集定义、特征工程、数据拉取与清洗 |
| `model/` | 模型结构定义（backbone、head、reward 封装） |
| `trainer/` | **HF Trainer 形态的可复用训练机制**（`TrainingArguments` / `Trainer` / `TrainerCallback` / `TrainerControl` / loss / optimizer / scheduler）；**无 CLI，不能直接运行**，只能被 `train/` import |
| `train/` | **串联训练的 CLI 入口**：解析参数（支持 `--config` 读取 `../config/*.yaml`）、装载数据与模型、构造 `TrainingArguments`、实例化 `Trainer` 并调用 `train()` / `evaluate()` / `save_model()`；可直接 `python3 -m code.<area>.train.train_<模型名> --help` |
| `config/` | **训练配置 YAML**（`<模型名>_<配置名>.yaml`），供 `train/train_<模型名>.py --config` 读取，与 `script/configs/` 作业提交配置分离 |
| `inference/` | 离线/在线推理与打分模块 |
| `eval/` | 验证集评测、指标汇总与实验分析 |
| `script/` | `.sh` 启动脚本、Arnold/MLX YAML 配置与辅助脚本 |
| `tests/` | `unittest` 单元测试（`python -m unittest discover -s code/<area>/tests -t .`） |
| `misc/` | 可视化脚本与运维/设计说明文档 |

> **为什么自有 HF 形态 Trainer 不继承 `transformers.Trainer`**：本仓库模型不是 `PreTrainedModel`、ckpt 为自定义 `torch.save` 格式且被 eval harness 依赖、HF 的 AMP/梯度累积语义会改变数值导致历史 run 不可比；因此按 HF API 形状自有实现并原样保留原训练循环。

## 三路 Reward 统一 Facade

- [`code/reward/score_carousel.py`](reward/score_carousel.py) 是 CTR / Relevance / Badcase 三路 reward 的唯一对外 facade（详见 [code/reward/README.md](reward/README.md)）：

```python
from code.reward.score_carousel import score_case; rewards = score_case(case, image_paths)
```
