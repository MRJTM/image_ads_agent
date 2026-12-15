# CTR Reward Model (`code/reward/ctr`)

CTR 排序模型统一包（合并原 `code/reward/ctr`、`code/reward/ctr`、`code/reward/ctr`）。
分数用于同一广告内多套图集 / Plan 的相对排序，**不是 pCTR**，不用于出价。

## 目录结构

| 目录 | 职责 | 文档 |
|---|---|---|
| `data/` | 数据集定义、特征准备（CLIP/OCR/Plan/Window）、切分与采样脚本 | [data/README.md](data/README.md) |
| `model/` | CTR 模型结构定义（v1/v2/v3/v3.2/v4/v5 及 encoder/attr/xattn） | [model/README.md](model/README.md) |
| `trainer/` | HF 形态 Trainer 实现（`ctr_rm_trainer.py`，无 CLI） | [trainer/README.md](trainer/README.md) |
| `train/` | 训练入口（`train_ctr_rm_v1*.py`、`train_ctr_rm_v4*.py`、`train_ctr_rm_v5.py`） | [train/README.md](train/README.md) |
| `config/` | 训练配置 YAML（`ctr_rm_v5_*.yaml`、`ctr_rm_v4_*.yaml`、`ctr_rm_v1_*.yaml`） | [config/README.md](config/README.md) |
| `inference/` | 推理与打分服务接口（`infer.py`、`score_plan.py`、`score_v3.py` 等） | [inference/README.md](inference/README.md) |
| `eval/` | 评测 harness、CV 对比、v3/v3.1/v3.2 评测、FLUX 一致性与文本偏差分析 | [eval/README.md](eval/README.md) |
| `script/` | Arnold/MLX 训练启动脚本、worker 引导脚本、监控脚本与 `configs/*.yaml` | [script/README.md](script/README.md) |
| `misc/` | 辅助工具（Plan 翻译/质检/后处理、RevGen 试验脚本） | [misc/README.md](misc/README.md) |
| `tests/` | 单元测试与奇偶性校验（含 `train_ctr_rm_v5` 55 项单测 `run_v5_tests.py`） | [tests/README.md](tests/README.md) |

## 常用入口命令

在仓库根 `/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent` 下执行：

```bash
# 1) v5 数据准备 / 结构查看 / 正式训练（支持 --config）
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 prepare
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 struct
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 --config code/reward/ctr/config/ctr_rm_v5_both_formal.yaml train

# 2) 运行 v5 55 项单测（CPU 合成数据）
.venv/bin/python code/reward/ctr/tests/run_v5_tests.py

# 3) Plan-CTR 单条打分
.venv/bin/python code/reward/ctr/inference/score_plan.py --help
```

## 跨 Area 调用合同（`code/agent` / `code/agent/model/plan_rm.py` 适配说明）

原 `code/agent/model/plan_rm.py` 通过将 `code/reward/ctr` 和 `code/reward/ctr` 塞入 `sys.path` 并暂存 `sys.modules` 来规避 `dataset` / `model` 同名冲突：

```python
# 旧写法（已废弃，请勿继续使用 sys.path hack）
_AMBIGUOUS = ("dataset", "model", "prepare_plan_feats", "score_plan")
sys.path[:0] = [_CTR_DIR, _CTR_PLAN_DIR]
import score_plan
```

重构后所有模块均已包化，**直接通过绝对包路径导入即可**，不再与 `code/agent` 或 `code/agent/data/dataset.py` 冲突：

```python
# 新写法（W2 在 code/agent 侧直接替换 _import_score_plan()）
from code.reward.ctr.inference import score_plan as _sp

MAX_IMAGES = _sp.MAX_IMAGES
chunks_of = _sp.chunks_of
encode_texts = _sp.encode_texts
load_ckpt = _sp.load_ckpt
DEFAULT_CKPT = _sp.DEFAULT_CKPT
_CAT_FIELDS = _sp.CAT_FIELDS
```

## 依赖数据与产物路径

- 基准数据：`tmp/benchmark/20261001_20261030_feed/`、`tmp/benchmark/20260809_20261129_feed/`
- 特征缓存：`tmp/cache/data/`、`tmp/benchmark/*/feature/`
- 模型与实验输出：`tmp/output/`（如 `tmp/output/20261104_120012_big2_v1_pool/ckpt.pt`）
- HF / 本地权重缓存：`tmp/env/hf_cache/`
