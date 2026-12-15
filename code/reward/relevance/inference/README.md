# `code/reward/relevance/inference/`

存放 Relevance 在线/agent 打分推理路径（`clip_baseline_eval.py` 的生产打分对偶）。

## 文件职责
- `scorer.py`：提供 `score_relevance(case, image_paths, *, ckpt=None, device=None)`，进程级缓存 CLIP-L/14 + LoRA 权重，按 `max_cos` 计算 sigmoid 分数并依据 ckpt 阈值返回 `高相关`/`中相关`/`低相关`。

## 调用方式
统一由顶层 facade `code/reward/score_carousel.py` 调用，也可直接导入：
```python
from code.reward.relevance.inference.scorer import score_relevance
```

## 依赖权重与环境
- 默认 ckpt：`tmp/output/20261110_041953_relevance_clip_hard/runs/hard_neg/best.pt`（可用 `SCORE_RELEVANCE_CKPT` 覆盖）
- 设备控制：`SCORE_CLIP_DEVICE`（默认 `cpu`）
- `peft` 库：优先系统环境，缺失时自动 append `/mnt/local/localcache00/pylibs_peft` 或 `tmp/env/pylibs/peft_py311`
