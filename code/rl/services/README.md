# code/rl/services —— GRPO 用的两个独立服务

只 **import** `code/agent/generate.py` 与 `code/reward/score_carousel.py`，不改它们。
两个服务都保证 **失败不抛异常**，返回 `ok=False` / `None` + `last_error`，训练循环不会被打断。

```
gen_service.py    FLUX 出图（进程内，加载一次）
ctr_service.py    CTR within-ad reward（懒加载 + CLIP 特征缓存 + p50/p90）
smoke_test.py     真实 case 的端到端自检（出 2 张图 → 打 2 个分）
```

## GenService

```python
from gen_service import GenService
svc = GenService(model="flux-3-klein", device="cuda:1", steps=None)   # 构造即加载
svc.load_error          # 加载失败时的清晰原因（如 "no CUDA device available..."）
svc.gen_one(prompt, ref_paths, out_path, seed) -> dict
    # {ok, error, seconds, total_seconds, attempts, refs_used, size, out_path, seed,
    #  mode="sequential", error_bucket}
svc.gen_batch([{prompt, ref_paths, out_path, seed}, ...]) -> list[dict]
svc.stats()
    # {total, ok, failed, retried_ok, avg_seconds, p50_seconds, p90_seconds,
    #  fail_top3:[{error,count}], load_seconds, load_error, batch_mode, ...}
svc.bench(prompt, ref_paths, batch_sizes=(1,2,4), repeats=2, outdir="/tmp/grpo_rollout/bench")
    # rows: batch / images / wall_seconds / per_image_seconds / peak_mem_mb / ok / errors
```

- **失败重试 1 次**（共 2 次尝试），仍失败返回 `ok=False`；`fail_top3` 会把同类报错合并计数。
- `stats()` 的耗时是**每次尝试**的耗时；`total_seconds` 是含重试的总耗时。

### 批处理：不支持真 batch（明确结论）

- `ImageGenerator.generate()` 的签名是单条 `(prompt, ref_paths, out_path, seed)`，
  一次只有一组参考图。
- 底层 `tmp/pylibs/imagegen_py311/diffusers/pipelines/flux2/pipeline_flux2_klein.py`
  虽然接受 `prompt: str | list[str]`，但 `prepare_image_latents()` 里参考图 latent 是
  `image_latents.repeat(batch_size, 1, 1)` —— **整批共享同一组 refs**。rollout 里每张
  图 planner 选的 refs 可能不同，真 batch 会静默串图。
- 所以 `gen_batch()` 是**顺序执行**，每条结果标 `mode="sequential"`；
  `bench()` 的 batch=2/4 只是“一次提交多条”，并标 `batch_mode="sequential"`。
- 唯一真实的批量路径是 `ImageGenerator.prepare()`（仅 flux-2-dev 单卡模式，预先批量
  编码所有 prompt 的文本 embed），`gen_batch()` 会自动调用并传 `prompt_index`。

### 设备与进程约束

`generate.py` 把模型和 `torch.Generator` 硬编码在 `cuda` 上，因此 `device="cuda:N"`
是通过 `CUDA_VISIBLE_DEVICES=N` 映射的：必须在**进程第一次初始化 CUDA 之前**构造
GenService（通常就是 worker 进程最开头）。CUDA 已初始化时只接受 `cuda:0`。
`device="cpu"` 会返回明确错误而不是尝试跑。

flux-3-klein 需要 `transformers>=5` overlay，若同进程已经 import 了 4.x 的 transformers
（Qwen policy），overlay 不会生效 —— 这时把 GenService 放到独立子进程
（做法同 `code/rl/flux_worker.py`）。本模块本身不 spawn 进程，方便单测。

## CTRService

```python
from ctr_service import CTRService
svc = CTRService(device="cpu", ckpt=None, clip_name=None, cache_size=4096, verify_first=True)
svc.score(case, image_paths) -> float | None      # 失败 None，原因见 svc.last_error
svc.score_batch([(case, paths), ...]) -> list[float | None]
svc.timing_stats()   # {n, ok, failed, warmup_excluded, p50, p90, mean, min, max, under_1s}
svc.cache_stats()    # {image_entries, text_entries, hits, misses}
svc.load_seconds     # 首次建模型 + CLIP 的耗时
svc.verify_result    # 首次打分后与官方 score_ctr() 的一致性核对
```

- 分数语义与 `score_carousel.score_ctr()` 完全一致（同 ckpt / CLIP / struct 向量），
  首次调用会自动对账一次（本机实测 `abs_diff = 0.0`）。
- 缓存：文本特征 key=`(title, query, device)`；图像特征 key=`(路径, mtime_ns, size)`，
  文件被重写会自然失效（mtime 变了就是新 key）；LRU 上限 `cache_size`。
- CPU 线程默认 `min(8, cpu_count)`（`CTR_NUM_THREADS` 可覆盖）。CLIP-L/14 图像编码
  在 16 线程反而更慢，本机 8 核配额实测 0.61s@8 线程 vs 1.00s@16 线程。
- 懒加载：构造不碰 torch；`load_error` 记录建模型失败原因。
- import `ctr_service` 会连带 import `score_carousel`，后者在 import 时设置
  `HF_HOME/TRANSFORMERS_OFFLINE` 与 `QWEN_FAST_PATH=0`（27B 判分要求）。这些是
  进程级环境变量，和直接调 `score_carousel` 的行为一致。

## 本机（CPU-only devbox，8 核配额）实测

| 项目 | 结果 |
|---|---|
| `ctr_service` 冷启动（建 CLIP + CTRRewardModel） | 6.1–6.8 s |
| 单张**没缓存**的图（含文本缓存命中） | 0.45–0.51 s，p50=0.474 / p90=0.509，100% < 1 s |
| 同一张图重复打分（全缓存） | 4–11 ms |
| 与 `score_ctr()` 的差 | `abs_diff = 0.0`（如 -2.0531 / 1.9544） |
| `gen_service` | `no CUDA device available (torch.cuda.is_available() == False)`，返回 dict 不抛 |

## GPU 上待验证（本机无卡，未跑）

1. `GenService(device="cuda:1")` 的实际加载耗时与显存；`bench` 的 batch 1/2/4 每张秒数、
   `torch.cuda.max_memory_allocated` 峰值。
2. 并发：FLUX 出图与 CTR 打分是否分卡（`device="cuda:0"`）以及互相的显存挤占。
3. `prepare()` 路径（flux-2-dev 单卡）能否按 prompt 索引复用 embedding。

## 产物

自检/基准默认都写 `/tmp/grpo_rollout/`：
`smoke/<carousel_id>/img_*.png`、`bench/b*_r*_*.png/*.log`。