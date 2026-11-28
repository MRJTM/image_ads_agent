# Reward 模型总览

本目录有三路独立 reward，统一由 `score_carousel.py` 对外提供：

| 路 | 目录 | 模型 | 输出 |
|---|---|---|---|
| badcase | `badcase/` | Qwen3.8-27B（逐图审核） | `score` 0-1、`codes`、`per_image`（哪张图什么缺陷）、`reason` |
| ctr | `ctr/` | within-ad pairwise CTR reward | `score`（同广告内相对分，可为任意实数）、`note` |
| relevance | `relevance/` | CLIP-L/14 + LoRA | `score` 0-1、`label` 高/中/低相关 |

对外唯一入口（T1/agent baseline 直接 import）：

```python
import sys
sys.path.insert(0, "<repo>/code/reward")   # 本目录没有 __init__.py，按 flat module 导入
from score_carousel import score_case

rewards = score_case(
    case,                 # cases.json 的一条（carousel_id/query/product/reference_images/...）
    image_paths,          # 按 img1, img2, ... 顺序的生成图绝对路径
    judge="qwen27b",      # 默认；"none" 跳过 badcase（调试用）
)
# -> {"ctr": {...}, "relevance": {...}, "badcase": {...}}
```

字段严格按 `agent_baseline_CONTRACT.md`：

```json
{
  "ctr":       {"score": 1.62, "note": "同广告内相对分"},
  "relevance": {"score": 0.768, "label": "高相关"},
  "badcase": {
    "score": 0.9,
    "codes": ["B4"],
    "per_image": {
      "img1": [{"type": "B4", "severity": "S2", "evidence": "顶部价格文案渲染成 5ALE"}],
      "img2": []
    },
    "reason": "..."
  }
}
```

任何一路不可用（ckpt 缺失、模型加载失败、图片无效）都会返回 `score: null` + `error`，
**不会静默给 0 分**，错误会原样写进 `<cid>.json` 的 `rewards`。

---

## 三路 reward 统一入口（`score_carousel.py`）

### 1) badcase：Qwen3.8-27B 逐图审核

- 代码：`badcase/backends.py::QwenBackend.evaluate_per_image()`；
  prompt/解析：`badcase/rubric.py::PER_IMAGE_SYSTEM_PROMPT` /
  `build_per_image_user_prompt()` / `parse_per_image_output()`。
- **新增的 per-image 版本不改变老 `SYSTEM_PROMPT` / `parse_model_output()` 的行为**；
  `badcase/run_eval.py` 的 CLI 仍走老的单图接口。
- 输入：商品事实 JSON + 最多 3 张参考图（`R1..Rn`）+ 1-3 张候选图（`img1..imgM`）。
- 输出：每条缺陷必须带 `per_image` 图序号、`type`、`severity`、`evidence`；
  没有缺陷的图必须给空数组 `[]`。prompt 明确要求「看不出 ≠ 错」，参考事实没写的
  细节不判 A/C。
- 打分规则与老 rubric 一致（确定性规则覆盖模型自报分）：
  - 极端类型（A1/B1/B2/C2/C3/D1/D2/D3）→ 0.0；
  - 否则 `max(0, 1 - 0.1 × 非极端类型数)`；无缺陷 → 1.0。
- 运行配置：`QWEN_FAST_PATH=0`（fla fast path 在 27B 上会退化出重复词），
  `thinking=off`，`max_new_tokens=1400`，单条约 100-200s（2 参考图 + 2 候选图）。
  多图时默认把图片缩到 `image_max_edge=1024`（环境变量 `SCORE_QWEN_IMAGE_EDGE`）；
  1280 + 4 张图在 80G 卡上会顶到 OOM。**同一张 GPU 上只能跑一个 27B 进程**：
  如果 T1 的 scoring 正在跑，不要再起第二个 `score_carousel.py`。
- 默认权重：`/mnt/local/localcache00/qwen38`（节点本地 staging）。路径不存在时
  **立即报错**而不是回退共享盘（FUSE 单流 ~3.5MB/s，54GB 会加载数小时）；
  需要时用 `QWEN27B_MODEL` 显式指定。
- 默认卡：`cuda:1`（WORKER_INFO 约定 GPU1 给 27B 判分），可用
  `SCORE_QWEN_DEVICE` 覆盖。**不会**自动把 53GB 的 27B 挪到出图卡：
  如果 `cuda:1` 不可见会报错，单卡 worker 请显式设 `SCORE_QWEN_DEVICE=cuda:0`
  并确认该卡有约 60GB 空闲显存。
- 单卡顺序执行：同一进程内的 27B 请求由锁串行化，不会并发抢显存。

### 2) CTR：within-ad 相对分

- **选定 run**：`outputs/20261104_120012_big2_v1_pool/ckpt.pt`
  （`vision_arch=pool`、`fusion=concat`、`struct_dim=88`；
  val AUC **0.7244** / val acc **0.6265**，是默认架构 ckpt 里验证集最好的一组）。
- 特征：冻结 CLIP-L/14（768-d），训练时的视觉特征缓存是
  `tmp/cache/data/vision_emb_l14.npz` / `text_emb_l14.npz`；
  推理时生成图直接用同一个 CLIP 视觉塔在线编码，不依赖 `aweme_id`。
  **transformers 5 口径（2026-11-15 修复）**：
  `CLIPModel.get_image_features/get_text_features` 在 transformers ≥5
  （本环境 5.3.0）返回 `BaseModelOutputWithPooling`，不再直接返回投影后的
  tensor。推理统一经 `_clip_feature_tensor()` 取 **`pooler_output`**
  （= `visual_projection(post_layernorm(CLS))` / `text_projection(EOS)`），
  与训练缓存逐图 cosine **0.9997–1.0004**（GPU fp16，4 张同 aweme 图）；
  作为对照，误用 `last_hidden_state` 全 token 均值池化 + projection
  只有 **0.14–0.27**，`CLS+post_layernorm+projection` 与 `pooler_output`
  逐位一致。训练脚本 `ctr/prepare_data.py::encode_vision_gpu` /
  `encode_text` 当年用的就是旧版 `get_*_features` 返回值，所以这是
  **训练口径 = 推理口径**。
  GPU 上按训练时的口径走 fp16；CPU 上只能 fp32，特征与缓存有约 1e-2 的
  数值差异，绝对分不要和训练集 aweme 的分数逐位比较，同一广告内排序不受影响。
- **量级参照**：同一 ckpt 在训练 pair 上的 logit 分布为
  mean≈0.79 / std≈2.37 / p5≈-3.79 / p95≈3.52 / max≈19.2
  （CSV 原始 CTR mean≈1.35%，p5~p95≈0.44%~2.38%）。
  生成图是分布外输入，单条 logit 落到 ±8 也不意外（实测生成 case 有 2.3/7.0）；
  它是 within-ad 相对 logit，不是 pCTR，不能按「6.98 = 698% CTR」解读。
- 输入：
  - 图集：1~8 张（agent 场景 1-3 张），CLIP 逐图编码 + attention pooling；
  - title / query：CLIP 文本塔；空 query 用训练缺省 token `[FEED]`；
  - 结构化：`l1..l4` 类目映射到 `l1_vertical_tag..l4_vertical_tag`，
    `country/inventory_type/ad_type/is_smb_advertiser` 缺失时用训练缺省
    `__MISSING__`（vocab index 0），`age` 缺省 0，`n_img` = 实际图数。
- 输出：`{"score": float, "note": "同广告内相对分"}`。`score` 是模型 logit，
  **可为任意实数**；只在同一广告/同一 campaign 的多套图集之间做相对排序时有意义。
  **不是 pCTR，不能跨广告比较，也不能做出价。**
- 加载：`score_carousel.py` 根据 ckpt 的 state-dict 形状自动重建模型
  （pool/pool_pos/transformer、concat/crossattn、adapter、OCR 分支），
  因此不会把 L/14 768-d 特征误配到 B/32 ckpt。
- 默认跑 CPU（`SCORE_CLIP_DEVICE=cpu`），避免和出图（GPU0）/27B（GPU1）抢显存；
  CLIP-L/14 首次加载可能 2-3 分钟（bytenas 冷读），模型会进程内缓存复用；
  stage 到节点本地后约数秒（见下面「模型加载与批量耗时」）。

### 3) Relevance：query × 图集

- **选定 ckpt**：`outputs/20261110_041953_relevance_clip_hard/runs/hard_neg/best.pt`
  （最新 hard-mining run 中多图指标最优：multi acc **0.6848**，比 control 高
  +1.39pp，bootstrap CI [+0.57, +2.20]；overall pairwise **0.9091**）。
- 模型：CLIP-L/14 + LoRA（r=16 / α=32），`fusion=max`；
  `max_cos = max_i cos(query, image_i)`，`score = sigmoid(max_cos / tau)`；
  `tau` 和 4 档阈值都从 `best.pt` 读取，不写死。
- 输出：`{"score": 0-1, "label": "高相关|中相关|低相关"}`。
  label 用 ckpt 自带的 4 档阈值（`不相关/低相关/中相关/高相关`），
  按契约把「不相关」并入「低相关」；`score` 仍是 sigmoid 后的连续值。
- query 为空时退回 `title`，再退回 `product.name`，保证页面有分；
  README 口径：这类 case 的 relevance 分数解释力弱，页面应标出 query 为空。
- 默认 CPU（同 CTR，`SCORE_CLIP_DEVICE` 可覆盖）；LoRA 权重由 `peft` 加载。
  `_ensure_peft_libs()` 会自动把 `SCORE_PYLIBS` / 本地 staging
  `/mnt/local/localcache00/pylibs_peft`（若存在）/ `$M/tmp/pylibs/peft_py311`
  **append** 到 `sys.path`。用 append 而不是 insert：只补 venv 缺的
  `peft`+`accelerate`，不覆盖 venv 里更新的 numpy/safetensors/transformers，
  也不修改 `envs/unifiedreward` 这个共享 venv。因此不再需要手工设 `PYTHONPATH`。
- 与 CTR 相同：transformers 5 的 `get_*_features` 返回对象，
  `score_relevance` 也统一取 `pooler_output`；训练脚本
  `relevance/train_clip_finetune.py::forward_scores` 当年用的就是旧版返回的
  投影向量（`img`/`txt` 再各自 L2 normalize），口径一致。
- agent baseline 用 klein 出图时 GPU0 只占约 11GB，建议 scoring 进程设
  `SCORE_CLIP_DEVICE=cuda:0`（CLIP-L/14 约 1.7GB），每条 case 的 ctr/relevance
  从 CPU 的数十秒降到亚秒级；跑 flux-2-dev（106GB balanced 占满两卡）时保持 CPU。

### 4) 模型加载与批量耗时（`--score-only`）

- 三路模型都是**进程级缓存**：27B 在 `_QWEN_BACKENDS`、CLIP+CTR 在
  `_CTR_CACHE`、CLIP+LoRA+fusion 在 `_REL_CACHE`。`--score-only` 在一个进程内
  顺序跑完整批次，每个模型只加载一次；不要每个 case 起一个 python。
- 实测（worker B / `1180225`，`CUDA_VISIBLE_DEVICES=1`，27B 在物理 GPU1、
  CLIP 在 CPU，5 个 case 同一进程）：

  | case | 图数 | score 耗时 |
  |---|---|---|
  | 7631954882077003009（首条） | 3 | **173.31s** |
  | 7656859487306927380 | 2 | 88.93s |
  | 7669931159962275073 | 2 | 92.37s |
  | 7670800311505751310 | 3 | 123.82s |
  | 7672766189394808084 | 2 | 134.70s |

  首条包含 27B 加载（18.1s）+ ctr/relevance 各一次 CLIP-L 加载 + peft wrap；
  第 2~5 条只剩 27B 判分（2 图约 89~135s，3 图约 124s）。
  全程日志计数：`CLIPModel LOAD REPORT` **2 次**、`[model] mode=lora` **1 次**、
  `[qwen] loaded` **1 次**，证明没有按 case 重载。
- 修复前 relevance 的 `build_model` 是「先加载 CLIP、再 `import peft`」；
  peft 缺失时 `_REL_CACHE` 不会缓存，**每个 case 都会重载 CLIP-L/14**。
  现在 `_ensure_peft_libs()` 先行注入 peft，加载成功并缓存。
- **CLIP 冷启动**：HF cache 在 bytenas 上单流约 3.5MB/s，1.6GB 的 L/14
  冷读可能数分钟（修复前单 case 665s 的主因）。可先运行
  `tmp/stage_clip_local.sh`（16 路分段拷 1.6GB blob）到
  `/mnt/local/localcache00/hf_cache_local`，跑分时设
  `HF_HOME=/mnt/local/localcache00/hf_cache_local`；本地盘读入约 4s。
- **可见卡重编号**：`CUDA_VISIBLE_DEVICES=1` 会把物理 GPU1 重编号为
  `cuda:0`，所以 `SCORE_QWEN_DEVICE` / `SCORE_CLIP_DEVICE` 要写 `cuda:0`；
  写 `cuda:1` 会因只有 1 张可见卡而报错。

---

## CLI

### 单条

```bash
python3 code/reward/score_carousel.py \
  --case-json <agent_baseline/<run>/<cid>.json> \
  --images <agent_baseline/<run>/<cid>
```

- `--case-json` 可以是 T1 的 `<cid>.json`（只有 carousel_id/query/imgs，
  会自动从 `cases.json` 补齐 product/参考图），也可以直接是 `cases.json` 的一条。
- `--images` 里的图片按自然序 `img1.png, img2.png, ...` 使用；
  不传时读 `<cid>.json` 的 `imgs[*].image`。
- 结果打印到 stdout；`--out-json` 可另存。

### 批量回填 `<cid>.json` 的 `rewards`

```bash
python3 code/reward/score_carousel.py \
  --run-dir <agent_baseline/<run>> --workers 2
```

- 逐 case 读取 `<run>/<cid>.json`，按 `imgs[*].image`（或 `<run>/<cid>/img*.png`）
  取图，写入 `rewards`；已有非空 `rewards` 默认跳过，`--force` 重打。
- `--limit N` 最多补 N 个**未打分**的 case（已跳过的不计数）；
  `--judge none` 跳过 badcase（只补 ctr/relevance）。
- `--workers 2` 是线程并发：不同 case 的 ctr/relevance 可重叠，
  但 27B 请求由锁串行化（单卡），磁盘写入按文件原子替换。
- 退出码：全部成功 0；有 case 失败 1。
- 如果 scoring 进程和出图在同一个 worker：启动时不要只暴露 GPU0
  （用 `CUDA_VISIBLE_DEVICES=0,1` 或不设），并保持 `SCORE_QWEN_DEVICE=cuda:1`；
  否则 27B 会因看不到 `cuda:1` 返回 error（ctr/relevance 仍正常）。
- `score_case` 内部顺序是 badcase → ctr → relevance，同一个进程内模型常驻缓存；
  一个批次应该在一个进程里跑完，不要每个 case 起一个 python。

### CPU 解析/回填测试（不加载大模型）

```bash
python3 -m unittest discover -s code/reward/tests -v
```

覆盖：per-image JSON 的代码块/前后缀/键名变体（`1`/`image_2`）、
扁平 defect 列表、无效 type 过滤、极端类型 0 分、缺失 per_image 回退、
score 规则覆盖模型自报分、失败返回 `score=null+error`、
`--run-dir` 的跳过/`--force`/并发回填、T1 JSON 与 cases.json 合并。

---

## 已知限制

1. **CTR 是相对分**：模型只在同一广告的图集对上训练（within-ad pairwise），
   输出 logit 没有跨广告校准；不同广告的 ctr 分数不可比，页面上只能用于
   同一广告多套图的排序，不能当 pCTR 或出价依据。
2. **Relevance 的「不相关」被并入「低相关」**：契约只允许三档 label；
   需要 4 档时读 `score` 与 ckpt 里的阈值自行分档。
3. **badcase 的 per_image 依赖 27B 输出质量**：解析器会过滤非法 type、
   补全缺失的图 key、按规则重算分数，但模型漏看的小字/局部缺陷无法补救；
   每条缺陷的 `evidence` 应直接展示在页面上供人工复核。
4. **27B 吞吐**：单条 100-125s，100 个 case 约 3 小时（单卡串行）；
   不要在同一张卡上并行起多个 27B 进程。
5. **CLIP 首次加载慢**：ctr/relevance 默认 CPU；HF cache 在 bytenas 上冷读
   1.6GB 的 L/14 可能数分钟。建议先 `tmp/stage_clip_local.sh` 拷到节点本地并设
   `HF_HOME=/mnt/local/localcache00/hf_cache_local`。批量模式下模型常驻进程，
   只有一次启动成本（见「模型加载与批量耗时」）。
6. **struct 特征缺失**：agent baseline 的 `cases.json` 没有 country/inventory_type/
   ad_type/is_smb/age，CTR 这些维度全部落到 `__MISSING__`/0；分数主要由
   图集、title/query、l1-l4 决定。补全这些字段需要在上游 case 里带上。
7. **图片路径**：T1 的 `<cid>.json` 里 `imgs[*].image` 建议写绝对路径；
   相对路径会依次按仓库根目录、当前目录解析。
