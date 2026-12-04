# Agent baseline（T1）：plan → generate → score

对「单图生成对比」的 100 个 case 跑规划 Agent 基线：url_parse 结果 + query →
LLM 规划 1~3 张图的 prompt/参考图 → FLUX 出图 → 三路 reward 打分。

契约见 `/home/tiger/.hermes/cache/scratch/agent_baseline_CONTRACT.md`，落盘字段名不变。

## 文件
| 文件 | 作用 |
|---|---|
| `planner.py` | 调 relay API（OpenAI 兼容）产出 `{plan, imgs}`；容错 JSON 抽取 + 校验 + 模板降级；也可单独跑 CLI |
| `generate.py` | `flux-3-klein`（默认）/ `flux-2-dev`（对照）出图，按每张图的 prompt + ref 生成 |
| `score.py` | 只做胶水：`from score_carousel import score_case`（由 T2 提供），不重实现打分 |
| `run_baseline.py` | 总入口：选题 → 规划（并发 + 缓存）→ 单卡出图 → 打分 → 逐 case 落盘 |
| `scripts/run_agent_worker.sh` | worker 侧环境包装（venv/驱动库/离线 HF/卡选择），透传参数 |

## 产物
```
tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline/agent_baseline/<run>/
├── <cid>.json            # 契约 JSON：plan + 每图 prompt/ref/ref_paths/image/ok/error + rewards + status
├── <cid>/img1.png ...    # 每 case 1~3 张
├── plans/<cid>.json      # 规划缓存（API 结果，先落这个，规划阶段被杀不用重跑 LLM）
├── run_meta.json         # 本次参数/模型/卡号
└── summary.json          # 状态计数 + 实测耗时
```
- `status`: `ok`（所有图成功）/ `partial`（部分图成功）/ `failed`（全失败）
- `error`: 失败原因；每张图还有自己的 `imgs.<key>.error`
- `degraded`: LLM 输出多次不合法后走了模板兜底
- `rewards`: T2 就绪前为 `null`，用 `--score-only` 补分后写入

## 命令

```bash
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd $M

# 0) 只跑 planner（CPU 可跑，验证 JSON 解析/校验/降级）
python3 code/agent/planner.py --limit 3 --out /tmp/agent_plans

# 1) smoke 3 条（T2 未就绪时先 --no-rewards）
python3 code/agent/run_baseline.py --limit 3 --no-rewards --run smoke1

# 2) 全量 100 条（worker 上，单卡 GPU0）
setsid nohup bash code/agent/scripts/run_agent_worker.sh \
  --no-rewards --run baseline_20261116 \
  > $M/tmp/logs/agent_baseline_20261116.log 2>&1 < /dev/null &

# 3) 断点续跑：同一条命令再执行一次即可（status=ok/partial 且图片齐全的 cid 跳过）
#    强制重跑：--force

# 4) T2 的 code/reward/score_carousel.py 就绪后补分
python3 code/agent/run_baseline.py --score-only --run baseline_20261116
#    或只补几条： --score-only --run ... --case-ids <cid1> <cid2>

# 5) FLUX.2-dev 对照（单 case）
#    worker 上需两张卡都可见；默认 balanced，或 FLUX2_DEVICE_MAP=cuda 走单卡预计算
CUDA_VISIBLE_DEVICES=0,1 python3 code/agent/run_baseline.py \
  --case-ids 7688059691871571231 --gen-model flux-2-dev --no-rewards --run flux2_cmp
```

每条 case 打印一行：

```
[agent i/N] <cid> imgs=<n> gen=<秒>s score=<秒>s ok=<bool>
```

## Env
| 变量 | 默认 | 说明 |
|---|---|---|
| `TOAPIS_API_BASE` | `https://toapis.cn/v1` | relay 地址 |
| `TOAPIS_API_KEY` | — | 必填（缺失则 planner 直接模板降级） |
| `AGENT_MODEL` | `gemini-3.6-flash` | 规划模型（也可 `--planner-model`） |
| `AGENT_FALLBACK_MODEL` | `deepseek-flash` | 主模型全失败后的备用模型 |
| `AGENT_TEMPERATURE` | `0.3` | |
| `AGENT_MAX_TOKENS` | `4096` | 含 reasoning tokens |
| `KLEIN_DIR` | `/mnt/local/localcache00/klein` → `$M/tmp/models/black-forest-labs/flux-3-image-klein` | 权重 |
| `FLUX2_DEV_DIR` | `/mnt/local/localcache00/flux2dev` → `$M/tmp/models/black-forest-labs/FLUX.2-dev` | 权重 |
| `FLUX2_DEVICE_MAP` | 空 | `balanced` / `cuda` / `auto`；空=单卡预计算 embeds |
| `FLUX2_MAX_MEMORY` | 空 | 仅 `device_map=auto` 时用，如 `70GiB` |
| `CUDA_VISIBLE_DEVICES` | `0`（worker 脚本） | 单卡出图 |

规划/生图参数：`--steps`（klein 默认 16，flux2 默认 50）、`--seed-base`、
`--img-retries`（默认 1）、`--plan-workers`（默认 4）、`--limit/--offset/--case-ids`。

## 设计要点 / 已知限制
- **规划与出图分两阶段**：先把所有 case 的 plan 并发跑完并缓存，再一次性加载
  pipeline 出图。避免 API 等待期间 GPU 空转被平台按 SM<35% 回收。
- **planner 校验**：1~3 张、key 必须 `img1..imgN` 连续、`ref` 必须在候选集合内；
  解析/校验失败重试 2 次，仍失败则「每个参考图一张 + 通用英文 prompt」兜底并标
  `degraded: true`。prompt 的 80-200 词规范写进 system prompt，但**只做结构校验**，
  不因字数硬失败。
- **候选参考图**：只注入本地文件存在的 `reference_images`（R0..Rn，附 role/caption/
  ocr）。cases.json 里 200 张 ref 有 2 条 `local_path=null`，这些会被跳过。
- **resume**：`<cid>.json` 存在且 `status in (ok, partial)` 且所有图片文件可读 → 跳过；
  否则重跑该 case（会复用 `plans/<cid>.json`）。`--force` 忽略已完成与规划缓存。
- **reward 胶水**：`score.py` 在 `sys.path` 里暴露 `code/reward`、`badcase/`、`ctr/`
  后 `import score_carousel`。T2 未就绪时默认打印 warning 并继续（等价 `--no-rewards`）。
- **flux-2-dev**：无 `FLUX2_DEVICE_MAP` 时用单卡「先预计算全部 text embeds，再驻留
  DiT」流程（32B DiT + 24B encoder 不能同时上 80G）；`balanced` 需要两张卡。
- **GPU1** 约定留给 27B 判分；本脚本默认 `CUDA_VISIBLE_DEVICES=0`。若在同进程内
  启用 rewards，需让 T2 自己把判分模型放到 GPU1；推荐做法是出图跑 `--no-rewards`，
  之后单独 `--score-only`。
- **心跳**：worker 加载/规划阶段 GPU 空闲，需另起
  `bash code/image_gen/scripts/keep_gpu_busy.sh 1 <logdir>` 保活；跑 rewards 时
  注意不要把 GPU1 占满。
- 图片统一 768×1344（9:16，可被 32 整除），与对比集一致。

## 实测
（跑通后补：klein 单张耗时 vs flux_2_dev 的 33s；100 case 总耗时/失败率）
