# 目录与命名规范（image_ads_agent）

> 上游依据：`PRD.md` 的「目录结构」一节。本文把 PRD 的口头约定落成可检查的规则，改了目录请同步改本文。

## 1. 顶层目录职责

| 目录 | 放什么 | 不放什么 |
|---|---|---|
| `tmp/benchmark/` | 数据集与派生物（原始表、特征 npz、pair csv、反推 json） | 训练产物、日志 |
| `tmp/models/` | 基模权重（CLIP/SigLIP/生图模型） | 微调产物（放 outputs） |
| `tmp/outputs/`（别名 `outputs/`） | **每次训练/评估/生成一个 run 目录**，含模型、指标、配置、结果 | 散落的日志、缓存、临时脚本 |
| `code/` | 代码。`code/data_process` / `code/reward` / `code/agent` / `code/image_gen` / `code/rl` / `code/tools` | 运行产物 |
| `docs/` | 方案、手册、本规范 | — |
| `tmp/` | 数据集、实验产出、模型软链、缓存、日志、心跳、探针、smoke、orchestrator state | 需要长期留存的结论 |
| `webs/` | data-vis 前后端 | — |
| `.venv/` | 正式任务的虚拟环境 | — |

除以上目录外，不在项目根新增目录。根目录只有 `outputs` 是指向 `tmp/outputs` 的兼容软链；`data` / `models` 软链已移除，代码统一写 `tmp/benchmark/`、`tmp/models/`。

## 2. outputs/ 命名规范（硬规则）

1. 根目录只允许两类条目：
   - `YYYYMMDD_HHMMSS_任务名/` —— 一个 run 一个目录，时间取 **启动时刻**（本地时间）；
   - `overview.md` —— 索引文件。
2. 根目录**不得有散文件**（`.log` / `.json` / `.md` 报告都不行）。日志进 `tmp/logs/`。
3. `任务名` 用蛇形小写、表意、可跨 run 复用（如 `full_v1`、`plan_ctr20_transformer`、`relevance_clip_v12`）；同一实验族靠时间戳区分。
4. 唯一例外：RL 用二级结构 `outputs/rl/<run>/`（`code/rl/*` 硬编码），但 `<run>` 名字里必须带日期（如 `grpo_rl_32gpu_v5_20261124`）。
5. run 目录内部约定：

| 文件 | 含义 |
|---|---|
| `settings.json` | 训练配置（train_pairs/val_pairs/epochs/batch/lr/结构/编码器） |
| `metrics.jsonl` | 逐步指标（step/epoch/loss/train_auc/val_auc） |
| `best.pt` / `ckpt.pt` | 模型权重 |
| `done.json` | 结束状态（best_val_auc、steps、finished_at） |
| `run.log` | 该 run 的日志 |
| `eval_settings.json` + `results.txt` | 评估 run |
| `report.md` | 汇总型 run（如自动研究） |

## 3. tmp/ 结构

```
tmp/
  benchmark/            # 数据集（软链到共享盘 carousel）
    data_process/       # 临时/一次性数据处理脚本
  outputs/              # 实验产出（原 outputs/）
  models/               # checkpoint 软链（指向共享盘 checkpoints，内部 <org>/<model> 两级）
  plan_ctr/             # plan-ctr 线归档（venv tar、历史 run 备份、plan_feats_shards）
  logs/                 # 运行日志（原 outputs 根目录的 143 个日志已迁到这里）
    archive_<时间戳>/   # 历史归档
    heartbeat/          # GPU 心跳
  <任务名>/             # 某条流水线的 scratch（state.json、中间 pairs、临时报告）
  cache/                # 特征缓存（vision_emb.npz / text_emb.npz / plan_emb.npz）
```

## 4. tmp/benchmark/ 结构

`tmp/benchmark/<业务域>/<数据窗口>/`，例如 `tmp/benchmark/carousel_reward/20261001_20261030_feed/`：

- 原始表：`feed_pairs_all_v2*.csv`
- 派生特征：`embedding/`、`ocr/`、`plan_emb.npz`
- 反推结果：`plan_infer/*.json`
- 训练用 pair：`plan_pairs/pairs_{ctr20,ctr10,rm}.csv`

## 5. 工具（都在 `code/tools/` 与 `code/reward/ctr/scripts/`）

| 命令 | 作用 |
|---|---|
| `python3 code/tools/check_outputs_layout.py` | 检查 outputs 是否合规，有违规退出码 1（提交前跑） |
| `python3 code/reward/ctr/scripts/make_outputs_overview.py` | 重建 `outputs/overview.md`（训练表 + 评估表 + 其他目录表 + 规范） |
| `python3 code/tools/reorg_outputs.py --dry-run` | 打印整理计划；去掉 `--dry-run` 执行；`--undo <manifest>` 回滚 |

只要新增/改动了 run 目录，就跑一次 `check_outputs_layout.py --fix`（会顺带重建 overview.md）。

## 6. 迁移记录

- 2026-11-05：`reward/ctr/runs/*` 按 `settings.json` 的 `started_at` 重命名为 `YYYYMMDD_HHMMSS_*`。
- 2026-11-25：把 outputs 根目录 143 个散日志/临时目录清到 `tmp/`；`autoresearch/` 补时间戳；`plan_rm_auto/` 拆成 `tmp/plan_rm_auto/`（state/log）+ `tmp/benchmark/.../plan_pairs/`（训练 pair）+ `outputs/20261124_170158_plan_rm_auto/`（报告）。完整 manifest：`tmp/outputs_reorg_20261125_104208.json`。
- 2026-12-04：`data` / `models` / `outputs` 移入 `tmp/`（`data` 改名 `tmp/benchmark`）；根 `data_process/` 合并进 `code/data_process/`（临时脚本进 `tmp/benchmark/data_process/`）；D1–D3 归档到 `tmp/plan_ctr/`。
- 2026-12-04（续）：删除根目录 `data`、`models` 两条兼容软链，代码内所有 `data/...`、`models/...` 引用改为 `tmp/benchmark/...`、`tmp/models/...`（绝对路径改为 `<repo>/tmp/...`）；只保留 `outputs -> tmp/outputs` 一条软链。