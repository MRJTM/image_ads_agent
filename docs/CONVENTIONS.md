# 目录与命名规范（image_ads_agent）

> 上游依据：`PRD.md` 的「目录结构」一节。本文把 PRD 的口头约定落成可检查的规则，改了目录请同步改本文。

## 1. 顶层目录职责

| 目录 | 放什么 | 不放什么 |
|---|---|---|
| `tmp/benchmark/` | 数据集与派生物（原始表、特征 npz、pair csv、反推 json） | 训练产物、日志 |
| `tmp/models/` | 基模权重（CLIP/SigLIP/生图模型） | 微调产物（放 `tmp/output/`） |
| `tmp/output/` | **每次训练/评估/生成一个 run 目录**，含模型、指标、配置、结果 | 散落的日志、缓存、临时脚本 |
| `code/` | 代码。`code/data_process` / `code/{ctr,relevance,badcase}` / `code/agent` / `code/image_gen` / `code/agent` / `code/tools` | 运行产物 |
| `docs/` | 方案、手册、本规范 | — |
| `tmp/` | 四类目录 `benchmark/` / `code_dev/` / `doc_draft/` / `output/`，加运行依赖缓存（`cache`/`env`/`plan_ctr`/`certs`/`analysis`）与 `models` 软链 | tmp 根散文件、需要长期留存的结论 |
| `webs/` | data-vis 前后端 | — |
| `.venv/` | 正式任务的虚拟环境 | — |

除以上目录外，不在项目根新增目录。根目录没有任何兼容软链（`data` / `models` / `outputs` 均已删除），代码统一写 `tmp/benchmark/`、`tmp/models/`、`tmp/output/`。

## 2. output/ 命名规范（硬规则）

1. 根目录只允许三类条目：
   - `YYYYMMDD_HHMMSS_任务名/` —— 一个 run 一个目录，时间取 **启动时刻**（本地时间）；
   - `overview.md` —— 索引文件；
   - `_archive_submits/` —— 未匹配到 run 的历史提交包归档（只增不改，见其 README）。
2. 根目录**不得有散文件**（`.log` / `.json` / `.md` 报告都不行）。该次运行的日志放 run 目录内（根或 `logs/`），不建全局日志目录。
3. `任务名` 用蛇形小写、表意、可跨 run 复用（如 `full_v1`、`plan_ctr20_transformer`、`relevance_clip_v12`）；同一实验族靠时间戳区分。
4. 唯一例外：RL 用二级结构 `tmp/output/rl/<run>/`（`code/agent/*` 硬编码），但 `<run>` 名字里必须带日期（如 `grpo_rl_32gpu_v5_20261124`）。
5. run 目录内部约定：

| 文件 | 含义 |
|---|---|
| `settings.json` | 训练配置（train_pairs/val_pairs/epochs/batch/lr/结构/编码器） |
| `metrics.jsonl` | 逐步指标（step/epoch/loss/train_auc/val_auc） |
| `best.pt` / `ckpt.pt` | 模型权重（根或 `ckpt/`，保持原位，见 2.1） |
| `done.json` | 结束状态（best_val_auc、steps、finished_at） |
| `submit/` | 该 run 的 mlx job 提交配置（`submit.yaml`、README、preflight 等） |
| `logs/` | 辅助运行日志（心跳、启动、探针等） |
| `run.log` | 该 run 的主日志/状态文件（保留在 run 根） |
| `eval_settings.json` + `results.txt` | 评估 run |
| `report.md` | 汇总型 run（如自动研究） |

### 2.1 run 目录约定（一次实验一个文件夹）

**一次实验 = 一个 run 目录，目录自包含。** 新增 run 时按这个结构放：

| 子路径 | 放什么 | 规则 |
|---|---|---|
| `submit/` | `submit.yaml`、提交 README、preflight 脚本与输出 | 一次提交一个目录；同 run 多次重提则合并去重 |
| `logs/` | `gpu_heartbeat*.log`、`*_launch.log`、`probe_*.log`、`*.out` 等辅助日志 | 从 run 根归入；原来就在 `logs/` 的不动 |
| run 根 | `settings.json`、`metrics.jsonl`、`done.json`、`results.txt`、`report.md`、`README.md` | 结果与状态文件 |
| `run.log` / `probe.log` / `port.log` / `report.log` | 状态/主日志 | 保留在 run 根，不移动（entry 脚本按根路径写/读） |
| ckpt / 权重 | `ckpt.pt`、`best.pt`、`adapter_step*`、`ckpt/`、`rank*/adapter_step*` | **保持原位**，很多 resume 脚本硬编码路径；README 的「目录约定」注明位置 |

- 若权重原本在 run 目录**外面**：移进该 run 的 `ckpt/`；移动前 grep 引用，有硬编码旧路径就在旧位置留软链并在迁移记录里写明。
- 每个 run 的 `README.md` 必须有「目录约定」小节，列出 `submit/`、`logs/`、ckpt 的实际位置。
- `tmp/submit` 不再单独存在；历史提交包已按 run 归位，未匹配的进 `tmp/output/_archive_submits/`。

## 3. tmp/ 结构

```
tmp/                          # 根只放目录（+ models 软链），不放散文件
  benchmark/                  # 所有数据集（软链 → 共享盘 carousel）
    <数据集>/README.md        # 来源/生产逻辑/数据量/用途
    <数据集>/code/            # 取数代码与 SQL 索引（实体代码在 code/data_process）
  code_dev/                   # 某次代码开发/MR 的中间产物，README 记目的/改动/MR
  doc_draft/                  # 飞书文档草稿（XML/图表），README 记目标文档与修改
  output/                     # 离线评估/训练产出
    YYYYMMDD_HHMMSS_任务名/   # 一个 run 一个目录：submit/ + logs/ + 结果 + README
    rl/<run>/                 # RL 例外（code/agent 硬编码）
    _archive_submits/         # 未匹配到 run 的历史提交包（原 tmp/submit）
    overview.md               # 工具生成的索引
  models/                     # checkpoint 软链（共享盘 checkpoints，<org>/<model>）
  plan_ctr/                   # plan-ctr 线归档（venv tar、feats shards）
  cache/  env/  certs/  analysis/
                              # 运行依赖缓存（保留，见 tmp/README.md）
```

## 4. tmp/benchmark/ 结构

数据集直接放在 `tmp/benchmark/<数据窗口>/`（2026-12-05 起不再套业务域层），当前只有三个：

- `20261001_20261030_feed/`：主 feed 窗口
- `20260809_20261129_feed/`：ROW-only 新全量窗口
- `20261003_20261017_search_3d/`：search 3D 事后分析参考集

每个窗口内固定三块：`base_data/`（hive 取数、图片 URL、`feed_pairs_all_v2*.csv`、`labels_v2_*.csv`、`raw_units/`）、`feature/<YYYYMMDD>_<任务>_<模型>/`（url_parse、embedding、OCR、plan 反推、plan embedding、query 生成等加工结果；`plan_pairs/` 放在 plan_infer 目录下）、`train_val_test/<YYYYMMDD>_<任务>/`（5 折/OOT 或 case 划分 + `split.json`）。数据集根只留 `README.md` + 这三块；生成的 baseline 进 `tmp/output/`。一次性脚本与生产日志在 `tmp/benchmark/code/`。

## 5. 工具（都在 `code/tools/` 与 `code/reward/ctr/script/`）

| 命令 | 作用 |
|---|---|
| `python3 code/tools/check_outputs_layout.py` | 检查 `tmp/output` 是否合规，有违规退出码 1（提交前跑） |
| `python3 code/reward/ctr/script/make_outputs_overview.py` | 重建 `tmp/output/overview.md`（训练表 + 评估表 + 其他目录表 + 规范） |
| `python3 code/tools/reorg_outputs.py --dry-run` | 打印整理计划；去掉 `--dry-run` 执行；`--undo <manifest>` 回滚 |

只要新增/改动了 run 目录，就跑一次 `check_outputs_layout.py --fix`（会顺带重建 overview.md）。

## 6. 迁移记录

- 2026-11-05：`reward/ctr/runs/*` 按 `settings.json` 的 `started_at` 重命名为 `YYYYMMDD_HHMMSS_*`。
- 2026-11-25：把 `tmp/output` 根目录 143 个散日志/临时目录清到 `tmp/`；`autoresearch/` 补时间戳；`plan_rm_auto/` 拆成 `tmp/plan_rm_auto/`（state/log）+ `tmp/benchmark/.../plan_pairs/`（训练 pair）+ `tmp/output/20261124_170158_plan_rm_auto/`（报告）。原迁移 manifest 已于 2026-12-05 清理。
- 2026-12-04：`data` / `models` / `outputs` 移入 `tmp/`（`data` 改名 `tmp/benchmark`）；根 `data_process/` 合并进 `code/data_process/`（临时脚本进 `tmp/benchmark/data_process/`）；D1–D3 归档到 `tmp/plan_ctr/`。
- 2026-12-04（续）：删除根目录 `data`、`models` 两条兼容软链，代码内所有 `data/...`、`models/...` 引用改为 `tmp/benchmark/...`、`tmp/models/...`（绝对路径改为 `<repo>/tmp/...`）；只保留 `outputs -> tmp/output` 一条软链（2026-12-05 已删除，见下）。
- 2026-12-05（item 37）：tmp 四类化。原 tmp 下的 output 目录统一为 `tmp/output`；`tmp/logs` 563 项按名分发进 `output/<run>/`（匹配不上删除）；66 个无产出 output 目录与 28 个 triton 缓存删除；37 个 RL 测试目录移到 `output/rl/_archive_probe_runs/`（不删）；183 个 run 补最小 README；`benchmark/`、`code_dev/`、`doc_draft/`、`output/` 各补 README 与索引；老 entry 脚本的 `tmp/logs` 改写到 `tmp/output/_runtime_logs/`。逐项清单：`tmp/code_dev/20261204_仓库整理/TMP_REORG_APPENDIX.csv`。
- 2026-12-05（item 38）：删除根目录 `outputs` 兼容软链；`code/`、`webs/`、`docs/`、`PRD.md`、`CLAUDE.md` 与 yaml 配置里对根 `outputs/` 的引用全部改为 `tmp/output/`（绝对路径改为 `<repo>/tmp/output`），运行时不再依赖根软链。
- 2026-12-05（item 42）：feed 数据集内部结构重整。两个 feed 窗口 + `noneu`/`v31_rehearsal` 统一为 `base_data/`（`carousel_info/*` 平铺 + 原始 CSV + `raw_units/`）、`feature/<YYYYMMDD>_<任务>_<模型>/`、`train_val_test/<YYYYMMDD>_<任务>/`（原 `train_v_test`）；`image_gen_baseline` 移到 `tmp/output/20261111_045200_image_gen_baseline_flux-gemini/`；`plan_emb` 按 encoder 拆分；`plan_pairs` 从 `base_data/` 移到对应 plan_infer feature 目录；83d 删除 3 个 pilot；每个数据集补 `train_val_test/README.md` 汇总（含 relevance/badcase/RL/image-gen GRPO setting）；代码/文档路径同步。计划见 `tmp/code_dev/20261205_数据集布局/PLAN.md`。
- 2026-12-05（item 41）：`tmp/benchmark` 扁平化。删除 `restore_input/`；三个保留数据集从 `carousel_reward/` 上移一层；`feed_noneu` 并入 `20261001_20261030_feed/noneu/`，`v31rehearsal` 并入 `20261001_20261030_feed/v31_rehearsal/`；删除 `feed_pilot`、`demo`；`carousel_reward/code` 上移为 `benchmark/code`；代码/文档中 `carousel_reward` 路径层全部去掉。计划见 `tmp/code_dev/20261205_benchmark扁平化/PLAN.md`。
- 2026-12-05（item 39）：归档 `tmp/submit`（63 目录 + 2 散文件）。34 个同名提交包移入 `tmp/output/rl/<run>/submit/`；29 个无唯一对应 run 的移入 `tmp/output/_archive_submits/`（含 `_loose/mlx_config.yaml`），`ref_job_40e0804b.yaml` 按 `job_def_name` 归到 `imgctr_1x8_smoke3_20261129`；`tmp/submit` 已删除。508 个 run 根辅助 `*.log` 归入 `<run>/logs/`（`run.log`/`probe.log`/`port.log`/`report.log` 作为状态文件留在根）；`tmp/plan_ctr/..._noval_bak3`（4.1G adapter 备份）移入 `planctr_1x8_4dp_val_20261128/ckpt/`；222 个 run README 补「目录约定」。映射见 `tmp/code_dev/20261205_submit归档/PLAN.md`。
