这是一个结合query的图集广告生成项目，详细的业务背景和技术方案参考：[my.feishu.cn/docx/QkB8dC3Dco783wxyRznciBgXnHh](https://my.feishu.cn/docx/QkB8dC3Dco783wxyRznciBgXnHh)

## 目录结构

项目根：`/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent`（下文用 `$M` 指代）。

**核心约定：新产出一律进 `tmp/`。** 仓库根只保留代码和文档；运行时产物一律在 `tmp/`（git 忽略）。

```
$M/
├── code/                     # 训练 / 推理 / 评测代码
│   ├── agent/                # 智能体：planner、generate、score、run_baseline、scripts 入口
│   ├── data_process/         # 数据处理（只放训练/推理强相关）
│   ├── image_gen/            # 图像生成：build_cases、run_local_models、FLUX 编码、mlx_config_*.yaml、scripts
│   ├── reward/               # 奖励模型：badcase、ctr、ctr_plan、ctr_v3、relevance、score_carousel
│   ├── rl/                   # GRPO 训练：grpo/rollout/scheduler/vllm_backend/envs 等
│   └── tools/                # 目录自检与迁移：check_outputs_layout.py、reorg_outputs.py
├── tmp/                      # 所有运行时产物（git 忽略）
│   ├── benchmark/            # 数据集（软链到共享盘 carousel）
│   │   └── data_process/     # 临时/一次性数据处理脚本与反推脚本
│   ├── output/               # 离线评估/训练产出；run 内含 submit/ + logs/，未匹配提交包在 _archive_submits/
│   ├── code_dev/             # 某次代码开发/MR 的中间产物
│   ├── doc_draft/            # 飞书文档草稿（XML/图表）
│   ├── models/               # checkpoint 软链（指向共享盘 checkpoints）
│   ├── plan_ctr/             # plan-ctr 线归档：venv tar、plan 特征分片
│   ├── cache/                # 特征缓存（vision/text/plan embedding）
│   └── env/                  # 训练/运行环境依赖：pylibs（依赖闭包）、wheels（离线轮子）、hf_cache（HF_HOME）
├── shared_context/           # agent 交接记录
├── docs/                     # 方案、手册、规范、正式图（docs/assets）
├── webs/                     # data-vis 前后端
├── .venv/                    # 正式任务用的 Python 虚拟环境
└── PRD.md                    # 本文件
```

### 顶层目录职责

| 路径 | 作用 | 不该放什么 |
|---|---|---|
| `code/` | 训练、推理、评测、数据处理的源码；按子模块分：`agent/`（智能体）、`image_gen/`（生图）、`reward/`（奖励模型）、`rl/`（GRPO）、`data_process/`（数据处理）、`tools/`（工具） | 运行产物、日志、数据集 |
| `code/data_process/` | **只放和训练/推理强相关的数据处理**，例如 case 构建上游的落地页解析、query 生成、验证集切分、feed 拉取与标签/折划分 | 一次性实验脚本、模型对比脚本 |
| `tmp/benchmark/` | 数据集：`<数据窗口>/`，如 `20261001_20261030_feed/`，内部固定 `base_data/`（原始表/图片 URL/CSV）、`feature/`（加工结果）、`train_val_test/`（训练划分）；物理位置在共享盘 `/mnt/bn/.../zhijie/data/carousel` | 代码、模型权重 |
| `tmp/benchmark/code/` | 临时/一次性数据处理脚本与生产日志（模型对比、query 分级复核、缓存修复、Qwen 部署调试等）；需要长期复用的才往 `code/data_process/` 提 | 训练/推理主链路代码 |
| `tmp/output/` | 每次训练/评估/生成一个 `YYYYMMDD_HHMMSS_任务名/` 目录，含 `submit/`、`logs/`、模型、指标、配置、结果；根目录只允许 run 目录、`README.md`、`overview.md`、`rl/`、`_archive_submits/`、`_runtime_logs/` | 散落的日志、缓存、临时脚本 |
| `tmp/models/` | 基模权重软链，指向 `/mnt/bn/.../zhijie/checkpoints`；内部按 HuggingFace 两级结构 `<org>/<model>` 存放（见下） | 微调产物（放 `tmp/output/`） |
| `tmp/plan_ctr/` | plan-ctr 线不删除的归档：`venv_img.tar`、`plan_feats_shards/` | 新的实验产出 |
| `tmp/code_dev/` | 某次代码开发/MR 的中间产物（评审、计划、临时脚本） | 最终运行结果（放 `tmp/output/`） |
| `tmp/doc_draft/` | 飞书文档的中间产物与草稿（XML、图表） | 最终稿 |
| `shared_context/` | 各类 agent 的信息与改动记录，见下方「shared_context 约定」 | 代码 |
| `docs/` | 项目介绍、技术方案、用户手册、目录规范、正式图（`docs/assets/`） | 草稿图（放 `tmp/doc_draft/`） |
| `webs/` | data-vis 前后端网页 | — |
| `.venv/` | 正式任务的虚拟环境，启动任务时直接用，避免每次重装 | — |

### tmp/ 内软链

根目录**没有任何兼容软链**（`data` / `models` / `outputs` 均已删除）。数据集、checkpoint 与产出统一从 `tmp/` 读取：

- `tmp/benchmark -> /mnt/bn/genai-global-apply-ml/zhijie/data/carousel`（数据集根）
- `tmp/models -> /mnt/bn/genai-global-apply-ml/zhijie/checkpoints`（基模权重根）
- `tmp/output/`（真实目录；代码、脚本、文档一律写 `tmp/output/...`）

代码里一律写 `tmp/benchmark/...` 与 `tmp/models/...`（或用 `<repo>/tmp/benchmark/...` 绝对路径）；不要再新增 `data/...` 或 `models/...` 引用。2026-12-04 已把历史代码中的 `data/`、`models/` 全部迁移到 `tmp/` 下；2026-12-05 删除了根 `outputs` 软链，所有引用改为 `tmp/output/`。

### `tmp/models/` 两级结构（2026-12-04）

`tmp/models` 指向的共享盘 `checkpoints/` 按 HF 的 `<org>/<model>` 组织，org 用 HF 上的组织名/用户名：

```
checkpoints/
├── Qwen/                       # Qwen3-*、Qwen3.5-*、Qwen3.8-*、Qwen3-Embedding-*、
│                               # Qwen3-VL-Embedding-*、Qwen3-VL-8B-Instruct、Qwen-Image-*
├── BAAI/bge-m3
├── black-forest-labs/          # FLUX.2-dev、FLUX.1-dev、flux-3-image-klein
├── openai/clip-vit-base-patch32
├── laion/CLIP-ViT-H-14-laion2B-s32B-b79K
├── google/siglip-so400m-patch14-384
├── Salesforce/blip-vqa-base
├── stabilityai/stable-diffusion-3.5-medium
├── jieliu/                     # SD3.5M-FlowGRPO-{GenEval,PickScore,Text}
├── CodeGoat24/UnifiedReward-7b-v1.5
├── yuvalkirstain/PickScore_v1
├── THUDM/ImageReward
├── tianweiy/HPSv2
├── Wan-AI/                     # Wan2.1-T2V-1.3B、Wan2.1-T2V-14B、Wan2.1-I2V-14B-480P
├── openvla/                    # openvla-7b、openvla-7b-finetuned-libero-spatial
├── _vendor/                    # 非 HF repo：mask2former_geneval（mmdet model-zoo）、
│                               # paddleocr（PaddleOCR 官方 whl）、UniDet（GitHub release）
└── .hf_home/  .ms_cache/       # HF 缓存，勿动
```

代码引用示例：`tmp/models/black-forest-labs/FLUX.2-dev`、`tmp/models/Qwen/Qwen3.8-27B`、`tmp/models/openai/clip-vit-base-patch32`。新增模型按 `<org>/<model>` 放，非 HF 来源放 `_vendor/`。

### tmp/output/ 规范

1. 每次训练/评估/生成一个 `日期_时间戳_任务名/` 子目录（时间取启动时刻，任务名蛇形小写、表意），根目录只允许 run 目录、`README.md`、`overview.md`、`rl/`、`_archive_submits/`、`_runtime_logs/`，**不许放散文件**。
2. run 目录自包含：`submit/`（提交配置）、`logs/`（心跳/启动/探针等辅助日志）、结果（`settings.json` / `metrics.jsonl` / `best.pt` / `done.json` / `run.log`；评估 run 用 `eval_settings.json` + `results.txt`）和 `README.md`（含「目录约定」）。`run.log`/`probe.log`/`port.log`/`report.log` 作为状态文件留在 run 根；ckpt 保持原位并在 README 注明。
3. `overview.md` 记录每个目录的启动时间、实验、目的、setting、结果；新增 run 后跑 `python3 code/reward/ctr/script/make_outputs_overview.py` 刷新，`python3 code/tools/check_outputs_layout.py` 自检。
4. RL 用二级结构 `tmp/output/rl/<run>/`；测试/探测目录归档在 `tmp/output/rl/_archive_probe_runs/`；未匹配到 run 的历史提交包在 `tmp/output/_archive_submits/`。

### 新产出一律进 tmp/

- 实验产出 → `tmp/output/<YYYYMMDD_HHMMSS_任务名>/`
- 数据集与派生物 → `tmp/benchmark/<窗口>/`
- 该次运行的提交配置 → `tmp/output/<run>/submit/`；日志 / 心跳 / 探针 / smoke → `tmp/output/<run>/logs/`（`run.log`/`probe.log` 等状态文件留在 run 根）
- 临时数据处理代码 → `tmp/benchmark/code/`
- 模型权重 → `tmp/models/`（软链；微调产物进 `tmp/output/`）

### shared_context 约定

`shared_context/` 存放各类 agent 包括本人知道的信息和改动的记录，方便各类 Agent 之间在一起做这个项目的时候的信息共享，每个 Agent 自己创建一个 md，去把自己知道的，做过的事情写到这里，方便其他 agent 查阅。

1. `human.md`：是人类，也就是这个项目的负责人所知道的信息。
2. `xxx/` 文件夹：其他 Agent 所知道的、所做过的事情。每个 session 一个 context 文件，文件名用 `20261001_175933_[sessionid].md`。不用复述背景，把做项目过程中发现的事情、值得记录的事情、做了什么写进去即可。
3. 做过的事情要写清楚什么时候做的、做了什么事情、补充必要的细节以及结果（xxx 实验？代码修改？模型部署？文档修改？），比如：
   - 修改了什么文档（文档链接是什么？）
   - 做了什么实验，实验目的，实验 setting，实验结果是啥
   - 做了什么代码修改，修改了哪些文件，修改了哪些内容，修改了哪些行
   - 做了什么模型部署，部署了哪些模型，部署了哪些环境，部署了哪些版本
   - 以及具体的产出的结果放在哪里，结果链接等。
4. 过程中好用的 skill 和经验也记录在里边，方便其他人安装和使用。

## 如何对本项目进行开发

1. 先浏览 shared_context，知道整个项目的 context：
   - 知道整个项目的开发记录和背景信息，特别是 `human.md`，了解这个项目的负责人所知道的信息；
   - 看完 `human.md` 再看 `xxx.md`，了解其他 Agent 所知道的、所做过的事情。
2. context 信息补充：
   - 在 session 开启或者刚开发的时候，先检查 `shared_context` 里有没有自己这个 session 对应的 context 文件，如果没有就先创建；
   - 开发过程中如果发现有新的信息或者新的改动，及时补充到 `shared_context` 里；
   - 每次执行完一个任务，思考一下有什么东西要记录在 `shared_context` 里，及时补充自己的信息，避免信息丢失。