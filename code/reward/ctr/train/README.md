# `code/reward/ctr/train/` — CTR 训练入口与版本对照

本目录存放 CTR Reward Model 的命令行训练入口。v5/v4/v1 系列支持 `--config <yaml>`（CLI 参数可覆盖 YAML，最终生效配置写入输出目录的 `config_resolved.yaml`）；v2/v3/v3.2/plan-CV 入口沿用旧版命令行参数（从 `../model/*.py` 的 `__main__` 原样搬出，模型与数据容器仍留在 `../model/`）。

## 训练入口对照表

| 入口脚本 | 训练模型 | 使用数据 | 目标函数 | 选模 / 评估方式 | 默认配置（`../config/`） | 产出文件（`--out` 下） |
|---|---|---|---|---|---|---|
| `train_ctr_rm_v5.py`（主线） | `CTRRewardModelV5`（`img`/`plan`/`both` 三臂） | v5 严格时间/URL 切分 + Qwen3-VL token 缓存 | `isq` 加权 pairwise BCE（`inter` 或 `both`） | `BestTracker` 按 val `inter_auc` 选优；`eval_harness_v5` 两层 bootstrap | **`ctr_rm_v5_final.yaml`（定稿）**、`ctr_rm_v5_{both,img,plan}_formal.yaml`、`ctr_rm_v5_smoke.yaml` | `ckpt.pt`、`scores_{val,test,train}.npz`、`metrics.json`、`eval_v5.*`、`arms_summary.*` |
| `train_ctr_rm_v4.py` | v4（B0/B1/B2 复现 I0/I1/P0 + B1long/B1list + 可选 B1attr） | 83d 窗口 `labels_v2` + `20261205` 严格切分（可选 173d `attr`） | B0/B1/B1long：pairwise BCE；B1list：`L_list + bt_coef·L_bt` | 固定步数无早停（取末步）；`eval` 用 `camp-eq` + 两层 bootstrap | `ctr_rm_v4_83d.yaml` | `<group>/seed_<s/>/{ckpt.pt,scores.npz,curve_scores.npz,settings.json,done.json}` |
| `train_ctr_rm_v4_step3.py` | Step 3 融合架构 `C1`/`C2`/`C3`（`MHAPool`/`DCNv2`/交叉注意力） | 同 v4 83d 严格切分（无 `attr`） | pairwise BCE + `plan_drop=0.1` 随机丢弃 plan 训 `[MISSING]` | 固定 4k/8k 末步（无早停）；`eval` 对标冻结 B0/B1 | `ctr_rm_v4_step3.yaml` | 同 v4，外加对冻结 B0/B1 的 `delta` 报告 |
| `train_ctr_rm_v4_listwise.py` | 仅对比两臂：臂 A（B1 pairwise 对照）vs 臂 B（纯 Plackett-Luce） | 同 v4 83d 严格切分 | 臂 A：pairwise BCE；臂 B：纯 `L_list`（`bt_coef=0`，`plan_drop=0`） | 固定步数末步；`eval` 对两臂做配对 bootstrap 判据（PASS/SIGNAL/FAIL） | `ctr_rm_v4_listwise.yaml` | `arm_a/`、`arm_b/`、`report.md`、`eval.json` |
| `train_ctr_rm_v1_noattr.py` | 冻结基线 `I0` / `I1` / `P0`（`CTRRewardModelV1`） | 83d 窗口 `labels_v2` + 自带 `split` 子命令 | `ctr20` pairwise BCE + `isq` 采样权重 | 固定步数无早停（末步）；`eval` 用 `camp-eq`（`ctr_rm_v2_eval`） | `ctr_rm_v1_noattr_83d.yaml` | `<model>_s<seed>/{ckpt.pt,scores.npz,settings.json,done.json}` |
| `train_ctr_rm_v2.py` | v2（`CTRRewardModelV1` I0/S0/S1 + `ctr20`/`bt`/`pt` 标签） | `labels_v2` + CLIP/统计缓存 | `ctr20`/`bt` pairwise BCE 或 `pt` 二项 NLL，`cap`/`isq` 采样 | 固定步数/epoch 末步（无早停） | —（纯 CLI） | `settings.json`、`metrics.jsonl`、`best.pt`、`scores.npz`、`done.json` |
| `train_ctr_rm_v3.py` | v3 / v3.1（`CTRRewardModelV3` + OCR 分支 + tie/garble 损失） | L14 + struct + 文本特征 + 生成 pair | pairwise BCE + tie / softplus garble | 固定 epoch 末步（无早停） | —（纯 CLI） | `settings.json`、`metrics.jsonl`、`best.pt`、`scores.npz`、`all_unit_scores.npy`、`gen_scores.json`、`done.json` |
| `train_ctr_rm_v3_2.py` | v3.2（v3 + 锚定蒸馏 + 有界 garble margin + area belt） | v3.1 特征 + `sigma0.json` + 锚定模型 | 真实 pair BCE + 蒸馏 + 分层 garble/area | 固定 epoch 末步；`--sigma0-only` 只算分母 | —（纯 CLI） | 同 v3，外加 `margins.json` |
| `train_plan_rm_cv.py` | plan-only CV（S0/S1/S2/S3） | `plan_emb_E0_en`、CLIP/Qwen token 缓存、struct | within-ad pairwise BCE | 内部验证按 `camp_eq` 选模 | —（纯 CLI） | `settings.json`、`metrics.jsonl`、`best.pt`、`scores.npz`、`done.json` |
| `train_encoders.py` | 文本编码器构建冒烟（`build_encoder`） | — | — | 打印维度与范数 | — | — |
| `train_ctr_rm_v1.py` | `CTRRewardModelV1`（支持 `vision_arch`/`fusion`/`adapter`/`use_ocr`） | `tmp/cache/data/`（`pairs.csv` + CLIP/统计/OCR 缓存） | `pairwise` BCE 或同 campaign `listwise` softmax | 默认无早停（写末步 `ckpt.pt`）；`--internal-val-frac>0` 时按 `--select-metric` 存 `best.pt` | `ctr_rm_v1_arnold.yaml` | `settings.json`、`metrics.jsonl`、`ckpt.pt`（及可选 `best.pt`） |

## 设备约束（owner 硬规则：训练入口禁止 CPU 兜底）

- `train_ctr_rm_v5.py` / `train_ctr_rm_v5_img.py` / `train_ctr_rm_v1_noattr.py` / `train_ctr_rm_v2.py` / `train_ctr_rm_v3_2.py` 的 `--device` 默认都是 `cuda`；
- `--device auto` 无 CUDA 直接报错（不再静默返回 cpu）；`--device cuda*` 不可用也报错；
- `--device cpu` 必须同时给 `--allow-cpu`，且会打印 `[WARN] 使用 CPU 训练`；CPU 只允许单测与 ≤20 步合成 smoke，
  200 步等价验证必须在 GPU 调试机上跑；
- 批跑脚本（`../script/train_ctr_rm_v5_formal.sh`、`run_batch_with_recovery.sh`）显式传 `--device cuda`；
  `run_batch_with_recovery.sh` 在命令模板没写 `--device` 时兜底补 `--device cuda`；
- 未覆盖：`train_ctr_rm_v1.py` / `train_ctr_rm_v3.py` 没有 `--device` 参数，内部仍按「有 CUDA 用 CUDA，否则 CPU」
  选设备（历史 CPU 特征准备脚本依赖），后续若要彻底禁止需单独改造那两条入口。

## v4 三个入口的核心区别

1. `train_ctr_rm_v4.py`：83d 主实验 runner，覆盖 Step 1（B0/B1/B2 口径对齐）、Step 2（B1long/B1list）与归因消融（B1attr）。
2. `train_ctr_rm_v4_step3.py`：在 83d 固定 pairwise 口径下验证 `C1`/`C2`/`C3` 融合结构与 `plan_drop=0.1` 的 `[MISSING]_plan` 鲁棒性。
3. `train_ctr_rm_v4_listwise.py`：单因素消融 runner，隔离验证「纯 Plackett-Luce（`bt_coef=0`、`plan_drop=0`）」相对 B1 的净增益。

## `train_ctr_rm_v5.py` 子命令说明

- `prepare`：离线将 plan 与 OCR 文本 tokenize 成 `qwen3vl_tokens.npz`。
- `struct`：打印三臂 × 文本路径的参数量与结构表（不实例化大模型、不读 Qwen 权重）。
- `train`：按 `inputs` 顺序训练一个或多个输入臂，产出 `arms_summary.{md,json}` 与各自 `eval_v5` 报告。
- `score`：从已有 `ckpt.pt` 恢复来源并校验指纹，重新打分与运行 `eval_harness_v5`。

## `--config` 与断点续训约定

1. 所有 6 个入口均支持 `--config <yaml>`（只允许 `dataset`/`model`/`train`/`eval`/`out`/`parallel` 6 个 section），命令行显式传入的参数优先级高于 YAML。
2. 指定 `--config` 启动 `train` 时，会在输出目录生成 `config_resolved.yaml` 记录最终生效配置。
3. v5 / v4 / v1-noattr 均以 `done.json` 标记 seed 完成状态：已有合法 `done.json` 时自动跳过（v5 需显式加 `--redo` 才重训）。

## 断点续训（`--resume` / `--state-every`）

arnold 调试 pod 会被平台回收（SM 滚动 2h 均值 <35% 或 ~5h 硬上限），**任务必须在 pod 死后能原地续上**。v5 主线 `train_ctr_rm_v5.py` 与图像入口 `train_ctr_rm_v5_img.py` 的 `train` 子命令支持：

```bash
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 --config code/reward/ctr/config/ctr_rm_v5_both_formal.yaml train \
    --resume auto                 # seed 目录有 trainer_state.pt 就续，没有就从头开始并打印原因
    --state-every 200             # 每 200 步写一次；默认 0 = 跟 --eval-every 一致
```

- `--resume auto`：**推荐所有会被回收的任务都用它**。以 seed 输出目录为单位判断：`<out>/<arm>/seed_<s>/trainer_state.pt` 存在就续到 `global_step`，不存在打印「不存在」后从头开始；
- `--resume <path>`：显式指定状态文件，任何格式/指纹问题直接抛 `ResumeMismatch`（不会静默重跑）；
- `--resume ""`（默认）：完全保持旧行为——从头训练、日志 `"w"` 覆盖，与历史 200 步 replay 逐位一致；
- `--redo`：v5 忽略 `done.json` 重训，同时忽略 `--resume auto` 的已有状态文件（避免拿旧权重污染新实验）。

状态文件内容、指纹字段、日志回滚规则见 `../trainer/README.md` 的「断点续训：`trainer_state.pt`」一节。要点：

1. `trainer_state.pt` 每 `--state-every` 步**原子写**（`.tmp` + `os.replace`），被杀时不会写出半个文件；跑满 `--steps` 后入口会自动删除该文件（`clean_state=True`，完成标记看 `done.json`），只有中断的 run 才留着续训状态；
2. 恢复的是 model + optimizer + `global_step` + best tracker + lr 基准 + 全局 RNG + `PairStream` 的 rng/置换/游标，所以续训与不中断**逐位一致**（单测 `tests/test_v5_resume.py` 断言 200 步权重逐位相等）；
3. `train_log.jsonl` / `val_log.jsonl` 只丢弃 `global_step` 之后的未提交尾巴，已提交历史保留并追加，step 连续无重复；
4. 指纹不一致（总步数 / batch / lr / warmup / seed / 模型结构 / 训练 pair 数变化）时：`auto` 打印理由后从头开始，显式路径抛 `ResumeMismatch`。

注意：**状态文件与日志必须在共享盘**（`tmp/output/...`），pod 本地盘会被回收清空，本地盘的 `trainer_state.pt` 续不了。

## 批量自动恢复：`run_batch_with_recovery.sh`

`run_batch_with_recovery.sh` 在 devbox 上守着跑一整批 run：pod 掉线/被回收 → 自动重新 `mlx worker launch` 申请 arnold 4×H100 → 等 ready → 用 `--resume auto` 拉起同一个 run。

runs 文件（`|` 分隔，`#` 注释，命令模板里 `{out}` = out_dir、`{resume}` = `--resume auto`，done 写 `-` 表示 `<out>/done.json`）：

```
# run_id|out_dir|done_json|command
both_s42|tmp/output/20261212_ctr_v5/both_s42|tmp/output/20261212_ctr_v5/both_s42/seed_42/done.json|.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 --config code/reward/ctr/config/ctr_rm_v5_both_formal.yaml train --seeds 42 --out {out} --device cuda {resume}
img_s42|tmp/output/20261212_ctr_v5/img_s42|tmp/output/20261212_ctr_v5/img_s42/dual_s42/seed42/done.json|.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5_img --config code/reward/ctr/config/ctr_rm_v5_img_formal.yaml --name dual_s42 --seeds 42 --out {out} --device cuda {resume}
```

> `train_ctr_rm_v5_img.py` 的实际目录是 `<out>/<tag>/seed<k>/`（`tag` 默认 `img_<vision_mode>_d05_<enc>`），用 `--name` 固定 tag 最省事；done 路径必须写对，否则脚本会以为 run 没完成而反复拉起。

```bash
# 先干跑看解析出的命令
bash code/reward/ctr/train/run_batch_with_recovery.sh --runs runs.txt --dry-run
# 正式守批（可 setsid nohup 挂后台）
bash code/reward/ctr/train/run_batch_with_recovery.sh --runs runs.txt
# 查状态（哪些 run done / pending、pod id、attempts）
bash code/reward/ctr/train/run_batch_with_recovery.sh --runs runs.txt --status
```

行为与超时（都可用参数覆盖）：

| 项 | 默认 | 说明 |
|---|---|---|
| `--pod-wait` | 1800s | 重建 pod 后等 `nvidia-smi` 就绪的上限，超时算该 run 一次失败 attempt |
| `--run-timeout` | 21600s | 单 run 单次 attempt 上限（arnold 硬上限约 5h，超时后重拉） |
| `--max-relaunch` | 10 | 整批最多重建 pod 次数，超过则剩余 run 标记 failed |
| `--max-attempts` | 3 | 单 run 最多 attempts，超过标记 failed 并继续下一个 run（最终退出码 2） |
| `--poll` | 30s | 轮询间隔 |
| `--no-relaunch` | 关 | 只监控现有 pod，不自动申请新 pod |

- 状态落在 `--state-dir`（默认 `tmp/output/_runtime_logs/ctr_recovery`）：`state.env`（worker id / relaunches / 每 run attempts+status）、`logs/<run>.<attempt>.log`（训练 stdout/stderr）、`exit/<run>.code`（远端退出码）、`relaunch.log`、`recovery.log`；
- 重建命令用 `CTR_RECOVERY_LAUNCH_CMD` 覆盖，默认即 `shared_context` 里验证过的 arnold 队列/规格；
- 存活判断只看 `mlx worker login <id> -- nvidia-smi` 的**输出内容**（`mlx worker login` 常态返回 143/255，退出码不可信）；
- 已有 `done.json` 的 run 直接跳过；远端脚本、exit code 都写在共享盘，所以脚本自己被杀后重跑也能接着守。

## 依赖路径

- 数据与特征：`tmp/benchmark/20261001_20261030_feed/`、`tmp/benchmark/20260809_20261129_feed/`
- 训练配置：`code/reward/ctr/config/*.yaml`
- 训练产物：`tmp/output/<run_name>/`（`ckpt.pt`、`metrics.jsonl`、`done.json`、`config_resolved.yaml`）

## 运行示例

```bash
# v5 正式配置训练（CLI 参数可覆盖 YAML）
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 --config code/reward/ctr/config/ctr_rm_v5_both_formal.yaml train

# v4 83d 训练与评测
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v4 --config code/reward/ctr/config/ctr_rm_v4_83d.yaml train
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v4 eval --out tmp/output/ctr_v4_83d --B 2000

# v1 冒烟训练
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v1 --run-name smoke --limit-pairs 60 --epochs 2 --eval-every 5

# 查看任意入口的全部合法参数
.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5 train --help
```

## 注意事项

- **v5 定稿配置是 `../config/ctr_rm_v5_final.yaml`（2026-12-14）**：三个融合开关全关（`modality_dropout: 0.0` /
  `plan_xattn: false` / `gate: false`）、`text: A+B`、`ocr: "off"`、`text_encoder: clip`、`seeds [42,43,44]`、
  `steps 9200`，其余超参与 `ctr_rm_v5_both_formal.yaml` 逐键相同。定稿结构与常量由
  `../tests/test_v5_final_freeze.py` 看守（可训参数 4,566,628、fused 768 = 128+256+128+128+128）。
  CLI 上 `--text-encoder` 默认就是 `clip`；`siglip384` 只作历史对照（3-seed 全负，
  `shared_context/code_dev/20261214_122945_sigtext_unify.md`）。
- 不要在 devbox 上直接启动长耗时正式训练（正式作业提交脚本见 `../script/`）。
- 修改 `train_ctr_rm_v5.py`、`ctr_rm_v5.py`、`dataset_v5.py` 或评估模块会改变 `code_md5`，从而触发断点续训校验重跑。
