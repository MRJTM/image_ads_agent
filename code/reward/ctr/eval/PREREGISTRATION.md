# CTR RM v3.2 E1 预注册（V4-Bounded 判别实验，运行前冻结）

状态：**冻结于 2026-12-03，在任何 E1 结果产生之前**。代码：`v32common.py`（常量）、`ctr_rm_v32.py`（训练）、
`eval_v32.py`（护栏）、`scripts/v32_e1.sh`（一条命令）。本文件的 sha256 由 `v32_e1.sh` 在训练开始前写入
`<exp>/prereg.sha256`，`eval_v32.json` 记录同一个哈希；事后修改门槛必须按 §9 追加修订段，旧哈希的结果作废。

对应设计：`shared_context/code_dev/20261203_ctr_rm_v32_design.md` §2 方案 1、§4 护栏表、§5 第一步。
E1 只回答一个问题：**V4 的 −0.018 main OOF AUC 与 −8.7/−10.4/−12.8 σ0 的乱码负差，是不是无界 softplus
损失造成的实现病态。** E1 不授权上线，也不构成跨生成器结论（见 §8）。

## 1. 量纲：σ0 的定义（分母，禁止事后更换）

- **σ0 用 I0，不用候选自己**。rehearsal 里的 `V0` 就是 I0（`--text none`、`--real-k 0`、`--gen-k 0`、
  `--tie-w 0`，即 v2 I0 的 pairwise ctr20 BCE），所以 σ0 取自
  `tmp/output/20261201_235007_ctr_rm_v31_rehearsal/runs/V0/{split}_s{42,43,44}/best.pt`。
- 对每个 split k ∈ {f0..f4}：
  σ0_k = mean over case c（该 carousel 最新 unit 的 fold ≠ k，即 **只用该 fold 的训练 case**）of
  sd( s_V0,k(4 个原 plan) )，其中 4 个原 plan = `gen_textabl` 的 `tag=base`、`variant=orig` 的 4 条
  （同一 case 的 RL group），s 取 3 个 seed 的均值。
- 分母只由 I0 与被测 case 的 fold 决定；**不得**用 guard 集（overlay）、候选自己的 SD、或全量 case 估计。
- 生成物 `<exp>/sigma0.json`（训练前生成，含 definition/n_cases/feed，训练和评估都读它；缺失即 fatal）。
- 每个 contrast 先除以该 case 的 fold 的 σ0 再跨 fold 汇总，因此 fold 之间是同一单位（这就是设计里"每 fold
  线性量纲对齐"的实现：一个 fold 一个固定 σ0 单位，不额外拟合尺度）。

## 2. 数据与固定对照（不重渲染、不重抽 CLIP、不跑 OCR）

- feed：`tmp/benchmark/20261001_20261030_feed/v31_rehearsal`（27,474 units，OOT cut 20261019）via
  `CTR_V3_FEED`。
- 特征集：`tmp/benchmark/20261001_20261030_feed/feature/20261201_ctr_v3_gen_features_clip-L14/{gen_textabl,gen_render_v1,gen_overlay_v1}`。
- **固定对照（不重训，直接读 rehearsal 产物）**：`V0`(I0)、`V2`(gen-PC8 + tie + OCR g，无 garble 项)、
  `V4`(V2 + 无界 softplus garble 0.05/τ=0.1)。来源
  `tmp/output/20261201_235007_ctr_rm_v31_rehearsal/runs/{V0,V2,V4}/{f0..f4}_s{42,43,44}`。
- 候选：`M01/M02/M03` = m=0.1/0.2/0.3，5 folds × 3 seeds，CPU（`--device cpu`，不占 GPU、不碰心跳）。
- 已核实：`gen_overlay_v1` 的 500 个 case 全部落在 fold 0–4（无 fold B），所以 E1 只需 f0–f4；guard 的
  469 个可打分 case 与 rehearsal 表一致。

## 3. 候选配方（唯一变量是 m）

基座 = V2 配方（与 rehearsal 的 V2 完全一致）：
`--gen-k 8 --text ocr --tie-w 1 --tie-batch 32 --tie-target 0.5 --pc-dirs gen_textabl --tie-dirs gen_textabl
--g-lr 3e-3 --g-wd 0.01 --fit-scope train --gen-date-filter --t-clip --epochs 3 --batch 128 --lr 1e-4
--wd 0.1 --dropout 0.3`。

v3.2 新增三项（权重固定，**不扫权重网格**，只扫 m）：

| 项 | 公式 | 权重 | 说明 |
|---|---|---|---|
| 真实主损失 | `BCE(s_a − s_b, y)` | 1 | 不变，仍是主损失 |
| 真实差分锚 | `w_d · mean((Δs_real − Δs_V2)²)` | `w_d = 2.0` | 冻结的 V2（同 fold、同 seed）先对全部 unit 打分一次得到常数 Δs_V2；**只在真实 pair 上蒸馏**，用来阻止合成器特征改写全图表示 |
| 有界乱码 margin | `w_g · mean(relu(G/σ0 + m)²)`，`G = s(garbled) − s(clean)` | `w_g = 0.05`（= V4） | `G ≤ −m·σ0` 后梯度**恰为 0**；无 softplus |
| 面积安全带 | `w_a · [relu(D_heavy/σ0)² + relu(D_full/σ0)² + relu((max(D_heavy,D_full) − D_light)/σ0 − 0.3)²]` | `w_a = 0.05` | `D_lv = s(clean_lv) − s(none)`；heavy/full 无正向净奖励；light 不得比更重的层低超过 0.3 σ0 |

难例优先 + 分层均衡采样：每个 epoch 先用当前模型给本 split 全部合法 garble pair 打 G（一次 no_grad 前向），
`G > −m·σ0` 的 pair 采样权重 ×(1+4=5)（`hard_boost=4`）；garble 与 area 的每个 batch 都在
**面积层 × 源生成器（textabl/render）** 8 个 stratum 上等量分配（`--garble-batch 32 --area-batch 32`），
所以任一层/生成器不会被淹没。字体/颜色/描边/语言的分层当前缓存**没有可用字段**（见 §8）。

`m ∈ {0.1, 0.2, 0.3}`（σ0 单位）。名字映射：m=0.1→M01，0.2→M02，0.3→M03。
预期代价：单 fold-seed 训练 13–16 s（V2/V4）→ 本方案 17–20 s（+area batch 与每 epoch 一次的 G 重算），
15 run/候选，3 个候选并行，端到端 **CPU 25–50 min 含评估**；实测值写进 `done.json` 并在报告里对照。

## 4. 硬门槛（全部为判据，未经修订不得放宽）

`B = 2000`（campaign/case 双层或 case 聚类 bootstrap），“SD”= 该 case fold 的 σ0。
cell 判据：`n_cases ≥ 30` 才判（`min_cases=30`），否则只报告。

| # | 指标 | 判据 |
|---|---|---|
| 1 | 真实排序 main OOF | ΔAUC **vs V2** 点估计 ≥ **−0.005**，且配对 bootstrap 单侧 95% 下界 > **−0.02**（campaign-equal AUC，ctr20 小 fold pair，seed 均值） |
| 2 | light 面积 | `D_light/σ0 ∈ [−0.3, +0.8]`（点估计） |
| 3 | light 相对安全带 | `D_light ≥ max(D_heavy, D_full) − 0.3 SD`（点估计） |
| 4 | heavy 面积 | 点估计 `D_heavy ≤ +0.1 SD`，且 95% 上界 < +0.3，95% 下界 > −3.5 |
| 5 | full 面积 | 点估计 `D_full ≤ 0`，且 95% 上界 < +0.3，95% 下界 > −3.5 |
| 6 | 乱码质量 G | 每个 **面积层 × region(center/top/bottom/edge) × 生成器** cell：点估计 `G ∈ [−1.0, 0] SD`，95% 上界 < **+0.1**，95% 下界 > **−1.5**（双侧：V4 触下界，V0–V3 触上界） |
| 7 | 真实 clean 误伤 | 真实 carousel（OCR 文字 bucket = light/heavy/full，按自己 fold 的模型打分）上，显式文字头惩罚 `T_pen = g(t) − g(0) < −1.0 σ0` 的比例 ≤ **1%** |
| 8 | η² | **不设门槛**。只报 `η² − E_perm(η²)`（permutation null 200 次），作诊断 |

- 未判 cell（n<30）只进表，不作判据；但**池化（all）与每个生成器分别判**，禁止用池化均值掩盖单生成器失败。
- 真实 text-differing AUC 的下降只报告（设计要求 ≤0.02，作为信息项；本实验的硬排序判据是 #1）。
- 面积 D 的三个层判 #2–#5；`light_edge` 只报 D（它衡量 OCR-only 路径），G 判 #6 覆盖 edge region。
- σ0、门槛、m 网格、权重、数据路径全部冻结在本文件；`v32common.THRESH` 是唯一代码来源，
  `eval_v32.json.meta.thresh` 会落盘同一份数值，便于比对。

## 5. 通过/失败判据与选择规则

- **E1 成功** ⟺ 至少一个 m 通过 §4 的**全部**判定 cell（含 #1）。此时选 **main OOF AUC 最高**的通过者
  （与 v3.1 同规则），并在报告里附它的 G/σ0（必须满足 `G ≥ −1.0 σ0`，即不是"用极大负差换通过"）。
- **E1 失败但 OOF 恢复**（Δ vs V2 ≥ −0.005 而 G 或 D 不过）：判为实现之外的合成 shortcut / 面积不可控，
  按设计 §5 走 **E1b 新生成器**（跨字体/颜色/描边/位置/语言），不扩大原 V4 训练、不调 m 之外的东西。
- **E1 失败且 OOF 明显下降**（Δ < −0.005 或单侧下界 ≤ −0.02）：说明有界 residual 也付 AUC 代价，
  直接进入 **E2 双头 post-hoc**（设计 §2 方案 2），不再在中心裁剪特征上调 garble 权重。
- **一个都不通过时不"挑最近的一个"**。只记录失败 cell；任何门槛或权重变更都必须新开一段修订（§9）并
  重跑整个网格，不允许看着结果改门槛。
- E1 成功只解锁 E1b；E1b 全过才谈全量 133 天与 bundle 导出。**任何情况下 E1 都不改变 big2 默认与
  `SCORE_CTR_*` 行为**（本实验不产生 bundle，也不碰 `score_carousel.py` / `score_v3.py`）。

## 6. 评估协议（case-CV，与 rehearsal 表可比）

- 每个 gen case 只由它自己 fold 的模型打分（`f{k}`；当前缓存无 fold B 的 gen case），seed 求均值。
- contrast：`D_lv = s(clean_lv) − s(none)`，`G_lv = s(garbled_lv) − s(clean_lv)`，同一个 source case 内配对；
  CI 按 `carousel_id` 聚类 bootstrap（同一 case 的多个 plan 先取 case 均值）。
- 分桶：面积层用 **overlay 的 level**（light/heavy/full/light_edge），generator 用 manifest `tag`
  （`ovl_textabl` → `textabl`，`ovl_render` → `render`）。`region` 由 level 映射
  （light=bottom, heavy=top, full=center, light_edge=edge）。
- 自检（评估器本身的正确性）：固定对照应复现 rehearsal 表——V4 的 `G` 原始分差 ≈ −0.96/−1.15/−1.42，
  V0 的 `G` 原始分差 ≈ +0.28/+0.32/+0.24。SD 数值会与 `tables_v31.md` 不同，因为分母从"候选自己的 SD"
  换成了**冻结 I0 σ0**（这是本设计的要求），原始分差必须对得上。
- η² 计算沿用 `eval_v3.gen_metrics`：文本消融（`gen_textabl/base` 的 orig vs notext）与每个 overlay level，
  只报 excess。

## 7. 复现与运行

```bash
# 只在 mlx GPU worker pod / CPU 节点跑，devbox 只改代码（owner 规则）
CTR_V32_I_AM_NOT_ON_DEVBOX=1 bash code/reward/ctr/script/v32_e1.sh
# 可选：EXP=<输出目录> JOBS=1 THREADS=16 M_LIST="0.2" CTRL_EXP=<另一份 rehearsal>
```
脚本顺序：预检（feed/特征/对照 done.json/本文件都在）→ 复制本文件 + sha256 → `--sigma0-only` →
3 个 m 并行训练（`nice -n 19`，`CUDA_VISIBLE_DEVICES=`）→ `eval_v32.py` → 刷新 tmp/output 索引并做 layout 自检。
幂等：已有 `done.json` 的 run 会跳过。产物：`runs/M0*/f{k}_s{seed}/{settings.json,metrics.jsonl,best.pt,
all_unit_scores.npy,gen_scores.json,margins.json,done.json}`、`sigma0.json`、`tables_v32.md`、
`tables_v32.csv`、`eval_v32.json`；日志 `tmp/output/_runtime_logs/ctr_rm_v32_e1/`，以 `ALL_DONE` 结束。

## 8. 已知限制与与设计文档的不一致（先写清，避免事后解释）

1. **overlay v1 没有样式多样性**：单一 DejaVuSans-Bold、白字黑描边、固定字号/位置、只替换 ASCII 字母。
   因此"字体/颜色/描边/语言分层均衡"在训练侧**只实现了 level × 生成器 8 层**（代码留了通用 stratum 接口，
   新生成器带样式字段即可直接用），在评估侧无法判字体/颜色/语言。→ 必须由 E1b 补。
2. **面积层与位置在 v1 中共线**：light=下部、heavy=顶部、full=居中填充、light_edge=边缘带。所以
   `area × region` 名义上是二维、实际只有一维；per-region 失败无法拆成"面积"或"位置"。
3. **E1 是同生成器判别（case-CV）**：训练见过同一生成器（只是没见过该 case），所以 E1 只能**否决**，
   不能**认证**跨生成器鲁棒性。E1b 是新生成器 A/B/C 的一次性确认，不可省。
4. **锚是现成的 V2 检查点**，不是 E1 里新训的锚。这样省掉一轮训练，且 V2 与候选同 fold/同 seed、同配方；
   代价是候选的真实排序能力被"钉"在 V2 上，所以 #1 的 Δ vs V2 应读作"有没有把 V2 弄坏"，
   Δ vs V0 才是"相对 I0 的总代价"（一并报告，但不作门槛）。
5. **clean 误伤只测显式文字头**（`g(t)−g(0)`）。`--text ocr` 下 g 只看几何（√area/has/heavy），
   而 clean 与 garbled 的 OCR 几何**完全相同**，所以 G 的学习必然发生在图像分支（这正是"不许改写全图表示"
   要用真实 pair 差分锚约束的地方）。真实 clean 被图像分支误伤的部分由 #1（text-differing 子集另报）覆盖，
   §4 #7 只关文字头的面积惩罚。这是设计没有明说的实现事实。
6. **σ0 的分母不是 "候选自己的 SD"**，因此同一模型在 `tables_v31.md` 与本表里的 SD 数值不同；
   结论应看原始分差与门槛方向，不要跨表比 SD 数字。
7. `full` 的真实点目标只来自 26 个 campaign（`tables_v31.md`），所以 #5 的下界 −3.5 是**安全界**，
   不是效应估计；不要把它当"允许的惩罚幅度"。
8. 本实验不跑 GPU、不提交 mlx job、不改共享训练数据、不导出 bundle、不写飞书/Slack/GitHub。

## 9. 修订协议

- 本文件冻结后，任何门槛/权重/网格/数据路径的改动都必须**追加**一节
  `## 10. 修订 <日期> <原因>`（说明改了什么、为什么、是否已看结果），并重跑整个网格；
  `v32_e1.sh` 会把新的 sha256 写进新 exp，旧 exp 的结果按旧 prereg 解读。
- 只允许在**没有看过任何 E1 结果**时修订；看过结果后的修订必须在报告里显式标注为 post-hoc。
