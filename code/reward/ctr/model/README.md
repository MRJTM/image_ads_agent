# `ctr_rm_v5_img` 视觉分支说明（定案版）

本目录的 `ctr_rm_v5_img.py` 只替换 v5 reward model 的**视觉分支**，其余分支（id / title / plan / OCR /
token / MLP 头）与 `ctr_rm_v5.py` 完全一致。训练入口 `train/train_ctr_rm_v5_img.py`，数据入口
`data/dataset_v5_img.py`，定案配置 `ctr_rm_v5_img_siglip_dual.yaml`。

## 定案结构

**`dual`（`VisionDual`）= SigLIP-so400m-384 pooled 序列 + 无位置编码双路读出（cover/rest）+ 张数通道，不带 patch。**

- 底座：SigLIP pooled `feature/20261211_img_siglip384/vision_pooled.npz`（键=aweme，值 `(n,1152)` fp16，
  未 L2 归一化；与 `vision_emb_siglip384.npz` 是同一 inode 的硬链接）。
- 输入：`vision (B,8,1152)`、`vision_mask (B,8)` bool、`n_img (B,1)` float32（归一化图数）。
- 输出：`(B,256)` float32；整行无图（该 unit 没有图）时输出可学习 `empty`，前向/反向都保持有限值。
- 计算：`in_drop` → `Linear(1152→256)`（rank-128 瓶颈）→ `LayerNorm` → 1 层 4 头 pre-LN 自注意力（无 FFN，
  `DropPath(0.1)` 残差，相对位置偏置 `rel_bias`）→ 读出 `[h_cover ; h_rest ; h_cover−h_rest]` +
  `cnt_emb(n_img)`(16) → `Linear(784→256)` → `LayerNorm`。**不加**展示位/封面角色嵌入。
- 视觉参数：SigLIP-1152 **647,117**；CLIP-768 663,501；Qwen3-VL-2048 761,805。
- `v1_nopos` 是实验期旧名，`build_vision` 里与 `dual` 映射到**同一个模块**（state_dict / 初始化 / 前向逐位一致），
  旧 ckpt 仍可直接加载。

## 各视觉版本对照

「视觉参数」是实际训练时 `metrics.json` 里 `vision.params` 的实测值（除标注外均为 CLIP-L/14-768、img 臂）；
「val inter」是 val 选模 best step 的 inter-AUC（多 seed 时给 mean±std 或 seed42 单值，括号内注明）。

| mode | 动机 / 假设 | 输入 → 输出 | 视觉参数 | 结论 |
|---|---|---|---:|---|
| **`dual`（定案）** | SigLIP pooled 已包含强语义，序列建模只需「封面 vs 内页」+ 张数；位置编码对图集是噪声 | `(B,8,1152)+(B,8)+(B,1)` → `(B,256)` | **647,117** | **采纳**：img 臂 3-seed val .6978±.0044 / test .6242±.0023；both 臂 3-seed val .6803±.0067 / test .6275±.0036（比 CLIP both 池化基线 0.6389/0.6015 +4.14pp / +2.60pp） |
| `pool` | 与父类 `CTRRewardModelV5` 视觉分支逐位一致（`SeqBranch` + masked attention pool），只换 encoder 的对照 | `(B,8,1152)+(B,8)` → `(B,256)` | 443,137（CLIP 295,681） | 对照基线：CLIP 3-seed val .6335；SigLIP 3-seed .6391；both 臂基线 .6389 / .6015 |
| `pool_cnt` | 只加张数通道（不加自注意力 / 位置编码），隔离「图数信息」的贡献 | 同上 + `cnt_emb` | 366,225 | CLIP 3-seed val .6655（比 pool +3.2pp）：**张数通道是主要增益来源** |
| `pool_big` | 只加读出容量（2 层 MLP，CLIP 下总参数与 v1 差 ≤5%），证明增益不是「容量变大」 | `(B,8,768)+(B,8)` → `(B,256)` | 559,105 | .6263（≈ pool）：**容量解释不成立** |
| `v1` | 零新特征、顺序/首图感知：展示位 PE + 封面角色 + 1 层自注意力 + 双路读出 | 同 `dual` | 666,061 | 3-seed val .6857；相对 `pool_cnt` 的 +1.3pp 来自序列编码/双路读出 |
| `v1_nocnt` | 去掉张数通道，验证 v1 的增益是否需要图数 | 同上（无 `cnt_emb`） | 661,821 | .6779（比 v1 −0.6pp）：图数通道仍然有用 |
| `v1_nopos` | 去掉展示位/角色嵌入（保留相对位置偏置） | 同 `dual` | 663,501 | .6832（≈ v1）：**绝对位置编码无增益**，因此定案去掉 |
| `v1_flat` | 把双路读出换成「全部槽位池化」，验证 cover/rest 读出的必要性 | 同上（flat 读出） | 534,733 | .6435（−4pp）：**双路读出必要** |
| `v2` | 前 4 图 4×4 patch 用 2 个 query 池化 + 顺序编码（patch 是否带来 pooled 之外的信息） | `(B,8,d)+(B,8,16,d)` → `(B,256)` | 715,341 | SigLIP val .6803 / test .6213（s42）：全面差于 `v1_nopos`，否 |
| `v3` | owner 方案：72-token（前 4 图 global+16 patch）+ 5 query 零初始化门控 cross-attention | 同上 + `title`/`plan` | 755,178 | 2-seed val .6817±.0067 / test .6306±.0011；test 与 patchcat 打平、val 更低；结构重，否 |
| `patchcat` | 最便宜 patch 对照：每图 `[L2(pooled) ; LN(mean 16 patch)]` → `Linear(2d→d)` → pool | `(B,8,d)+(B,8,16,d)` → `(B,256)` | 3,103,105 | 3-seed val .6673±.0036（比现役 −3.05pp，3/3 复现）/ test 1v1 .5884±.0050（+0.47pp，不显著）；否 |
| `patchcat_p8` | patchcat 但块均值覆盖全部 8 张图（消掉「5–8 图无 patch」的不对称） | 同 patchcat（`--patch-nimg 8`） | 3,103,105 | test 1v1 .5958 / multi .6947 最高，但 val diff_nimg .844→.710：patch 通道在吃图数通道的容量；单 seed 且方向不稳，否 |

补充：

- `v2` 的 `--patch-nimg 8`（`v2_p8`）参数与 `v2` 完全相同（715,341），val +0.49pp / test +0.42pp，
  差值在 seed 噪声内，不改变「patch 不成立」的结论。
- encoder 对照（img 臂，`v1_nopos` 结构）：SigLIP-1152 val .7000（3-seed .6978）、Qwen3-VL-2048 .6822、
  CLIP-L/14 .6832；`pool` 结构下 SigLIP .6386 / Qwen .6290 / CLIP .6335。**SigLIP-so400m-384 定案**。
- encoder 单独贡献（both 臂、结构固定为 `pool`）：SigLIP 2-seed val .6433 / test .6170，对 CLIP 池化基线
  （.6389 / .6015）+0.44pp / +1.55pp；其余 both 臂增益来自序列 + 双路读出 + 张数通道。
- 判读口径：test 内容档（1v1 / multi_same）为主，val inter 为护栏；3-seed 阈值 ≥ +0.5pp 且需超过 seed 方差。

## 训练配置与默认值

- 定案 yaml：`ctr_rm_v5_img_siglip_dual.yaml`（encoder=siglip384、vision_mode=dual、inputs=both、
  vision 特征指向 `.../feature/20261211_img_siglip384/vision_pooled.npz`、9200 步等）。
  `--config` 里的键只作为 argparse 默认值，命令行仍可覆盖。
- 代码默认值（不写任何 flag 时）：`--encoder siglip384`、`--vision-mode dual`、`--inputs both`。
- 其他模式全部保留但标为 **experimental**（`pool` / `pool_cnt` / `pool_big` / `v1` / `v1_nocnt` /
  `v1_nopos` / `v1_flat` / `v2` / `v3` / `patchcat`），只用于对照与回归。

```bash
# 定案生产配置（yaml 给默认值，命令行覆盖 seed / gpu / out）
python3 code/reward/ctr/train/train_ctr_rm_v5_img.py \
    --config code/reward/ctr/model/ctr_rm_v5_img_siglip_dual.yaml \
    --seeds 42 --device cuda --gpu 0 --out tmp/code_dev/20261211_imgfeat/runs/dual_s42
```

## 单测

`python3 code/reward/ctr/tests/test_v5_img.py`（+ `tests/run_v5_tests.py` 汇总全量）覆盖：20 步 smoke、
`pool` 与父类逐位对照、`dual` 与 `v1_nopos` 逐位对照、全 mask 行无 NaN、参数上限、默认路径存在性、
定案 yaml 与 CLI 默认值。

## 冻结版本与最优 checkpoint（2026-12-12）

本轮探索的定稿版本是 **`ctr_v5_vision_dual_siglip384`**，即本目录 `dual` 结构 + SigLIP-so400m-384 pooled
特征，both（生产）臂。不写任何结构 flag、直接跑 `train_ctr_rm_v5_img.py` 得到的就是它。

| 项 | 值 |
|---|---|
| 冻结包 | `tmp/output/20261212_ctr_v5_vision_best/`（ckpt + metrics + settings + 三个 scores + MANIFEST） |
| checkpoint | `ckpt.pt`，seed 42，step **7800/9200**（该 run 内按 val inter-AUC 选模） |
| sha256 | `d833368e0838f4679ea2ca7458f979f466eb6ed6c1ca2e06c371e2a034692d28` |
| val / test inter-AUC | 0.684191 / 0.627725 |
| 3-seed 期望 | val .6803±.0067 / test .6275±.0036 / test 1v1 .5862±.0058 / test multi_same .6745±.0032 |

选择规则：seed 42 为预设主 seed，step 7800 是它内部按 val 选出的最优点；**没有按 test 反向挑 seed**
（三 seed 的 test 是 .6277 / .6238 / .6310）。该 ckpt 可用 `load_ckpt_img()` 严格加载，
视觉分支输出 `(B,256)`、视觉参数 647,117、总可训参数 4,566,628。

完整记录（含被否方案与原因、分段判读口径）见
`shared_context/code_dev/20261212_131000_img_vision_frozen.md`。用这个包做对照时，
区间口径一律报 `1v1` / `multi_same` / `diff_nimg` 三段，不要只用全局 inter-AUC。

## v5 定稿结构（2026-12-14：三个融合开关全关 + 文本塔锁 CLIP）

定稿配置 `../config/ctr_rm_v5_final.yaml`，结构常量由 `../tests/test_v5_final_freeze.py` 硬编码看守：

- 可训参数 **4,566,628**（id_emb 2,347,924 / tok_emb 0），`fused_dim` **768** =
  struct_proj 128 + vision 256 + title 128 + plan_sent 128 + plan_tok 128（开 OCR 才 +256）；
- 文本三路宽度仍是 CLIP：plan_sent 512、title 768，**没有** OCR 分支（`ocr: "off"`）；
- 视觉分支 = `siglip384` + `dual`（见上文），token 输入宽 4096 → 128。

三个融合开关的 n=2 消融（`both` 臂，相对「全关」的 val/test inter-AUC 均值差）：

| 开关 | n=2 相对全关 | 判定 |
|---|---|---|
| `modality_dropout`（模态 dropout） | −0.81pp | 否 |
| `plan_xattn`（plan→视觉 cross-attn） | −0.19pp | 否 |
| `gate`（分支可学标量门） | +0.03pp | 否（噪声内） |
| 三者全开 | −1.23pp | 否 |

**文本塔也锁定 CLIP**：`--text-encoder siglip384`（三路统一 1152 维、与视觉同空间）3-seed test 全部为负
（all −0.62 ~ −1.34pp、1v1 −0.95 ~ −1.67pp），因此不统一。证据
`shared_context/code_dev/20261214_122945_sigtext_unify.md`；三个融合开关的证据
`shared_context/code_dev/20261213_062700_both_fusion_struct.md`。
---

# 主线 `ctr_rm_v5` 视觉分支（2026-12-12：合入图像侧定案）

上一节是 img 侧独立模块（`train_ctr_rm_v5_img.py` + `ctr_rm_v5_img.py`）的实验记录。**本次改动把它的定案结论
（SigLIP-so400m-384 pooled 1152 维 + `dual` 读出）搬进主线 v5**（`ctr_rm_v5.py` + `dataset_v5.py` +
`train_ctr_rm_v5.py`），主线的默认视觉分支从此就是定案版本；旧 CLIP + pool 基线仍可一条命令逐位回退。

## 1. 结构与数据流

```
V5Data（img / both 臂）
  vision       (B,8,1152) fp16→fp32   feature/20261211_img_siglip384/vision_pooled.npz
  vision_mask  (B,8)      bool        槽位是否真有图
  n_img        (B,1)      float32     n_slot / 8
        │
        ├─► struct_proj：「id 向量拼接 [+ n_img]」→ Linear(→128) → ReLU      （cfg.use_num = 有视觉分支）
        └─► vision 分支（cfg.vision_mode）
              dual：VisionDual（与 img 侧 `build_vision("dual")` 是同一个类，懒导入）
                    in_drop → Linear(1152→256, rank-128 瓶颈) → LN
                    → 1 层 4 头 pre-LN 自注意力（无 FFN，rel_bias 15×4，DropPath 0.1）
                    → 读出 [h_cover ; h_rest ; h_cover−h_rest] ⊕ cnt_emb(n_img)(16)
                    → Linear(784→256) → LN → 全 mask 行换成可学习 empty
                    → (B,256)
              pool：SeqBranch（改动前的实现，masked attention pool + empty），输入不吃 n_img
```

- 视觉宽度由 encoder 推导：`VISION_DIMS = {clipL14: 768, siglip384: 1152}`；`V5Config.vision_dim` 的默认值
  是哨兵 `0`（= 按 encoder 推导），no hardcoded 768。合成 / 自定义特征可用 `--vision-encoder auto` 跟随
  `--vision-npz` 的实际宽度（不做 768/1152 校验）。
- 正则：`vision_dropout=0.05` / `attn_dropout=0.10` / `drop_path=0.10` **只被 dual 读**；pool 分支不引用这三个
  字段，因此回退时模型构造的语句与 RNG 消耗和改动前完全一致。

## 2. 参数量（真实 id 词表，20261208 split）

| 臂 | encoder / mode | 视觉分支 | 可训合计 | fused |
|---|---|---:|---:|---:|
| both | clipL14 / pool（**改动前**） | 295,681 | 4,215,192 | 768 |
| both | siglip384 / dual（**新默认**） | 647,117 | 4,566,628 | 768 |
| both | clipL14 / dual | 663,501 | 4,583,012 | 768 |
| img | clipL14 / pool（改动前） | 295,681 | 2,903,190 | 512 |
| img | siglip384 / dual（新默认） | 647,117 | 3,254,626 | 512 |
| plan | 任意（plan 臂无视觉分支） | 0 | 3,722,647 | 384 |

`both + siglip384 + dual` 的 4,566,628 与 img 侧冻结包完全一致（上一节「冻结版本」一节），说明两条路径建的
是同一个模型。`structure_table` / `--cmd struct` 在 dual 下会打出 `VisionDual(1层自注意力+cover/rest双读出+cnt_emb)`。

## 3. 与 img 侧 `dual` 的关系

- **同一个实现**：主线 `CTRRewardModelV5` 在 `vision_mode=dual` 时懒导入
  `code/reward/ctr/model/ctr_rm_v5_img.py` 的 `VisionDual`（参数、初始化、前向、`empty` 语义逐位一致）。
- **两套开关不混用**：img 侧 `ImgV5Config.vision_mode` 仍表示消融变体（`v1` / `v2` / `v3` / `patchcat` / …），
  主线 `V5Config.vision_mode` 只有 `pool` / `dual`。`CTRRewardModelV5Img` 给父类传
  `replace(cfg, vision_mode="pool")` 建 legacy 分支，再自己用 `build_vision(cfg, vision_mode)` 建变体并接管
  `score_units`；父类碰到 `pool`/`dual` 以外的取值也按旧 `SeqBranch` 处理（只可能来自 img 侧枚举，主线的
  非法取值在 `V5Data` / CLI 就被拦住）。
- **数据侧**：`ImgV5Data` 走自己的 `img_paths`（CLIP 先装、再 `_swap_pooled`），父类 `V5Data` 的
  `vision_encoder` 开关对它不生效（内部固定传 `auto` + `pool`）。两边的 `self.vision_mode` / `self.reg`
  不是同一个属性：父类用 `vision_readout` / `vision_reg`，不会再覆盖子类的这两个字段。

## 4. `n_img` 被喂了两处（有意为之，不是 bug）

`img` / `both` 臂里归一化图数 `n_img = n_slot / max_n` 同时进入：

1. `struct_proj` 的标量通道（`cfg.use_num = cfg.use_vision`，改动前就有）；
2. `dual` 分支内部的 `cnt_emb(n_img)`（`VisionDual` 自己 `round(n_img*max_n)` 恢复图数，16 维嵌入）。

分母 **不再硬编码 8**：数据侧 `--max-n` 会写进 ckpt/config（`V5Config.vision_max_n`，`V5Data.config()` 写
`int(self.max_n)`），模型端 `VisionDual / VisionV1 / VisionPoolCnt / VisionV2` 统一经 `_vision_max_n(cfg)` 读取，
两端必须一致；旧 ckpt 没有该字段 → 回退 8（默认路径逐位不变），取值超出槽位数 `1..8` 直接报错而不是静默按 8 算。

两处都是图像侧定案结构的一部分（img 侧 `v1_nocnt` 消融显示去掉 `cnt_emb` 会掉 ~0.6pp，struct_proj 那一路
是旧基线的一部分、回退时必须保留）。**不要把这两处合并**：合并会同时改变 pool 回退的输入维度和 dual 的容量。
单测 `test_n_img_feeds_dual_and_struct_proj` 固定了这一事实。

## 5. 归一化：两侧都不做，靠特征本身的单位范数

- `V5Data` / `_load_features` **不做任何 L2 归一化**（也没有做过的历史行为），`vision` 张量原样喂给分支。
- 实测两侧特征在抽取时已归一到单位范数（`vision_pooled.npz` 1052 行抽样：norm = 1.00000 ± 0.00025；
  `vision_emb_l14.npz` 1121 行：1.00001 ± 0.00025）。上一节写的「未 L2 归一化」指的是**落盘后训练代码不再二次
  归一化**，不是指原始 embedding 未归一。
- 归一化状态随 ckpt 一起落盘：`data.stats.vision.l2_norm`（`norm_mean/norm_std/n`，抽样 100k 行），
  换特征/换 encoder 时先看这一项，不要依赖「两边碰巧都是单位范数」。

## 6. 默认值与回退

| 项 | 改动前 | 改动后（默认） |
|---|---|---|
| `V5Config.vision_dim` | 768（写死） | `0` = 由 encoder 推导（768 / 1152） |
| `--vision-encoder` | （不存在，行为 = clipL14） | `siglip384`（`clipL14` / `auto` 可选） |
| `--vision-mode` | （不存在，行为 = pool） | `dual`（`pool` 可选） |
| 默认视觉 npz | `feature/20261205_image_embedding_clip-L14/vision_emb_l14.npz` | `feature/20261211_img_siglip384/vision_pooled.npz` |
| `vision_dropout` / `attn_dropout` / `drop_path` | （不存在） | 0.05 / 0.10 / 0.10（只对 dual 生效） |

```bash
# 新默认（= 图像侧定案）：SigLIP-1152 + dual
python3 code/reward/ctr/train/train_ctr_rm_v5.py \
    --config code/reward/ctr/model/ctr_rm_v5_siglip_dual.yaml \
    train --inputs both --device cuda --out tmp/output/<run>

# 逐位回退到改动前的 v5（CLIP-768 + pool）：state_dict 键名/数值、初始化、前向全部与改动前一致
python3 code/reward/ctr/train/train_ctr_rm_v5.py \
    train --inputs both --vision-encoder clipL14 --vision-mode pool ...
```

- **旧 ckpt 可直接加载**：`V5Config.from_dict` 遇到没有 `vision_encoder` 的 config 时按宽度反推
  （768 → clipL14，1152 → siglip384，其它 → auto），没有 `vision_mode` 时一律按 `pool` 复原，
  `load_ckpt` 走严格加载不会缺键/多键。
- 只允许一条命令改一个维度：`--inputs plan` 与本次改动无关（plan 臂没有视觉分支），单测与 200 步回放都对齐
  改动前。
- YAML：`ctr_rm_v5_siglip_dual.yaml`（与 img 侧 `ctr_rm_v5_img_siglip_dual.yaml` 分开；`--config` 必须写在
  子命令**前面**，yaml 里的键只作 argparse 默认值，命令行仍可覆盖）。

## 7. img 侧构造的 RNG 影响（P1-3，已实测）

`CTRRewardModelV5Img` 给父类传 `replace(cfg, vision_mode="pool")`。有人担心这会改变同 seed 下 img 侧
`dual` 的初始化 RNG 流。**实测结论：不会，逐位一致**。做法是把工作区按本次 Edit 反序撤销得到「改动前」
仓库，同一个 cfg（both + text B、16 维视觉头）分别 `torch.manual_seed(0)` 后构造，比 state_dict：

| 读出 | tensors | key 集合 | 数值差 |
|---|---:|---|---:|
| `dual`（= `v1_nopos`） | 656,623 | 39/39 相同 | **0** |
| `v1` | 659,183 | 41/41 相同 | **0** |
| `v2` | 680,591 | 55/55 相同 | **0** |
| `pool` | 192,547 | 26/26 相同 | **0** |

原因：改动前父类**恒建** `SeqBranch`（不读 `vision_mode`），子类随后用 `build_vision` 建变体；现在父类收到
`"pool"` 后建的仍是同一条 `SeqBranch` 语句、同位置、同 RNG 消耗，变体仍在父类之后构造。若不用 `replace`，
父类会在 `dual`/`v1_nopos` 下多建一份 `VisionDual`，那才会多耗 RNG（且参数建两遍）——`replace` 正是为了避免它。

因此 `ctr_rm_v5_img_siglip_dual.yaml` 重跑得到的是**与改动前相同的初始化**（冻结包用的 `v1_nopos` 别名更不受
影响，两者同一模块）。若历史数字对不上，差异只可能来自数据 / trainer / 超参，不是这里的构造顺序。
