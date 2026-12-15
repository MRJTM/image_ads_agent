# `code/reward/ctr/tools/` — CTR v5 离线分析工具

全部 CPU-only、只读已有产物，不训练、不占 GPU。四个脚本的分工：

| 脚本 | 作用 | 典型耗时 |
|---|---|---|
| `seg_auc.py` | 从 `scores_*.npz` + `*_pairs.csv` 算 all / 1v1 / multi_same / diff_nimg 四段 AUC | 20–40s/split |
| `build_nimg_cache.py` | 由视觉特征 npz 生成 `unit -> n_img` 缓存（`nimg_units.npy`） | 10–20s |
| `length_confound.py` | T0-b 文本长度混杂：plan/OCR token 长度、有字图数当单特征的分段 AUC + Spearman | 1–2min |
| `audit_text_v5.py` | T0-a 现状审计 + T0-b 报告生成（覆盖/长度/路径 A/路径 C/分支表） | 5min（全量） |

## 1. `seg_auc.py`

**输入**：一个 run 目录（含 `scores_{split}.npz`，键 `unit`、`score`）+
切分目录（含 `{split}_pairs.csv`）+ `nimg_units.npy`。

**口径**（不要改，改了就不可比）：

- 样本集 `m = is_ctr20 & (pair_type == "inter")`；`d = score[ua] - score[ub]`，`y_ctr20=1` 表示 a 更好。
- `all` = 上述全集 AUC（**与训练脚本 `metrics.json` 的 `inter` AUC 逐位相同**，见下）。
- `1v1` = `na == 1 & nb == 1`；`multi_same` = `na > 1 & nb > 1 & na == nb`；`diff` = `na != nb`。
- `diff_resid` = 在 `diff` 子集上先减掉 `(na, nb)` 组的均值再算 AUC（去掉「图数档位」带来的整体偏移）。
- AUC 用平均秩（ties 记 0.5），与 `sklearn.roc_auc_score` 数值一致。

**用法**：

```bash
python3 code/reward/ctr/tools/seg_auc.py tmp/output/20261212_ctr_v5_vision_best --splits val test
# 单 split / 不切片 / 输出 JSON
python3 code/reward/ctr/tools/seg_auc.py <run 目录> --splits test --no-seg --json /tmp/seg.json
```

**数值不变量**（改代码后必须回归）：

| 基线 | `all` val | `all` test |
|---|---|---|
| `tmp/output/20261212_ctr_v5_vision_best` | `0.6841913372761644` | `0.6277249206921879` |

与同目录 `metrics.json` 的 `val.inter_auc` / `test.inter_auc` 必须完全相等（不是「约等于」）。
`diff_resid` 对同一基线为 val `0.740117` / test `0.651419`。

## 2. `build_nimg_cache.py`

**输入**：`base_data/labels_v2_units.csv` + `feature/<vision>/vision_pooled.npz`。

**口径**：`n_img` = 该 unit 的 aweme 在视觉 npz 里的**行数**（已按 `MAX_IMAGES=8` 截断），
不是 `image_urls` 的条数；视觉 npz 缺该 aweme 时回退 `--default 1`。
实现只读 zip 中央目录的 `file_size`（`n = (file_size - 128) / (dim * itemsize)`），
不逐个解压数组——FUSE 上 79k 次 `npz[key]` 会挂几十秒。

```bash
python3 code/reward/ctr/tools/build_nimg_cache.py \
    --out tmp/benchmark/20260809_20261129_feed/feature/20261211_img_siglip384/nimg_units.npy
# 与历史缓存逐位对比
python3 code/reward/ctr/tools/build_nimg_cache.py --out /tmp/n.npy --verify /tmp/nimg_units.npy
```

已回归：与 `/tmp/nimg_units.npy` **逐位相同**（105,307 unit，0 mismatch）；
n_img 分布 `0..8 = [0, 71448, 13137, 1536, 14014, 1827, 1635, 654, 1056]`。

## 3. `length_confound.py`

**问题**：文本长度本身能不能拿到内容档 AUC？（如果能，看板上的增益可能只是长度代理。）

**输入**：run 目录（基线分数）+ 切分目录 + units + `qwen3vl_tokens.npz`（plan/OCR token 长度）+
`ocr_features.jsonl`（有字图数）+ `plan_emb_E0_en.npz`（chunk 数）。

**输出**：每个 split 的 4 个单特征 × `1v1/multi_same/diff` AUC、`Rho(d,y)`、`Rho(|d|,y)`、
符号准确率、`unit_ctr_spearman`；test 还按 `|plan 长度差|` 三分档，报每档「基线 vs 纯长度」的 1v1/multi AUC。

```bash
python3 code/reward/ctr/tools/length_confound.py \
    --scores-dir tmp/output/20261212_ctr_v5_vision_best --splits val test \
    --json /tmp/lc.json --markdown /tmp/lc.md
```

## 4. `audit_text_v5.py`

**输入**：run 目录 + 切分 + units + token 缓存 + OCR 产物 + plan 特征目录。
**输出**：一份 markdown（`--markdown`）+ 机器可读 JSON（`--json`），包含：

1. 覆盖率（plan/OCR/title/plan chunk；aweme 级与 unit 级；OCR 无字图占比）；
2. 长度分布（plan token / OCR token / plan chunk / 有字图数）分位数 + 直方图；
3. split 泄漏面（unit 互斥但 aweme 重叠）；
4. 路径 A：冻结 Qwen token 表的命中 + train 词表对 val/test 的出现/独立 id 覆盖；
5. 路径 C：train-only 紧凑词表（min_freq=5）的 OOV 率；
6. 三个输入臂 × text/ocr 开关实际加载哪些分支（直接实例化 `V5Config`，不靠读代码猜）。

```bash
python3 code/reward/ctr/tools/audit_text_v5.py \
    --scores-dir tmp/output/20261212_ctr_v5_vision_best \
    --json /tmp/audit.json --markdown shared_context/code_dev/<ts>_img_text_audit.md
```

## 常见坑

- `REPO` 必须从 `tools/` 往上数 **4 层**（tools → ctr → reward → code → image_ads_agent）；少数脚本按 5 层会落到 `.../algo/tmp`。
- 390MB 的 `train_pairs.csv` 用 `csv.DictReader` 解析要几分钟；只需要 `ua/ub` 时按前几列切逗号。
- 别在 FUSE 上逐个 `npz[key]` 遍历 79k 个键；读整个文件进内存 + `zipfile`。
- `nimg_units.npy` 的 0 表示该 aweme 在视觉 npz 里一行都没有，不是「缺缓存」。