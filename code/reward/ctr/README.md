# CTR Reward Model（code/reward/ctr）

对应飞书文档《图文广告生成 Agent》7.1 的训练方案：**冻结编码器 + 四路融合 + within-ad pairwise 排序**。
分数只用于同一广告内多套图集的相对排序，**不是 pCTR**，不用于出价。

## 目录

```
prepare_data.py   数据准备：aweme_id -> 图片 URL -> 本地图 -> CLIP 特征（四步可断点续跑）
dataset.py        pairs CSV + 预计算特征 -> within-ad 偏好对（过滤/切分/结构化特征）
model.py          AttentionPool + 四路融合 MLP（640-256-64）
train.py          训练入口：pairwise BCE + L2，写 outputs/<日期_时间戳_任务名>/{settings.json,metrics.jsonl,ckpt.pt}
infer.py          推理：单条打分 / 一对打分（输出 P(A 优于 B)）
prepare_ocr_gpu.py 图内文字 OCR：逐图抽取（保留轮播顺序）+ 每图统计 + CLIP 文本向量
（缓存与日志在仓库根 tmp/ 下：tmp/cache/data、tmp/logs；实验产物在 outputs/，实验页读取 outputs）
```

## 数据与特征（全部来自 CSV 列）

- 视觉：`aweme_a/aweme_b` -> `image_urls`（经 item.info + lego）-> 冻结 CLIP 逐图编码 -> attention pooling 256
- 文本：`title_a/b`、`query_a/b`（feed 空 query 用 `[FEED]` 缺省 token）-> 冻结 CLIP 文本塔 -> 各 128
- 结构化：l1–l4、country、language、optimize_goal、inventory_type、ad_type、is_smb、n_img、age(=date − creative_create_date) -> embedding 128
- 标签：同一 campaign 下两套图集的整集 CTR 相对序；`show ≥ 50`、`ΔCTR ≥ 20%` 才成对

## 运行

```bash
# 1) 数据准备（可重复执行，已完成的会跳过）
python3 code/reward/ctr/prepare_data.py --workers 24

# 2) 冒烟训练
python3 code/reward/ctr/train.py --run-name smoke --limit-pairs 60 --epochs 2 --eval-every 5

# 3) 正式训练
python3 code/reward/ctr/train.py --run-name full_v1 --epochs 8 --batch 256 --eval-every 100

# 4) 推理
python3 code/reward/ctr/infer.py --run full_v1 --pair-csv-row 24
python3 code/reward/ctr/infer.py --run full_v1 --aweme <aweme_id> --title "..." --l1 Commerce --country GB
```

实验页：`http://<host>:9001/experiments`（设置、loss / lr / AUC 曲线，10 秒自动刷新）。

## 设计取舍

| 决定 | 原因 |
|---|---|
| pairwise 排序而非回归 CTR | 数据里 campaign 之间 CTR 标准差 13.8pp、内部仅 4.1pp，绝对回归会被广告级差异主导；线上用法是组内重排，只需要相对序 |
| 冻结编码器、只训融合层 | 本机无 GPU；特征离线批算后，训练只需秒级/epoch，且避免小数据过拟合 |
| CLIP ViT-B/32 代替 SigLIP | 环境 transformers 4.31 无 SiglipModel；B/32 在 CPU 上快 4 倍，接口可通过 `CTR_CLIP_MODEL` 替换 |
| 不做位置 IPS | CSV 没有坑位字段，改用 inventory_type 作特征 + 同版位配对弱化 |
| 时间切分 | `split_date=20261027`，训练两侧日期都早于该日、验证两侧都不早于该日（严格口径），防时间泄漏 |
