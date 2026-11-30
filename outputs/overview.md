# outputs 索引

每次训练/评估生成一个 `日期_时间戳_任务名` 子目录。
- 训练目录：`settings.json`（配置）、`metrics.jsonl`（逐步指标）、`best.pt`/`ckpt.pt`（模型）、`done.json`（结束状态）
- 评估目录（`*_eval_*`）：`results.txt` + `eval_settings.json`，不参与实验页展示
- 历史迁移：2026-11-05 按 PRD 重组目录，原 `reward/ctr/runs/*` 按 `settings.json` 的 `started_at` 重命名为当前目录名
- 历史迁移：2026-11-25 把 143 个散落在 outputs 根目录的日志/临时目录清到 `tmp/`（`tmp/outputs_reorg_*.json` 有完整 manifest），pairs 数据移到 `data/carousel_reward/20261001_20261030_feed/plan_pairs/`

> 注意：表中 `best val AUC` 是各次训练**各自验证集**上的最优值，验证集不同时不能横向比较。
> 可比口径（同一严格 holdout + campaign 聚类 bootstrap）见下方「评估记录」。

| 目录 | 启动时间 | 实验 | 目的 | 关键 setting（训练/验证对；编码器；结构） | best val AUC |
|---|---|---|---|---|---|
| `20261102_145327_full_v1` | 2026-11-02 14:53:27 | full_v1 | 基线模型：CLIP-B/32 + attention pooling | 17582/4402；B/32；pool | 0.5935 |
| `20261103_023516_ablate_vision` | 2026-11-03 02:35:16 | ablate_vision | 消融：视觉分支置零 | 17582/4402；B/32；pool；ablate=vision | 0.5432 |
| `20261103_023656_ablate_struct` | 2026-11-03 02:36:56 | ablate_struct | 消融：结构化特征置零 | 17582/4402；B/32；pool；ablate=struct | 0.5698 |
| `20261103_023818_ablate_text` | 2026-11-03 02:38:18 | ablate_text | 消融：title/query 分支置零 | 17582/4402；B/32；pool；ablate=text | 0.5847 |
| `20261103_055311_diag_time` | 2026-11-03 05:53:11 | diag_time | 切分诊断：按时间切分 | 17582/4402；B/32；pool | 0.5935 |
| `20261103_055449_diag_random` | 2026-11-03 05:54:49 | diag_random | 切分诊断：随机切分（上界参考） | 17528/4456；B/32；pool | 0.8153 |
| `20261103_055620_diag_campaign` | 2026-11-03 05:56:20 | diag_campaign | 切分诊断：按 campaign 分组切分 | 17664/4320；B/32；pool | 0.6151 |
| `20261103_060355_e3_image_stats` | 2026-11-03 06:03:55 | e3_image_stats | E3：低层图像统计特征（14 维） | 17582/4402；B/32；pool | 0.6014 |
| `20261103_061955_e1_clip_l14` | 2026-11-03 06:19:55 | e1_clip_l14 | E1：换 CLIP ViT-L/14 | 17582/4402；l14；pool | 0.6153 |
| `20261103_143526_e2_text_layout` | 2026-11-03 14:35:26 | e2_text_layout | E2-lite：图内文字区域布局统计（10 维） | 17582/4402；B/32；pool | 0.5841 |
| `20261103_143728_e4_pool_pos` | 2026-11-03 14:37:28 | e4_pool_pos | E4：位置嵌入 + 首图单独头 | 17582/4402；B/32；pool_pos | 0.6075 |
| `20261103_143904_e5_transformer` | 2026-11-03 14:39:04 | e5_transformer | E5：图集内 2 层 self-attention | 17582/4402；B/32；transformer | 0.6100 |
| `20261103_144043_e6_adapter` | 2026-11-03 14:40:43 | e6_adapter | E6-lite：融合向量上的 bottleneck adapter | 17582/4402；B/32；pool；adapter | 0.5826 |
| `20261103_144213_e7_crossattn` | 2026-11-03 14:42:13 | e7_crossattn | E7：文本 query 对图像 token 的 cross-attention | 17582/4402；B/32；pool；crossattn | 0.5746 |
| `20261103_144353_e8_listwise` | 2026-11-03 14:43:53 | e8_listwise | E8：同 campaign 组内 listwise softmax | 17582/4402；B/32；pool；listwise | 0.5750 |
| `20261103_144622_combo_l14_stats` | 2026-11-03 14:46:22 | combo_l14_stats | 组合：CLIP-L/14 + 图像统计 + 文字布局 | 17582/4402；l14；pool | 0.5944 |
| `20261103_152736_e1_siglip_clean` | 2026-11-03 15:27:36 | e1_siglip_clean | E1：SigLIP-base | 17582/4402；siglip；pool | 0.5980 |
| `20261103_152936_e1_l14_clean` | 2026-11-03 15:29:36 | e1_l14_clean | E1：CLIP-L/14（清理后重跑） | 17582/4402；l14；pool | 0.6153 |
| `20261103_153149_combo_l14_transformer` | 2026-11-03 15:31:49 | combo_l14_transformer | 组合：CLIP-L/14 + 图集 Transformer（当时最优） | 17582/4402；l14；transformer | 0.6275 |
| `20261103_153342_combo_l14_pos` | 2026-11-03 15:33:42 | combo_l14_pos | 组合：CLIP-L/14 + 位置/首图头 | 17582/4402；l14；pool_pos | 0.6222 |
| `20261103_153518_combo_siglip_transformer` | 2026-11-03 15:35:18 | combo_siglip_transformer | 组合：SigLIP-base + Transformer | 17582/4402；siglip；transformer | 0.6151 |
| `20261104_022941_e1_siglip_large` | 2026-11-04 02:29:41 | e1_siglip_large | E1：SigLIP-large | 17582/4402；siglip_large；pool | 0.5761 |
| `20261104_023128_combo_siglip_large_transformer` | 2026-11-04 02:31:28 | combo_siglip_large_transformer | 组合：SigLIP-large + Transformer | 17582/4402；siglip_large；transformer | 0.6014 |
| `20261104_101508_big_v1_pool` | 2026-11-04 10:15:08 | big_v1_pool | 数据扩充 v1：all_v2 全量 + pooling | 64624/52719；l14；pool | 0.7381 |
| `20261104_102020_big_v1_transformer` | 2026-11-04 10:20:20 | big_v1_transformer | 数据扩充 v1：all_v2 全量 + Transformer | 64624/52719；l14；transformer | 0.7324 |
| `20261104_120012_big2_v1_pool` | 2026-11-04 12:00:12 | big2_v1_pool | 数据扩充 v2：重切分 + pooling | 81270/65483；l14；pool | 0.7393 |
| `20261104_120012_big3_v1_pool` | 2026-11-04 12:00:12 | big3_v1_pool | 数据扩充 v3：最终切分 + pooling | 110514/36239；l14；pool | 0.6302 |
| `20261104_120634_big2_v1_transformer` | 2026-11-04 12:06:34 | big2_v1_transformer | 数据扩充 v2：重切分 + Transformer | 81270/65483；l14；transformer | 0.7156 |
| `20261104_122135_big4_v1_pool` | 2026-11-04 12:21:35 | big4_v1_pool | 数据扩充 v4：离线特征 + pooling | 110514/36239；l14；pool | 0.6302 |
| `20261104_122446_big3_v1_transformer` | 2026-11-04 12:24:46 | big3_v1_transformer | 数据扩充 v3：最终切分 + Transformer | 110514/36239；l14；transformer | 0.6167 |
| `20261104_124530_big4_v1_transformer` | 2026-11-04 12:45:30 | big4_v1_transformer | 数据扩充 v4：离线特征 + Transformer | 110514/36239；l14；transformer | 0.6167 |
| `20261104_125259_big3_old_transformer` | 2026-11-04 12:52:59 | big3_old_transformer | 数据扩充 v3：旧数据同切分对照 + Transformer | 19485/2503；l14；transformer | 0.6411 |
| `20261104_131251_big4_old_transformer` | 2026-11-04 13:12:51 | big4_old_transformer | 数据扩充 v4：旧数据同切分对照 | 19485/2503；l14；transformer | 0.6411 |
| `20261104_134736_big5_v1_pool` | 2026-11-04 13:47:36 | big5_v1_pool | 数据扩充 v5：11.1 万训练对 + pooling | 110514/36239；l14；pool | 0.6302 |
| `20261104_141235_big5_v1_transformer` | 2026-11-04 14:12:35 | big5_v1_transformer | 数据扩充 v5：11.1 万训练对 + Transformer | 110514/36239；l14；transformer | 0.6167 |
| `20261104_144148_big5_old_transformer` | 2026-11-04 14:41:48 | big5_old_transformer | 数据扩充 v5：旧数据 1.9 万对照 | 19485/2503；l14；transformer | 0.6411 |
| `20261106_034714_big6_ocr_pool` | 2026-11-06 03:47:14 | big6_ocr_pool | E9：OCR 特征（按图片顺序）+ pooling | 110514/36239；l14；pool；ocr | 0.6319 |
| `20261106_042503_big6_ocr_nopos` | 2026-11-06 04:25:03 | big6_ocr_nopos | E9 消融：OCR 特征但不给位置信息 | 110514/36239；l14；pool；ocr | 0.6317 |
| `20261124_160021_plan_smoke` | 2026-11-24 16:00:21 | plan_smoke | — | 11/1；plan_emb；pool | -1.0000 |
| `20261125_021515_plan_ctr20_pool` | 2026-11-25 02:15:15 | plan_ctr20_pool | — | 81416/65524；plan_emb；pool | 0.7016 |
| `20261125_021522_plan_ctr10_pool` | 2026-11-25 02:15:22 | plan_ctr10_pool | — | 101456/87745；plan_emb；pool | — |
| `20261125_021526_plan_ctr20_pool` | 2026-11-25 02:15:26 | plan_ctr20_pool | — | 81416/65524；plan_emb；pool | 0.7178 |
| `20261125_022600_plan_ctr10_transformer_adapter` | 2026-11-25 02:26:00 | plan_ctr10_transformer_adapter | — | 101456/87745；plan_emb；transformer；adapter | — |
| `20261125_022600_plan_ctr20_ablate_struct` | 2026-11-25 02:26:00 | plan_ctr20_ablate_struct | — | 81416/65524；plan_emb；pool；ablate=struct | 0.7063 |
| `20261125_022601_plan_ctr10_pool` | 2026-11-25 02:26:01 | plan_ctr10_pool | — | 101456/87745；plan_emb；pool | 0.6925 |
| `20261125_022601_plan_ctr20_transformer` | 2026-11-25 02:26:01 | plan_ctr20_transformer | — | 81416/65524；plan_emb；transformer | 0.7591 |
| `20261125_022602_plan_ctr20_adapter` | 2026-11-25 02:26:02 | plan_ctr20_adapter | — | 81416/65524；plan_emb；pool；adapter | 0.7117 |
| `20261125_024736_plan_rm_distill` | 2026-11-25 02:47:36 | plan_rm_distill | — | 16624/10373；plan_emb；pool | 0.6186 |
| `20261125_025121_plan_ctr10_ta2` | 2026-11-25 02:51:21 | plan_ctr10_ta2 | — | 101456/87745；plan_emb；transformer；adapter | 0.7332 |

## 评估记录

| 目录 | 时间 | 内容 |
|---|---|---|
| `20261105_083503_eval_big5_v1_pool` | 2026-11-05 08:35:03 | big5_v1_pool                 AUC=0.5987  95%CI=[0.5721, 0.6261]  (n=4871, campaigns=518)<br>big5_v1_transformer          AUC=0.5735  95%CI=[0.5331, 0.5936]  (n=4871, campaigns=518)<br>big5_old_transformer         AUC=0.5557  95%CI=[0.4852, 0.6015]  (n=4871, campaigns=518)<br>ΔAUC(big5_v1_transformer - big5_v1_pool) = -0.0252  95%CI=[-0.0689, -0.0033]  P(Δ<=0)=0.985<br>ΔAUC(big5_old_transformer - big5_v1_pool) = -0.0430  95%CI=[-0.1089, +0.0094]  P(Δ<=0)=0.925 |
| `20261106_051029_eval_big5_v1_pool` | 2026-11-06 05:10:29 | big5_v1_pool                 AUC=0.5987  95%CI=[0.5726, 0.6281]  (n=4871, campaigns=518)<br>big6_ocr_pool                AUC=0.6019  95%CI=[0.5678, 0.6323]  (n=4871, campaigns=518)<br>big6_ocr_nopos               AUC=0.5881  95%CI=[0.5518, 0.6169]  (n=4871, campaigns=518)<br>ΔAUC(big6_ocr_pool - big5_v1_pool) = +0.0032  95%CI=[-0.0273, +0.0219]  P(Δ<=0)=0.433<br>ΔAUC(big6_ocr_nopos - big5_v1_pool) = -0.0106  95%CI=[-0.0429, +0.0110]  P(Δ<=0)=0.830 |
| `20261106_051320_eval_big6_ocr_nopos` | 2026-11-06 05:13:20 | big6_ocr_nopos               AUC=0.5881  95%CI=[0.5518, 0.6169]  (n=4871, campaigns=518)<br>big6_ocr_pool                AUC=0.6019  95%CI=[0.5678, 0.6323]  (n=4871, campaigns=518)<br>ΔAUC(big6_ocr_pool - big6_ocr_nopos) = +0.0138  95%CI=[-0.0071, +0.0333]  P(Δ<=0)=0.117 |

## 其他目录（推理/生成/诊断产物，无 settings.json）

| 目录 | 时间 | 文件数 | 说明 |
|---|---|---|---|
| `20261106_072411_relevance_clip_baseline` | 2026-11-06 07:24:11 | 6 | relevance 模型基线 |
| `20261109_071016_relevance_clip_scale` | 2026-11-09 07:10:16 | 11 | relevance 规模化训练 |
| `20261109_075605_relevance_clip_v12` | 2026-11-09 07:56:05 | 15 | relevance v12 |
| `20261110_024141_relevance_clip_fusion` | 2026-11-10 02:41:41 | 16 | relevance 特征融合 |
| `20261110_041953_relevance_clip_hard` | 2026-11-10 04:19:53 | 9 | relevance 难例挖掘 |
| `20261111_043325_imagegen_infer` | 2026-11-11 04:33:25 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_043708_imagegen_diag` | 2026-11-11 04:37:08 | 1 | 生图链路诊断 |
| `20261111_044320_imagegen_infer` | 2026-11-11 04:43:20 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_045035_imagegen_infer` | 2026-11-11 04:50:35 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_045139_imagegen_infer` | 2026-11-11 04:51:39 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_045559_imagegen_infer` | 2026-11-11 04:55:59 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_045725_imagegen_infer` | 2026-11-11 04:57:25 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_045829_imagegen_infer` | 2026-11-11 04:58:29 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_045937_imagegen_infer` | 2026-11-11 04:59:37 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_055402_imagegen_infer` | 2026-11-11 05:54:02 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_055943_imagegen_infer` | 2026-11-11 05:59:43 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_060611_imagegen_infer` | 2026-11-11 06:06:11 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_060701_imagegen_infer` | 2026-11-11 06:07:01 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_072328_imagegen_infer` | 2026-11-11 07:23:28 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_072434_imagegen_infer` | 2026-11-11 07:24:34 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_072451_imagegen_infer` | 2026-11-11 07:24:51 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_073112_imagegen_infer` | 2026-11-11 07:31:12 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_073553_imagegen_infer` | 2026-11-11 07:35:53 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_075423_imagegen_infer` | 2026-11-11 07:54:23 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_075515_lib_diag` | 2026-11-11 07:55:15 | 1 | 库/依赖诊断 |
| `20261111_154305_imagegen_infer` | 2026-11-11 15:43:05 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_155427_imagegen_infer` | 2026-11-11 15:54:27 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_161612_imagegen_infer` | 2026-11-11 16:16:12 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_162818_imagegen_infer` | 2026-11-11 16:28:18 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_170307_imagegen_infer` | 2026-11-11 17:03:07 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_211000_imagegen_infer` | 2026-11-11 21:10:00 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_211005_imagegen_infer` | 2026-11-11 21:10:05 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_211409_imagegen_infer` | 2026-11-11 21:14:09 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_214513_imagegen_infer` | 2026-11-11 21:45:13 | 1 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_214703_imagegen_infer` | 2026-11-11 21:47:03 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_215412_imagegen_infer` | 2026-11-11 21:54:12 | 1 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261111_222715_imagegen_infer` | 2026-11-11 22:27:15 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_001058_imagegen_infer` | 2026-11-12 00:10:58 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_001059_imagegen_infer` | 2026-11-12 00:10:59 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_001127_imagegen_infer` | 2026-11-12 00:11:27 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_001242_imagegen_infer` | 2026-11-12 00:12:42 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_020125_imagegen_infer` | 2026-11-12 02:01:25 | 1 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_022254_imagegen_infer` | 2026-11-12 02:22:54 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_022435_imagegen_infer` | 2026-11-12 02:24:35 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_022909_imagegen_infer` | 2026-11-12 02:29:09 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_023659_imagegen_infer` | 2026-11-12 02:36:59 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_024103_imagegen_infer` | 2026-11-12 02:41:03 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_024203_imagegen_infer` | 2026-11-12 02:42:03 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_024711_imagegen_infer` | 2026-11-12 02:47:11 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_024801_imagegen_infer` | 2026-11-12 02:48:01 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_031232_imagegen_infer` | 2026-11-12 03:12:32 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_031333_imagegen_infer` | 2026-11-12 03:13:33 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_032356_imagegen_infer` | 2026-11-12 03:23:56 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_034503_imagegen_infer` | 2026-11-12 03:45:03 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_042230_imagegen_infer` | 2026-11-12 04:22:30 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_081027_imagegen_infer` | 2026-11-12 08:10:27 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_114415_imagegen_infer` | 2026-11-12 11:44:15 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_121642_badcase_qwen` | 2026-11-12 12:16:42 | 4 | — |
| `20261112_121749_badcase_qwen` | 2026-11-12 12:17:49 | 4 | — |
| `20261112_121843_badcase_qwen` | 2026-11-12 12:18:43 | 4 | — |
| `20261112_131146_imagegen_infer` | 2026-11-12 13:11:46 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_131211_imagegen_infer` | 2026-11-12 13:12:11 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261112_134609_badcase_qwen` | 2026-11-12 13:46:09 | 4 | — |
| `20261113_033206_imagegen_infer` | 2026-11-13 03:32:06 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261113_035708_imagegen_infer` | 2026-11-13 03:57:08 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261113_035943_badcase_qwen` | 2026-11-13 03:59:43 | 4 | — |
| `20261113_041801_badcase_qwen` | 2026-11-13 04:18:01 | 3 | — |
| `20261113_041909_badcase_qwen` | 2026-11-13 04:19:09 | 3 | — |
| `20261113_044556_imagegen_infer` | 2026-11-13 04:45:56 | 3 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261113_045918_badcase_qwen` | 2026-11-13 04:59:18 | 3 | — |
| `20261113_051917_badcase_qwen` | 2026-11-13 05:19:17 | 3 | — |
| `20261113_075044_badcase_qwen` | 2026-11-13 07:50:44 | 3 | — |
| `20261114_102257_imagegen_infer` | 2026-11-14 10:22:57 | 1 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261114_110516_badcase_8b27b` | 2026-11-14 11:05:16 | 4 | — |
| `20261114_110517_badcase_qwen` | 2026-11-14 11:05:17 | 3 | — |
| `20261114_114216_imagegen_infer` | 2026-11-14 11:42:16 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261114_114336_imagegen_infer` | 2026-11-14 11:43:36 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261114_114718_imagegen_infer` | 2026-11-14 11:47:18 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261114_120536_badcase_qwen` | 2026-11-14 12:05:36 | 3 | — |
| `20261114_124725_imagegen_infer` | 2026-11-14 12:47:25 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261114_124853_imagegen_infer` | 2026-11-14 12:48:53 | 2 | 生图模型推理：单批 carousel → 生成图，用于人工/自动打分 |
| `20261114_130431_badcase_qwen` | 2026-11-14 13:04:31 | 4 | — |
| `20261114_133308_badcase_qwen` | 2026-11-14 13:33:08 | 3 | — |
| `20261124_170158_autoresearch` | 2026-11-24 17:01:58 | 19 | 自动研究实验族（r1/r2/r3 探索） |
| `20261124_170158_plan_rm_auto` | 2026-11-24 17:01:58 | 2 | plan-level CTR reward model 自动研究汇总（report.md） |
| `20261128_152111_plan_ctr_codereview` | 2026-11-28 15:21:11 | 1 | — |

## 目录规范（评审时按这个查）

1. `outputs/` 根目录只允许 `YYYYMMDD_HHMMSS_任务名/` 子目录 + `overview.md`；不放任何散文件。
2. 每个训练/评估/生成 run 一个目录，目录内放 `settings.json`（或 `eval_settings.json`）、`metrics.jsonl`、模型、`done.json`/`results.txt`、`run.log`。
3. 日志、心跳、探针、smoke json、orchestrator state 一律放 `tmp/`（`tmp/logs/`、`tmp/<任务名>/`），不进 `outputs/`。
4. 训练数据派生物（pairs csv/json、特征 npz）放 `data/<数据集>/`，例如 `data/carousel_reward/20261001_20261030_feed/plan_pairs/`。
5. RL 保留 `outputs/rl/<run>/` 二级结构（代码约定），但 `<run>` 名里必须带日期。
6. 新增 run 后要重跑本脚本刷新本文件；检查违规用 `python3 code/tools/check_outputs_layout.py`。

