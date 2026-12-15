# `code/reward/relevance/eval/`

存放 Relevance 模型的离线评估、消融汇总与可视化脚本。

## 文件职责
- `clip_baseline_eval.py`：零训练冻结 CLIP ViT-L/14 在 1,000 carousel 验证集上的 baseline 评测与阈值拟合。
- `bootstrap_compare.py`：对两次评测的 `predictions.csv` 做按 carousel 分层的 bootstrap 显著性对比。
- `summarize_finetune.py`：汇总微调实验各 run 的指标与图表。
- `summarize_fusion.py`：汇总多图融合（max/mean/mlp/attn）及 hard negative 消融实验结果。
- `make_doc_tables.py`：生成实验报告用的 Markdown 对比表格。
- `plot_finetune_results.py`：绘制微调与消融实验对比图。

## 运行方式
```bash
python3 -m code.reward.relevance.eval.clip_baseline_eval --limit 100
python3 -m code.reward.relevance.eval.summarize_fusion --runs-dir tmp/output/<run>/runs --control control
```

## 依赖数据/产物
- 验证集：`tmp/benchmark/20261001_20261030_feed/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_res.json`
- 视觉特征：`tmp/benchmark/20261001_20261030_feed/feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz`
