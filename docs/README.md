# docs

项目文档目录。方案与每日实验记录以飞书文档为准，本目录存放仓库内的文档与最终版图。

## 主文档

- 方案与实验记录（飞书）：<https://my.feishu.cn/docx/QkB8dC3Dco783wxyRznciBgXnHh>
- 目录规范：`../PRD.md`
- 训练/评估产物索引：`../tmp/output/overview.md`

## 图（docs/assets）

| 文件 | 内容 |
|---|---|
| `ctr_rm_architecture_v4.png` | CTR reward model 训练方案总览（数据处理 → 模型输入 → 输出 → 损失与评估） |
| `ctr_rm_best_arch.png` | 当前最优 CTR RM 结构（CLIP-L/14 + 图集 Transformer + pairwise loss） |
| `ctr_auc_full_v1.png` | 过拟合证据：train 与 holdout AUC 随步数的分叉 |
| `bigdata_same_val.png` | 扩充前后在同一非严格 holdout 上的数据量效应 |
| `bigdata_strict_val.png` | 严格 holdout（4,871 对）上的数据量效应与 95% CI |
| `rel_rm_arch_v7.png` | 相关性 reward model 架构（query × 生成图集） |
| `audit_rm_arch_v7.png` | 过审/保真 reward model 架构（生成图集 × URL 原始物料） |

草稿、image-gen 中间产物与生成脚本在 `../tmp/doc_draft/`，不随仓库保留。
