# `code/reward/relevance/script/`

存放 Arnold/MLX 训练集群入口脚本与作业配置文件。

## 文件职责
- `train_relevance_rm_finetune.sh`：LoRA vs full + loss 权重 grid 训练入口。
- `train_relevance_rm_fusion.sh`：多图融合策略（max/mean/mlp/attn）对比训练入口。
- `train_relevance_rm_hard.sh`：in-batch hard negative 消融训练入口。
- `train_relevance_rm_scale.sh`：数据规模（25%/50%/100%）缩放实验入口。
- `configs/mlx_relevance_*.yaml`：对应的 MLX/Arnold 1×GPU 作业提交配置（训练超参在 `../config/`）。

## 运行方式
```bash
mlx job submitv2 --path code/reward/relevance/script/configs/mlx_relevance_ft_1g.yaml
```

## 依赖路径
- 仓库根：`/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent`
- GPU 心跳脚本：`code/reward/ctr/script/launch_gpu_heartbeat.sh`
- HF 缓存：`/mnt/bn/genai-global-apply-ml/zhijie/hf_cache`
