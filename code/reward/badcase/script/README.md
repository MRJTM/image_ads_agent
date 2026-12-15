# `code/reward/badcase/script/`

存放 Badcase Qwen 推理集群入口脚本、分片脚本、MLX/Arnold 作业配置与 case ID 列表。

## 文件职责
- `infer_badcase_qwen.sh` / `infer_badcase_8b27b.sh` / `infer_badcase_27b_full_2gpu.sh`：Arnold/MLX 推理主入口脚本。
- `infer_badcase_qwen_worker.sh` / `infer_badcase_27b_all.sh` / `infer_badcase_27b_flux2.sh` / `infer_badcase_27b_full_shard.sh` / `infer_badcase_8b_fill.sh`：单机/分片 worker 执行脚本。
- `infer_badcase_27b_restart.sh` / `infer_badcase_8b_restart.sh`：断点重启辅助脚本。
- `mlx_config_27b_full_2g*.yaml`、`configs/mlx_badcase_qwen_*.yaml`：MLX/Arnold 作业提交配置。
- `case_ids/qwen27b_case_ids.txt`：27B 子集评测的 carousel_id 列表。

## 运行方式
```bash
mlx job submitv2 --path code/reward/badcase/script/configs/mlx_badcase_qwen_smoke.yaml
```

## 依赖路径
- 仓库根：`/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent`
- GPU 心跳脚本：`code/reward/ctr/script/launch_gpu_heartbeat.sh`
- 环境：`/mnt/bn/genai-global-apply-ml/zhijie/envs/unifiedreward/bin/python`
