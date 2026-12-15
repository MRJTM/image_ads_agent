# `code/image_gen/script/`

图像生成推理入口脚本、GPU staging/保活工具及 MLX 作业配置。

## Shell 入口与工具脚本

| 脚本 | 职责（来自脚本头部注释） |
|---|---|
| `infer_imagegen.sh` | arnold/merlin 图像生成推理主入口（支持 `MODELS=...`、`LIMIT=...` 环境变量覆盖） |
| `infer_flux2_stage.sh` | 2×H100 FLUX.2 [dev] 正式推理入口（先并行 stage 权重到本机 NVMe 再推理） |
| `diag_imagegen.sh` | 诊断 arnold 镜像内的 Python / torch / diffusers / transformers 环境 |
| `diag_imagegen_lib.sh` | 输出库与驱动诊断日志到 `tmp/output/*_lib_diag/lib_diag.log` |
| `infer_flux2_fix2.sh` | 重跑参考图尺寸小于 64px 的两个 FLUX.2 case（index 36 与 75） |
| `diag_imagegen_worker.sh` | 1×H100 workspace worker 调试运行脚本（2 个 case） |
| `infer_imagegen_worker_all.sh` | 1×H100 workspace worker 全量开源模型对比运行脚本（支持断点续跑） |
| `prep_build_venv.sh` | 构建干净的 image-gen venv 并替换 `<repo>/.venv` |
| `prep_build_venv_local.sh` | 在节点本地 NVMe 构建 image-gen venv 并打包 |
| `prep_stage_ckpt_parallel.sh` | 通用 16 路并行 checkpoint 拷贝工具（ByteNAS FUSE → 本机 NVMe） |
| `prep_stage_dir_parallel.sh` | 通用目录树并行拷贝工具（ByteNAS FUSE → 本机 NVMe） |
| `prep_stage_flux2.sh` | 将 106GB FLUX.2-dev 权重幂等并行 stage 到本机 NVMe |
| `prep_stage_venv_parallel.sh` | 按 site-packages 粒度并行 stage python venv 到本机 NVMe |
| `launch_keep_gpu_busy.sh` | 保持 GPU SM 利用率高于平台回收阈值（35%）的保活脚本 |

## MLX 作业配置

- `mlx_config.yaml` 及 `mlx_config_*.yaml`（共 73 份）：历史及现行 `mlx job submitv2` 提交配置，包含 `flux2`、`flux3`、`qwen`、`diag`、`probe` 等；其中部分历史实验配置（`mlx_config_agent_*`、`mlx_config_grpo_*`、`mlx_config_q*`）原存于 `code/image_gen/` 根目录，按规范统一收口至此目录。

## 常用入口命令

```bash
# 在仓库根目录执行
MODELS="qwen-image-2.1" LIMIT=2 bash code/image_gen/script/infer_imagegen.sh
bash code/image_gen/script/infer_flux2_stage.sh
mlx job submitv2 -f code/image_gen/script/mlx_config.yaml
```
