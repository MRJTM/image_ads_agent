# `code/reward/ctr/script/` — 启动脚本、集群配置与监控

存放 Arnold / MLX 训练入口脚本、Worker 节点引导脚本、GPU 心跳保活及历史实验 YAML 配置。

## 文件清单

- `train_ctr_rm_v1_arnold.sh` / `train_ctr_rm_v1_ablation.sh` / `train_ctr_rm_v1_e2e8_*.sh` / `train_ctr_rm_v1_ocr.sh` / `train_ctr_rm_v1_plan_en.sh` / `train_ctr_rm_v1_ablate_inputs.sh`: v1/bigdata/特征消融/SigLIP 等训练启动脚本
- `train_ctr_rm_v5_formal.sh`: v5 正式三臂训练入口（通过 `--config code/reward/ctr/config/ctr_rm_v5_${ARM}_formal.yaml` 启动）
- `prep_ctr_data_e1.sh` / `prep_ctr_data_e1_e3.sh` / `prep_ctr_clip_features.sh`: 数据与 CLIP 特征准备脚本
- `launch_gpu_heartbeat.sh`: 启动 GPU 心跳保活进程
- `gpu_heartbeat.py`: GPU 心跳占位脚本（防止空闲卡被回收）
- `make_outputs_overview.py`: 生成 `tmp/output/` 实验产物总览文档
- `prep_ctr_worker_bootstrap.sh`: v3.1/v3.2 GPU worker 节点环境初始化（python3.11 / rapidocr / CLIP 快照）
- `launch_ctr_v3_1_on_worker.sh`: 从 devbox 调度 worker 执行 `bootstrap|hb|full|parity`
- `diag_ctr_gpu_parity_watch.sh`: 等待 GPU 空闲后执行 `test_gpu_parity.py`
- `train_ctr_rm_v3_1_full.sh`: v3.1 新窗口全流程（数据等待 -> 特征 -> 训练 -> 评测）
- `train_ctr_rm_v3_2_e1.sh`: v3.2 E1 CPU-only grid 训练与门禁评测入口
- `configs/*.yaml`: 历史 MLX/Arnold 作业提交配置文件（训练超参配置见 `../config/`）

## 运行示例

```bash
# v3.2 E1 实验（在 worker pod 上执行）
CTR_V32_I_AM_NOT_ON_DEVBOX=1 bash code/reward/ctr/script/train_ctr_rm_v3_2_e1.sh

# 刷新实验总览
.venv/bin/python code/reward/ctr/script/make_outputs_overview.py
```

## 依赖路径

- v5 训练配置：`code/reward/ctr/config/ctr_rm_v5_{img,plan,both}_formal.yaml`（历史提交归档：`tmp/submit/20261208_ctr_v5_formal/`）
- 运行日志：`tmp/output/_runtime_logs/`
