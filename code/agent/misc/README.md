# `code/agent/misc`

本目录存放无法归入 `data / model / trainer / inference / eval / script` 六个标准目录的可视化脚本与历史设计/运维文档：

- `build_viz.py`：离线生成 RL run 的 HTML 可视化报告（读取 `tmp/output/rl/*/*/samples.jsonl`），属于离线报告展示而非模型评估/训练逻辑，故归入 `misc/`。
- `ENV.md`：GRPO 双 venv 与 GPU 环境变量说明。
- `RUNBOOK.md`：GRPO 训练与多机排查手册。
- `DEBUG_METRICS.md`：`step_metrics.jsonl` 与 `cases.jsonl` 字段说明。

## 运行命令

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python code/agent/misc/build_viz.py --help
```
