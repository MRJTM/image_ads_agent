# `code/data_process/script/`

数据处理相关 MLX 作业配置与入口说明。

## 文件列表

| 文件 | 用途 |
|---|---|
| `mlx_qwen_query_gen.yaml` | 8×H100 Arnold 作业配置（`qwen38_query_gen_8g`） |

> 注：数据处理流水线编排脚本 `run_pipeline.sh` 与 `sparksql.sh` 位于 `code/data_process/data/feed_pull/`；`mlx_qwen_query_gen.yaml` 中引用的旧入口 `data_process/entry_qwen_query_gen.sh` 为历史残留（仓库中无此文件）。

## 常用入口命令

```bash
mlx job submitv2 -f code/data_process/script/mlx_qwen_query_gen.yaml
bash code/data_process/data/feed_pull/run_pipeline.sh tmp/benchmark/<YYYYMMDD_YYYYMMDD>_feed 20261101 20261101
```
