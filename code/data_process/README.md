# `code/data_process/`

Benchmark 数据拉取、清洗、落地页解析与 query 生成模块（本 area 无训练代码）。

## 目录结构

| 目录 | 放什么 |
|---|---|
| `data/` | 数据拉取与处理脚本（carousel JSON 构建、落地页解析、query 生成、图片 URL 获取与备份），以及 `data/feed_pull/`（Hive 拉取、pair 构造、标签与折划分） |
| `script/` | MLX 作业配置（`mlx_qwen_query_gen.yaml`）与入口说明 |

## 常用入口

```bash
# 从仓库根目录运行
bash code/data_process/data/feed_pull/run_pipeline.sh tmp/benchmark/<YYYYMMDD_YYYYMMDD>_feed 20261101 20261101
python3 -m code.data_process.data.build_carousel_json --help
python3 -m code.data_process.data.gen_carousel_queries --help
```

## 依赖数据路径

- 输入/输出数据根目录：`tmp/benchmark/<YYYYMMDD_YYYYMMDD>_feed/`（如 `20261001_20261030_feed/`）
- Hive/Spark 日志：`tmp/benchmark/code/logs/feed_pull/`
- TLS 证书（`doas` 鉴权用）：`tmp/certs/ca-bundle-dac.crt`
