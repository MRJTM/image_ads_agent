# `code/agent/tests`

本目录包含原 `code/rl/tests/` 的 20 个 `unittest` 测试文件，全部已迁移为绝对包导入（`from code.agent...`）。

## 运行命令

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python -m unittest discover -s code/agent/tests -t . -v
```
