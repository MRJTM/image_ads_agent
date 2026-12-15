# `code/reward/tests/`

存放跨 area 的顶层单元测试（当前覆盖 `code/reward/score_carousel.py` 的 facade 契约、per-image badcase 解析与批量回填逻辑）。

## 文件职责
- `test_score_carousel_parse.py`：纯 CPU 冒烟测试（使用 fake backend，不加载 Qwen/CLIP 权重）。

## 运行方式
```bash
python3 -m unittest discover -s code/tests -t . -v
```
