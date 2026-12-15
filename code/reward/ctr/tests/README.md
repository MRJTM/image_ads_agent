# `code/reward/ctr/tests/` — CTR 单元测试

存放 CTR RM 各版本的合成数据单元测试与奇偶性测试。

## 文件清单

- `run_v5_tests.py`: `train_ctr_rm_v5` 55 项单测入口（合并运行 `test_v5_data` + `test_v5_model`，CPU 合成数据）
- `test_v5_data.py`: v5 数据加载、token 缓存、特征连线与切分单测
- `test_v5_model.py`: v5 模型结构、三臂 CLI 端到端训练与评测单测
- `test_v5_split.py`: `split_v5.py` 与 `eval_harness_v5.py` 指标/边界单测
- `v5_synth.py`: v5 单测合成数据生成器
- `test_attr.py`: 结构化属性编码与 v4 属性分支单测
- `test_ctr_rm_v4.py`: v4 83d 模型与训练单测
- `test_ctr_rm_listwise.py`: 83d listwise 排序损失与训练单测
- `test_ctr_rm_step3.py`: 83d step3 训练单测
- `test_eval_harness_v2.py`: `eval_harness_v2.py` 单测
- `test_gpu_parity.py`: v3 CPU/GPU 推理奇偶性校验
- `test_switch.py`: `score_carousel.py` 与 `code/agent` 后端切换冒烟测试

## 运行示例

```bash
# 运行 v5 55 项单测
.venv/bin/python code/reward/ctr/tests/run_v5_tests.py

# 运行 v5 切分单测
.venv/bin/python code/reward/ctr/tests/test_v5_split.py -v
```
