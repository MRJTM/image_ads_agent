# `code/agent/inference`

本目录存放 Agent 规划、出图、打分胶水与 RL rollout 推理后端。

## 文件职责

- `planner.py`：广告规划器（API relay / 本地 Qwen3-VL），负责 prompt 构造、容错 JSON 抽取、校验与模板降级。
- `generate.py`：本地 `flux-3-klein` / `flux-2-dev` 与 API（`code.image_gen.inference.toapis_image`）出图封装。
- `score.py`：Agent 基线打分胶水，调用 `code.reward.score_carousel.score_case`。
- `rollout.py`：GRPO rollout 引擎（`FluxClient` 管理子进程出图 + `code.reward.score_carousel` 打分）。
- `flux_worker.py`：在独立子进程中加载 `KLEIN_PYLIBS`（transformers 5.x overlay）并通过 JSON-lines 协议响应 FLUX-3 出图请求。
- `vllm_backend.py`：vLLM 0.11.1 在线采样与 LoRA 热加载（`/v1/load_lora_adapter`）后端，启动脚本指向 `code/agent/script/launch_vllm_guarded.sh`。
- `eval_adapter.py`：基线模型与 LoRA adapter 的配对评测与统计检验。
- `gen_service.py`：进程内 FLUX 出图服务封装（单卡顺序出图、重试与统计）。
- `ctr_service.py`：带 CLIP 文本/图像特征 LRU 缓存的 `score_carousel` CTR 服务封装。

## 运行命令

```bash
cd /mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
.venv/bin/python -m code.agent.inference.planner --limit 3 --out /tmp/agent_plans
.venv/bin/python -m code.agent.inference.eval_adapter --help
```

## 依赖

- `KLEIN_PYLIBS`：`tmp/env/pylibs/imagegen_py311`（仅 `flux_worker.py` / `generate.py` 加载 FLUX-3-klein 时使用）
- `DEFAULT_VLLM_PY`：`/mnt/local/localcache00/venv_vllm2/bin/python`
