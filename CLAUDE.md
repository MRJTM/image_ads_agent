# image_ads_agent — 运行约定（给 Claude Code / 其他 agent 的最小上下文）

## 目录
- 项目根：`/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent`（= 本文件所在目录，下文 `$M`）
- 图像生成脚本：`code/image_gen/script/infer_imagegen.sh`（入口）、`code/image_gen/inference/run_local_models.py`（模型分发）
- badcase VLM 评审：`code/reward/badcase/`（`code/reward/badcase/script/infer_badcase_8b27b.sh` 双卡 8B+27B 入口）
- 模型权重：`$M/tmp/models` → `/mnt/bn/genai-global-apply-ml/zhijie/checkpoints/`（两级结构 `<org>/<model>`：FLUX.2-dev 在 `black-forest-labs/FLUX.2-dev`，Qwen3-VL-8B 在 `Qwen/Qwen3-VL-8B-Instruct`，claude 小模型如 `BAAI/bge-m3`、`openai/clip-vit-base-patch32`）；数据集：`$M/tmp/benchmark` → 共享盘 `carousel`
- 运行日志：跟 run 走，放 `$M/tmp/output/<run>/`（临时日志 `$M/tmp/output/_runtime_logs/`，随便写）；**结果**：`$M/tmp/output/<YYYYMMDD_HHMMSS>_任务名/`（目录规范见 `docs/CONVENTIONS.md`）

## GPU 访问方式
远端 GPU 不是 ssh 主机，而是 merlin worker：
```bash
mlx worker list                      # 看 worker id / podIP
mlx worker login <id> -- bash -lc '<cmd>'    # 远程执行；常态 exit 143/255 但远端照跑
mlx job get <job_id>                 # 看 arnold_trial_status（queued/staging/running/killed）
```
长任务必须 `setsid nohup ... > $M/tmp/output/_runtime_logs/<name>.log 2>&1 < /dev/null &` 挂进 pod，否则登录会话断开就丢。

## tmp/output 目录规范（硬规则）
- `tmp/output/` 根目录只允许 `YYYYMMDD_HHMMSS_任务名/` 子目录 + `overview.md`；**不许放任何散文件**。
- 训练/评估产物进 run 目录（`settings.json` / `metrics.jsonl` / `best.pt` / `done.json` / `run.log`）；日志、心跳、探针、smoke 进该 run 目录或 `tmp/output/_runtime_logs/`。
- 训练数据派生物（pairs csv、特征 npz、反推 json）进 `tmp/benchmark/<业务域>/<窗口>/`。
- 新增 run 后跑 `python3 code/reward/ctr/script/make_outputs_overview.py` 刷新索引，`python3 code/tools/check_outputs_layout.py` 自检（可加 `--fix`）。
验证结果读共享盘文件，不要相信 `mlx worker login` 的回程输出。

## 血泪坑（踩过，别再踩）
1. **bytenas FUSE（/mnt/bn）单流只有 ~3.5 MB/s**：106G 的 FLUX.2-dev 直接加载要 4–8 小时（会中途被平台判失败）。必须**并行**拷到节点本地盘 `/mnt/local/localcache00`（16 路可达 ~5 GB/min），或用已拷好的副本。
2. **worker pod 默认 `python3` 是 3.9.2**，而预置 torch 轮子是 cp311 → 直接 import 必炸（`PY_IMPORT_FAILED`）。必须用 python3.11（`/home/tiger/.local/bin/python3.11`）或本地 venv。
3. **不要在 FUSE 上建 venv**：4 万个小文件，6 分钟只写 19MB。建在 `/mnt/local/localcache00/venv_img`（本地 NVMe 1.8GB/s），需要分发就打 tar。
4. **pip 解析冲突**：`diffusers==0.42.1 + transformers==4.57.6 + torch==2.6.0` 会 `ResolutionImpossible`；已验证的组合在 `$M/tmp/env/pylibs/imagegen_py311_t4`（直接复制进 venv 的 site-packages）。
5. **平台按滚动 2h 平均 SM<35% 回收 worker**：加载/拷贝/空闲期必须挂心跳 `code/image_gen/script/launch_keep_gpu_busy.sh <卡数> <logdir>`（每卡一个进程，`HB_SIZE=16384 HB_SLEEP=0.06` ≈70% SM）。注意 `gpu_heartbeat.py` 只吃 cuda:0，且旧 wrapper 的 `pgrep -f gpu_heartbeat.py` 会自匹配误判"已在运行"。
6. **显存**：`device_map=balanced` 时 106G 权重会吃满 2×80G，跑前先 `pkill -f hb_keepgpu_marker` 腾出垫子显存。
7. **worker 会重启**（trial id 变化），本地盘内容可能丢；关键产物写共享盘。

## FLUX.2-dev 跑法（当前目标）
```bash
# 权重已 staged 到本地：/mnt/local/localcache00/flux2dev（106G，7 transformer + 10 text_encoder 分片）
mlx worker login <worker> -- bash -lc "cd $M && \
  export PYTHON_BIN=/mnt/local/localcache00/venv_img/bin/python \
  export FLUX2_DEV_DIR=/mnt/local/localcache00/flux2dev \
  export MODELS=flux-2-dev HEARTBEAT=0 FLUX_STEPS=20 FLUX2_DEVICE_MAP=balanced LIMIT=3 \
  setsid nohup bash $M/code/image_gen/script/infer_imagegen.sh > $M/tmp/output/_runtime_logs/flux2_debug.log 2>&1 < /dev/null &"
```
结果：`$M/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/local_results.json` 里出现 `flux-2-dev` 记录；
图片在 `tmp/output/20261111_045200_image_gen_baseline_flux-gemini/outputs/<carousel_id>/`。全量 = `LIMIT=0`（100 个 case）。

## 验收标准
- `tmp/output/*_imagegen_infer/probe.log` 内有 `DIAG_OK` 与 `ALL_DONE`
- `infer.log` 每 case 一行 `[flux2dev i/N] <cid> <秒>s ok=True`
- 生成图非空、可打开（PIL 校验尺寸 768x1344）
