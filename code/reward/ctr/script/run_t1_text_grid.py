#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T1 文本路径网格（8 个配置，`both` 臂，冻结视觉 `ctr_v5_vision_dual_siglip384`）——只写脚本，本轮不跑。

配置表来自 `shared_context/code_dev/20261212_133347_img_text_explore_plan.md` §1 T1：

  | id   | text | ocr | 说明 |
  |------|------|-----|------|
  | T1-0 | A+B  | off | 生产基线（应与冻结视觉基线同口径，做 sanity） |
  | T1-1 | A    | off | 只留 frozen Qwen token 表 |
  | T1-2 | B    | off | 只留句子级（plan CLIP-B/32 + title CLIP-L/14） |
  | T1-3 | C    | off | 只留 train-only 紧凑词表（min_freq=5） |
  | T1-4 | C+B  | off | 紧凑词表 + 句子级 |
  | T1-5 | A+B  | on  | 基线上开 OCR |
  | T1-6 | A    | on  | token 表 + OCR |
  | T1-7 | B    | on  | 句子级 + OCR |

设计要点
--------
- **每个配置一个 out 目录**：`<run-root>/<id>/seed<k>/`（`--name <id>` 控制 model_tag）。
- **不等最后批量写**：训练入口 `train_ctr_rm_v5_img.py` 的 `train_one_img` 在每个 seed 结束时
  立即写 `metrics.json` + `scores_{val,test,train}.npz` + `done.json`；本脚本只负责排队和事后核对。
- **settings.json**：训练入口在 `<run-root>/<id>/settings.json` 写完整 hp / 数据路径 / args；
  本脚本另写 `<run-root>/grid_settings.json`（配置表、GPU 分配、命令行、开始时间）。
- **4 卡 = 一卡一配置**：`--gpus 0,1,2,3` 时最多 4 个配置并行，每个子进程 `CUDA_VISIBLE_DEVICES=<slot>`
  且 `--gpu 0`（容器内单卡可见）。
- **断点续跑**：训练入口对已有 `done.json` 的 seed 自动跳过；本脚本 `--redo` 会透传 `--redo`。

预计耗时 / 资源
--------------
- 单个配置 1 seed、9200 步：冻结视觉基线实测 `settings.json` 里 `secs.total=315.6s`（1 卡），
  文本分支差异对步时影响很小 → 按 **6–9 分钟/配置**（含数据加载）估。
- 8 个配置 × 1 seed，4 卡并行 = 2 波 ≈ **15–20 分钟**；3 seed 确认 = 24 个 run，4 卡 ≈ **45–60 分钟**。
- GPU：**4 × 单卡**（每卡 ~8–12GB 显存；v5 模型很小，瓶颈是数据）。CPU：每卡 8 线程即可。

用法（GPU worker 上，本轮**不要执行**）
---------------------------------------
  # 看命令不执行
  python3 code/reward/ctr/script/run_t1_text_grid.py --dry-run
  # 4 卡筛 8 个配置，1 seed
  setsid nohup python3 code/reward/ctr/script/run_t1_text_grid.py \
      --gpus 0,1,2,3 --seeds 42 --steps 9200 \
      --out-root tmp/output/$(date +%Y%m%d_%H%M%S)_ctr_v5_t1_text \
      > tmp/output/_runtime_logs/t1_text_grid.log 2>&1 < /dev/null &
  # 只跑 top-2、3 seeds 确认
  python3 code/reward/ctr/script/run_t1_text_grid.py --gpus 0,1,2,3 \
      --only T1-3,T1-0 --seeds 42 43 44 \
      --out-root tmp/output/$(date +%Y%m%d_%H%M%S)_ctr_v5_t1_text_confirm
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TRAIN = os.path.join(REPO, "code/reward/ctr/train/train_ctr_rm_v5_img.py")
CONFIG = os.path.join(REPO, "code/reward/ctr/model/ctr_rm_v5_img_siglip_dual.yaml")

CONFIGS: List[Dict[str, str]] = [
    {"id": "T1-0", "text": "A+B", "ocr": "off", "desc": "生产基线（A+B, OCR off）"},
    {"id": "T1-1", "text": "A", "ocr": "off", "desc": "只用 frozen Qwen token 表"},
    {"id": "T1-2", "text": "B", "ocr": "off", "desc": "只用句子级 B"},
    {"id": "T1-3", "text": "C", "ocr": "off", "desc": "只用 train-only 紧凑词表"},
    {"id": "T1-4", "text": "C+B", "ocr": "off", "desc": "紧凑词表 + 句子级"},
    {"id": "T1-5", "text": "A+B", "ocr": "on", "desc": "基线 + OCR"},
    {"id": "T1-6", "text": "A", "ocr": "on", "desc": "token 表 + OCR"},
    {"id": "T1-7", "text": "B", "ocr": "on", "desc": "句子级 + OCR"},
]
SEED_PRODUCTS = ("metrics.json", "done.json", "scores_val.npz", "scores_test.npz", "scores_train.npz")
# 与第一阶段磁盘目录对应：imgdual 布局下 <out-root>/<DIR>/img_dual_d05_siglip/seed<k>/
ID_DIR = {
    "T1-0": "t1_0_AB", "T1-1": "t1_1_A", "T1-2": "t1_2_B", "T1-3": "t1_3_C",
    "T1-4": "t1_4_CB", "T1-5": "t1_5_AB_ocr", "T1-6": "t1_6_A_ocr", "T1-7": "t1_7_B_ocr",
}


def run_dir_for(run_root: str, cfg_id: str, seed: int, layout: str) -> str:
    """flat: <root>/<cfg_id>/seed<k>；imgdual: <root>/<DIR>/img_dual_d05_siglip/seed<k>。"""
    if layout == "imgdual":
        return os.path.join(run_root, ID_DIR[cfg_id], "img_dual_d05_siglip", f"seed{seed}")
    return os.path.join(run_root, cfg_id, f"seed{seed}")


def build_cmd(cfg: Dict[str, str], a, gpu_slot: int, out_root=None, name=None, seed=None) -> List[str]:
    cmd = [a.python, TRAIN,
           "--config", a.config,
           "--inputs", "both",
           "--text", cfg["text"],
           "--ocr", cfg["ocr"],
           "--out", out_root or a.out_root]
    if name is None:          # 兼容旧行为：默认用配置 id 当 model_tag
        cmd += ["--name", cfg["id"]]
    elif name:                # 空串 = 不带 --name（imgdual 布局，用默认 img_dual_d05_siglip）
        cmd += ["--name", name]
    seeds = [int(seed)] if seed is not None else list(a.seeds)
    cmd += ["--seeds", *[str(s) for s in seeds],
            "--steps", str(a.steps),
            "--eval-harness", "off",
            "--device", "cuda",
            "--gpu", "0",
            "--threads", str(a.threads),
            "--log-every", "200"]
    if a.redo:
        cmd.append("--redo")
    cmd.extend(a.extra_args)
    return cmd


def child_env(gpu_slot: int, a) -> Dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_slot)
    env["OMP_NUM_THREADS"] = str(a.threads)
    env["MKL_NUM_THREADS"] = str(a.threads)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def check_products(run_root: str, cfg_id: str, seeds, layout="flat") -> Dict[str, Dict[str, bool]]:
    out = {}
    for s in seeds:
        d = run_dir_for(run_root, cfg_id, s, layout)
        out[f"seed{s}"] = {p: os.path.isfile(os.path.join(d, p)) for p in SEED_PRODUCTS}
    return out


def read_metrics(run_root: str, cfg_id: str, seeds, layout="flat") -> Dict[str, Dict]:
    out = {}
    for s in seeds:
        p = os.path.join(run_dir_for(run_root, cfg_id, s, layout), "metrics.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
        except Exception as e:
            out[f"seed{s}"] = {"error": str(e)}
            continue
        out[f"seed{s}"] = {
            "best_step": (m.get("select") or {}).get("best_step"),
            "val_inter": (m.get("val") or {}).get("inter_auc"),
            "test_inter": (m.get("test") or {}).get("inter_auc"),
            "secs": m.get("secs"),
            "n_params_trainable": m.get("n_params_trainable"),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="T1 文本路径网格（8 配置 × both 臂）")
    ap.add_argument("--only", default="", help="配置 id 列表（逗号或空格分隔），如 T1-0,T1-3；默认全部 8 个")
    ap.add_argument("--gpu", dest="gpus", default=None, help="逗号分隔的物理卡号，如 0,1,2,3（一卡一配置）")
    ap.add_argument("--gpus", dest="gpus", default=None, help="--gpu 的同义写法（可给多卡）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--steps", type=int, default=9200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-root", default="", help="默认 tmp/output/<ts>_ctr_v5_t1_text/")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令与 GPU 分配")
    ap.add_argument("--layout", choices=("flat", "imgdual"), default="flat",
                    help="flat=<root>/<id>/seedK（旧行为）；imgdual=<root>/<t1_*>/img_dual_d05_siglip/seedK")
    ap.add_argument("--one-seed-per-run", action="store_true",
                    help="把每个 (配置, seed) 拆成独立进程（避免改动已存在 seed 的 manifest）")
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[],
                    help="追加给训练入口的参数（如 --plan-npz ...）；放在最后")
    a = ap.parse_args()

    ids = [x.strip() for x in a.only.replace(",", " ").split() if x.strip()]
    cfgs = [c for c in CONFIGS if not ids or c["id"] in ids]
    if ids:
        unknown = set(ids) - {c["id"] for c in CONFIGS}
        if unknown:
            raise SystemExit(f"未知配置 id：{sorted(unknown)}；可选 {[c['id'] for c in CONFIGS]}")
    gpus = [int(x) for x in (a.gpus or "0").replace(" ", ",").split(",") if x.strip()]
    if not gpus:
        raise SystemExit("--gpus 至少给一个")
    if not a.out_root:
        a.out_root = os.path.join(REPO, "tmp/output", time.strftime("%Y%m%d_%H%M%S") + "_ctr_v5_t1_text")
    a.out_root = os.path.abspath(a.out_root)
    os.makedirs(os.path.join(a.out_root, "logs"), exist_ok=True)

    # 作业列表：--one-seed-per-run 时拆成 (配置, seed)，否则一配置一作业
    jobs = []
    for c in cfgs:
        if a.one_seed_per_run:
            for s in a.seeds:
                jobs.append({"cfg": c, "seed": int(s)})
        else:
            jobs.append({"cfg": c, "seed": None})
    # 每个作业固定一个 GPU slot（轮转），便于日志与复现
    plan = [{"id": j["cfg"]["id"], "seed": j["seed"], "gpu": gpus[i % len(gpus)]}
            for i, j in enumerate(jobs)]
    grid = {
        "task": "CTR v5 T1 text-path grid", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_root": a.out_root, "config": a.config, "base_config_yaml": a.config,
        "common": {"inputs": "both", "vision": "siglip384/dual（冻结）", "steps": a.steps,
                   "seeds": a.seeds, "threads": a.threads, "eval_harness": "off"},
        "configs": cfgs, "schedule": plan,
        "note": "视觉权重与数据路径由 --config 的 yaml 决定；本网格只扫 text/ocr 两个开关。",
        "runs": [],
    }
    if a.dry_run:
        for pc, j in zip(plan, jobs):
            c = j["cfg"]
            run_root = a.out_root if a.layout == "flat" else os.path.join(a.out_root, ID_DIR[c["id"]])
            name = c["id"] if a.layout == "flat" else ""
            print(f"# {c['id']} seed={j['seed']} ({c['desc']}) GPU={pc['gpu']}")
            print("CUDA_VISIBLE_DEVICES=%d %s" % (
                pc["gpu"], " ".join(build_cmd(c, a, pc["gpu"], out_root=run_root, name=name, seed=j["seed"]))))
        print(json.dumps(grid, ensure_ascii=False, indent=1))
        return

    with open(os.path.join(a.out_root, "grid_settings.json"), "w", encoding="utf-8") as f:
        json.dump(grid, f, ensure_ascii=False, indent=1)

    # 一卡一个队列：每个 worker 只吃自己卡上的配置，保证同一张卡上永远只有一个训练进程
    gqueues: Dict[int, "queue.Queue[Dict]"] = {g: queue.Queue() for g in gpus}
    for pc, j in zip(plan, jobs):
        gqueues[pc["gpu"]].put({"cfg": j["cfg"], "seed": j["seed"], "gpu": pc["gpu"]})
    lock = threading.Lock()
    results: List[Dict] = []

    def worker(gpu: int):
        while True:
            try:
                item = gqueues[gpu].get_nowait()
            except queue.Empty:
                return
            c = item["cfg"]; seed = item.get("seed")
            run_root = a.out_root if a.layout == "flat" else os.path.join(a.out_root, ID_DIR[c["id"]])
            name = c["id"] if a.layout == "flat" else ""
            cmd = build_cmd(c, a, gpu, out_root=run_root, name=name, seed=seed)
            tag = c["id"] + (f"_seed{seed}" if seed is not None else "")
            logp = os.path.join(a.out_root, "logs", f"{tag}.log")
            wanted = [seed] if seed is not None else list(a.seeds)
            t0 = time.time()
            with open(logp, "a", encoding="utf-8") as lf:
                lf.write(f"\n==== {tag} gpu={gpu} start {time.strftime('%FT%T')}\n")
                lf.write("CMD " + " ".join(cmd) + "\n")
                lf.flush()
                rc = subprocess.call(cmd, cwd=REPO, env=child_env(gpu, a), stdout=lf, stderr=subprocess.STDOUT)
            rec = {"id": c["id"], "seed": seed, "gpu": gpu, "rc": rc, "secs": round(time.time() - t0, 1),
                   "log": os.path.relpath(logp, REPO),
                   "products": check_products(a.out_root, c["id"], wanted, a.layout),
                   "metrics": read_metrics(a.out_root, c["id"], wanted, a.layout)}
            with lock:
                results.append(rec)
                grid["runs"] = results
                tmp = os.path.join(a.out_root, "grid_settings.json.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(grid, f, ensure_ascii=False, indent=1)
                os.replace(tmp, os.path.join(a.out_root, "grid_settings.json"))
                sd = seed if seed is not None else a.seeds[0]
                print(f"[grid] {tag} gpu={gpu} rc={rc} {rec['secs']}s "
                      f"val={rec['metrics'].get(f'seed{sd}', {}).get('val_inter')} "
                      f"test={rec['metrics'].get(f'seed{sd}', {}).get('test_inter')}", flush=True)

    ths = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ths:
        t.start()
    for t in ths:
        t.join()

    bad = [r for r in results if r["rc"] != 0 or
           not all(all(v.values()) for v in r["products"].values())]
    print(f"[grid] done {len(results)} 作业；异常 {len(bad)}；产物 -> {a.out_root}")
    for r in sorted(results, key=lambda x: (x["id"], -1 if x.get("seed") is None else x["seed"])):
        print(f"  {r['id']} seed={r.get('seed')} rc={r['rc']} {r['secs']}s "
              f"{json.dumps(r['metrics'], ensure_ascii=False)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())