#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T3 文本底座统一到 SigLIP（与视觉同空间）——小网格 seed42 探路 launcher。

配置表（spec：shared_context/code_dev/20261214_*_sigtext_unify.md §4；超参 = `ctr_rm_v5_both_formal.yaml`）：

  | id          | text-encoder | text | ocr | 说明 / 对照 |
  |-------------|--------------|------|-----|-------------|
  | ctrl_clip_AB| clip         | A+B  | off | 复现历史 seed42（test inter .6277） |
  | sig_B       | siglip384    | B    | off | 换空间后纯句子级 |
  | sig_AB      | siglip384    | A+B  | off | 主候选 |
  | sig_AB_ocr  | siglip384    | A+B  | on  | OCR 在同空间下重测 |

设计
----
- 一卡一 run：`--gpus 0,1,2,3` 时 4 个 run 并行；每个子进程 `CUDA_VISIBLE_DEVICES=<slot>` +
  训练入口 `--device cuda:0`（**只许 GPU 训练**）。
- 输出：`--out-root <root>`（默认 `tmp/code_dev/20261214_sigtext`），每个 run 一个目录
  `<root>/<id>/seed42/{metrics.json, done.json, scores_{val,test,train}.npz, ckpt.pt, val_log.jsonl}`。
- 跳过已完成：`<id>/seed<k>/done.json.status == "done"` 且 metrics / 三个 scores 都在 → 直接跳过；
  `--redo` 透传给训练入口强制重训。失败原样落日志、不静默重试。
- 跑完打印与 ctrl 的差值（val/test inter·cross·iso，单位 pp），判定口径：test inter ≥ +0.5pp 且
  test 1v1（inter 的 iso_inter 口径同上）≥ +0.3pp 才算涨；本脚本只出数、不替人下结论。

用法（pod 上）
--------------
  python3 code/reward/ctr/script/run_sigtext_grid.py --dry-run
  setsid nohup python3 code/reward/ctr/script/run_sigtext_grid.py --gpus 0,1,2,3 --seeds 42 \
      > tmp/output/_runtime_logs/sigtext_grid.log 2>&1 < /dev/null &
  python3 code/reward/ctr/script/run_sigtext_grid.py --gpus 0 --only sig_B,sig_AB --dry-run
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

TRAIN = os.path.join(REPO, "code/reward/ctr/train/train_ctr_rm_v5.py")
CONFIG = os.path.join(REPO, "code/reward/ctr/config/ctr_rm_v5_both_formal.yaml")
DEFAULT_OUT = os.path.join(REPO, "tmp/code_dev/20261214_sigtext")
PRODUCTS = ("metrics.json", "done.json", "scores_val.npz", "scores_test.npz", "scores_train.npz")

CONFIGS: List[Dict[str, str]] = [
    {"id": "ctrl_clip_AB", "text_encoder": "clip", "text": "A+B", "ocr": "off",
     "desc": "对照：现役 CLIP 文本（复现历史 seed42 test inter .6277）"},
    {"id": "sig_B", "text_encoder": "siglip384", "text": "B", "ocr": "off",
     "desc": "SigLIP 文本：纯句子级"},
    {"id": "sig_AB", "text_encoder": "siglip384", "text": "A+B", "ocr": "off",
     "desc": "SigLIP 文本：token + 句子级（主候选）"},
    {"id": "sig_AB_ocr", "text_encoder": "siglip384", "text": "A+B", "ocr": "on",
     "desc": "SigLIP 文本 + OCR（同空间重测）"},
]
METRICS = ("inter_auc", "cross_auc", "iso_inter_auc", "iso_cross_auc")


def run_dir(root: str, cfg_id: str, seed: int) -> str:
    return os.path.join(root, cfg_id, f"seed{seed}")


def is_done(root: str, cfg_id: str, seed: int) -> bool:
    d = run_dir(root, cfg_id, seed)
    for p in PRODUCTS:
        if not os.path.isfile(os.path.join(d, p)):
            return False
    try:
        with open(os.path.join(d, "done.json"), encoding="utf-8") as f:
            return json.load(f).get("status") == "done"
    except (OSError, ValueError):
        return False


def build_cmd(cfg: Dict[str, str], a, seed: int) -> List[str]:
    # --config 是顶层参数，必须放在子命令 train 之前，否则 argparse 直接退（rc=2）
    cmd = [a.python, TRAIN,
           "--config", a.config,
           "train",
           "--inputs", "both",
           "--text", cfg["text"],
           "--ocr", cfg["ocr"],
           "--text-encoder", cfg["text_encoder"],
           "--out", a.out_root,
           "--name", cfg["id"],
           "--seeds", str(seed),
           "--steps", str(a.steps),
           "--device", "cuda:0",
           "--threads", str(a.threads),
           "--log-every", str(a.log_every)]
    if a.redo:
        cmd.append("--redo")
    cmd.extend(a.extra_args)
    return cmd


def child_env(gpu: int, a) -> Dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = str(a.threads)
    env["MKL_NUM_THREADS"] = str(a.threads)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def read_metrics(root: str, cfg_id: str, seed: int):
    p = os.path.join(run_dir(root, cfg_id, seed), "metrics.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def summarize(root: str, seeds) -> Dict:
    """每个 run × seed 的 val/test 四指标；相对 ctrl 的差值（pp，按同 seed 配对）。"""
    base = None
    out = {}
    for c in CONFIGS:
        for s in seeds:
            m = read_metrics(root, c["id"], s)
            if not m:
                continue
            row = {"seed": s,
                   "best_step": (m.get("select") or {}).get("best_step"),
                   "n_params_trainable": m.get("n_params_trainable"),
                   "val": {k: (m.get("val") or {}).get(k) for k in METRICS},
                   "test": {k: (m.get("test") or {}).get(k) for k in METRICS}}
            if c["id"] == "ctrl_clip_AB":
                base = row
            out.setdefault(c["id"], []).append(row)
    if base:
        for cid, rows in out.items():
            for row in rows:
                if row["seed"] != base["seed"]:
                    continue
                row["delta_pp_vs_ctrl"] = {
                    f"{w}_{k}": round(100.0 * ((row[w][k] or 0) - (base[w][k] or 0)), 3)
                    for w in ("val", "test") for k in METRICS if row[w][k] is not None and base[w][k] is not None}
    return out


def main():
    ap = argparse.ArgumentParser(description="T3 SigLIP 文本底座网格（seed42 探路）")
    ap.add_argument("--only", default="", help="逗号/空格分隔的 run id；默认全部 4 个")
    ap.add_argument("--gpus", default=None, help="逗号分隔的物理卡号，如 0,1,2,3（一卡一 run）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--steps", type=int, default=9200)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out-root", default=DEFAULT_OUT)
    ap.add_argument("--config", default=CONFIG, help="超参 yaml（默认 both_formal；eval_every=200 由它给）")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--redo", action="store_true", help="已完成 run 也重训（透传训练入口）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()

    ids = [x.strip() for x in a.only.replace(",", " ").split() if x.strip()]
    cfgs = [c for c in CONFIGS if not ids or c["id"] in ids]
    if ids:
        unknown = set(ids) - {c["id"] for c in CONFIGS}
        if unknown:
            raise SystemExit(f"未知 run id：{sorted(unknown)}；可选 {[c['id'] for c in CONFIGS]}")
    gpus = [int(x) for x in (a.gpus or "0").replace(" ", ",").split(",") if x.strip()]
    if not gpus:
        raise SystemExit("--gpus 至少给一个")
    a.out_root = os.path.abspath(a.out_root)
    os.makedirs(os.path.join(a.out_root, "logs"), exist_ok=True)

    jobs = [{"cfg": c, "seed": int(s)} for c in cfgs for s in a.seeds]
    # 已完成（且不 --redo）的直接跳过，不占卡
    pending, skipped = [], []
    for j in jobs:
        if not a.redo and is_done(a.out_root, j["cfg"]["id"], j["seed"]):
            skipped.append(f"{j['cfg']['id']}/seed{j['seed']}")
        else:
            pending.append(j)
    plan = [{"id": j["cfg"]["id"], "seed": j["seed"], "gpu": gpus[i % len(gpus)]}
            for i, j in enumerate(pending)]
    grid = {
        "task": "T3 text encoder → SigLIP unify (seed42 probe)",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_root": a.out_root, "config": os.path.relpath(a.config, REPO),
        "common": {"inputs": "both", "vision": "siglip384/dual（冻结）", "steps": a.steps,
                   "seeds": a.seeds, "eval_every": 200, "device": "cuda:0（一卡一 run）",
                   "threads": a.threads},
        "configs": cfgs, "schedule": plan, "skipped_done": skipped,
        "note": "只扫 text_encoder / text / ocr 三个开关；其余超参与 both_formal 完全一致。",
    }
    if skipped:
        print(f"[skip] 已完成 {len(skipped)} 个 run：{', '.join(skipped)}", flush=True)
    if a.dry_run:
        for pc, j in zip(plan, pending):
            print(f"# {j['cfg']['id']} seed={j['seed']} GPU={pc['gpu']}（{j['cfg']['desc']}）")
            print("CUDA_VISIBLE_DEVICES=%d %s" % (pc["gpu"], " ".join(build_cmd(j["cfg"], a, j["seed"]))))
        print(json.dumps(grid, ensure_ascii=False, indent=1))
        return 0
    if not pending:
        print("[done] 没有待跑 run（全部已完成）")
        print(json.dumps(summarize(a.out_root, a.seeds), ensure_ascii=False, indent=1))
        return 0

    with open(os.path.join(a.out_root, "grid_settings.json"), "w", encoding="utf-8") as f:
        json.dump(grid, f, ensure_ascii=False, indent=1)

    gqueues: Dict[int, "queue.Queue[Dict]"] = {g: queue.Queue() for g in gpus}
    for pc, j in zip(plan, pending):
        if pc["gpu"] not in gqueues:
            gqueues[pc["gpu"]] = queue.Queue()
        gqueues[pc["gpu"]].put(j)
    lock = threading.Lock()
    results: List[Dict] = []

    def worker(gpu: int):
        while True:
            try:
                item = gqueues[gpu].get_nowait()
            except queue.Empty:
                return
            c, seed = item["cfg"], item["seed"]
            cmd = build_cmd(c, a, seed)
            logp = os.path.join(a.out_root, "logs", f"{c['id']}_seed{seed}.log")
            t0 = time.time()
            with open(logp, "a", encoding="utf-8") as lf:
                lf.write(f"\n==== {c['id']} seed={seed} gpu={gpu} start {time.strftime('%FT%T')}\n")
                lf.write("CMD " + " ".join(cmd) + "\n")
                lf.flush()
                rc = subprocess.call(cmd, cwd=REPO, env=child_env(gpu, a), stdout=lf, stderr=subprocess.STDOUT)
            rec = {"id": c["id"], "seed": seed, "gpu": gpu, "rc": rc, "secs": round(time.time() - t0, 1),
                   "log": os.path.relpath(logp, REPO),
                   "done": is_done(a.out_root, c["id"], seed)}
            with lock:
                results.append(rec)
                print(f"[{time.strftime('%H:%M:%S')}] {c['id']}/seed{seed} gpu={gpu} rc={rc} "
                      f"{rec['secs']:.0f}s done={rec['done']}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,), daemon=False) for g in gqueues]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = summarize(a.out_root, a.seeds)
    with open(os.path.join(a.out_root, "grid_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": results, "metrics": summary}, f, ensure_ascii=False, indent=1)
    print("\n==== 汇总（delta 单位 pp，相对 ctrl_clip_AB 同 seed）====")
    for cid, rows in summary.items():
        for row in rows:
            print(f"{cid:12s} seed{row['seed']} best_step={row['best_step']} "
                  f"val_inter={row['val']['inter_auc']:.4f} test_inter={row['test']['inter_auc']:.4f} "
                  f"test_iso_inter={row['test']['iso_inter_auc']:.4f} "
                  + (json.dumps(row.get("delta_pp_vs_ctrl", {}), ensure_ascii=False) if row.get("delta_pp_vs_ctrl") else ""))
    failed = [r for r in results if r["rc"] != 0 or not r["done"]]
    if failed:
        print(f"[FAILED] {len(failed)} 个 run 失败/未完成：{[(r['id'], r['seed'], r['rc']) for r in failed]}")
        return 1
    print(f"[done] {len(results)} 个 run 全部完成 → {a.out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())