#!/usr/bin/env python3
"""任务 F 阶段 A：按 sample_manifest.json 渲染（一个进程一张卡，job % n_shards == shard）。

调用与 RL flux_worker 完全相同：generate.create_generator("flux-3-klein", steps=8).generate(prompt, refs, out, seed)，
768x1344，refs 为 RL 方式解析出的落地页参考图。已存在且可打开的输出直接跳过（可续跑）。

  CUDA_VISIBLE_DEVICES=g python flux_consist_render.py --manifest M --out-root DIR --shard i --n-shards 6 --log L.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)


def out_path(root, j):
    return os.path.join(root, j["carousel_id"], f"{j['key']}_s{j['seed_idx']}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
    jobs = [j for j in json.load(open(a.manifest))["jobs"] if j["job"] % a.n_shards == a.shard]
    if a.limit:
        jobs = jobs[:a.limit]
    from code.agent.inference import generate
    t0 = time.time()
    gen = generate.create_generator("flux-3-klein", steps=a.steps)
    log = open(a.log, "a")
    log.write(json.dumps({"event": "ready", "shard": a.shard, "load_s": round(time.time() - t0, 1),
                          "steps": gen.steps, "n_jobs": len(jobs)}) + "\n"); log.flush()
    n_ok = 0
    for i, j in enumerate(jobs):
        p = out_path(a.out_root, j)
        if os.path.isfile(p) and generate.verify_image(p):
            n_ok += 1
            continue
        res = gen.generate(j["prompt"], j["refs"], p, int(j["seed"]))
        n_ok += bool(res.get("ok"))
        log.write(json.dumps({"job": j["job"], "cid": j["carousel_id"], "key": j["key"], "seed_idx": j["seed_idx"],
                              "ok": res.get("ok"), "sec": res.get("seconds"), "refs_used": res.get("refs_used"),
                              "size": res.get("size"), "err": res.get("error")}) + "\n")
        log.flush()
    log.write(json.dumps({"event": "done", "shard": a.shard, "n_ok": n_ok, "n_jobs": len(jobs),
                          "wall_s": round(time.time() - t0, 1)}) + "\n")
    log.close()
    gen.close()


if __name__ == "__main__":
    main()
