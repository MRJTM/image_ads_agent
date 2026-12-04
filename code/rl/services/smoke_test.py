#!/usr/bin/env python3
"""GenService + CTRService 端到端自检（真实 case，真出图、真打分）。

流程：
  1. 从 cases.json 取第一条 case，`planner.build_candidates()` 拿参考图路径；
  2. gen_service 出 2 张图（不同 prompt / seed），打印每张 seconds 与文件大小；
  3. ctr_service 给这 2 张图打分（逐张 + 合起来当 2 图 carousel），打印分数与耗时；
  4. 打印 gen stats 和 ctr p50/p90。

用法：
  python3 code/rl/services/smoke_test.py                 # GPU 机器
  python3 code/rl/services/smoke_test.py --device-gen cpu # 本机（无 GPU）

退出码：0 全成功 / 1 部分失败 / 2 出图服务加载失败（如无 CUDA）/ 3 一张图都没出。
无 GPU 时仍会用参考图跑一遍 CTR，保证 CPU 侧可验证。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_AGENT_DIR = REPO_ROOT / "code" / "agent"
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import planner  # noqa: E402
from ctr_service import CTRService  # noqa: E402
from gen_service import GenService  # noqa: E402

DEFAULT_CASES = (REPO_ROOT / "tmp/benchmark/carousel_reward/20261001_20261030_feed"
                 / "image_gen_baseline/cases.json")
DEFAULT_OUTDIR = "/tmp/grpo_rollout/smoke"


def first_case(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return next(iter(data.values()))
    if isinstance(data, list) and data:
        return data[0]
    raise SystemExit(f"[smoke] no cases in {path}")


def _size(path: str) -> str:
    try:
        return f"{os.path.getsize(path) / 1024:.0f}KB"
    except OSError:
        return "-"


def run_ctr(case: dict, paths: list, device: str, label: str) -> list:
    svc = CTRService(device=device)
    out = []
    for i, p in enumerate(paths):
        t0 = time.time()
        s = svc.score(case, [p])
        out.append({"image": p, "score": s, "seconds": round(time.time() - t0, 2),
                    "error": svc.last_error})
        print(f"[smoke] ctr {label} img{i}: score={s} "
              f"seconds={out[-1]['seconds']} err={svc.last_error}", flush=True)
    return out, svc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(DEFAULT_CASES))
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--model", default=os.environ.get("FLUX_MODEL", "flux-3-klein"))
    ap.add_argument("--device-gen", default=os.environ.get("GEN_DEVICE", "cuda:1"))
    ap.add_argument("--device-ctr", default=os.environ.get("SCORE_CLIP_DEVICE", "cpu"))
    ap.add_argument("--steps", type=int, default=0)
    args = ap.parse_args(argv)

    case = first_case(Path(args.cases))
    cid = str(case.get("carousel_id") or "case0")
    cands = planner.build_candidates(case)
    ref_paths = [c["local_path"] for c in cands]
    print(f"[smoke] case={cid} title={str(case.get('title'))[:60]!r}")
    print(f"[smoke] refs({len(ref_paths)}): {ref_paths}", flush=True)
    if not ref_paths:
        print("[smoke] FATAL: case has no usable reference images", flush=True)
        return 3

    outdir = Path(args.outdir) / cid
    outdir.mkdir(parents=True, exist_ok=True)

    base_prompt = str(case.get("prompt") or "").strip() or (
        f"9:16 vertical ad image for {case.get('title') or 'the product'}")
    variants = [
        base_prompt,
        base_prompt + " Alternative art direction: bold graphic layout, high-contrast "
                      "studio lighting, single hero product, minimal background.",
    ]

    gen = GenService(model=args.model, device=args.device_gen,
                     steps=args.steps or None)
    if gen.load_error:
        print(f"[smoke] GEN FAILED (expected on a CPU-only box): {gen.load_error}",
              flush=True)
        print("[smoke] hint: run on a GPU worker, e.g. "
              "--device-gen cuda:1 GEN_DEVICE=cuda:1", flush=True)
        print("[smoke] gen stats:", json.dumps(gen.stats(), ensure_ascii=False), flush=True)
        # GPU 不可用时仍然验证 CPU 侧：拿参考图打一次 CTR 分。
        print("[smoke] falling back to CTR on the reference image (CPU check)", flush=True)
        rows, ctr = run_ctr(case, [ref_paths[0]], args.device_ctr, "ref")
        if rows and rows[0]["score"] is not None:
            t0 = time.time()
            again = ctr.score(case, [ref_paths[0]])
            print(f"[smoke] ctr ref repeat (cached): score={again} "
                  f"seconds={round(time.time() - t0, 4)}", flush=True)
        print("[smoke] ctr timing:", json.dumps(ctr.timing_stats(), ensure_ascii=False))
        print("[smoke] ctr verify:", json.dumps(ctr.verify_result, ensure_ascii=False))
        return 2

    items = [{
        "prompt": variants[i],
        "ref_paths": ref_paths,
        "out_path": str(outdir / f"img_{i}.png"),
        "seed": 20261121 + i * 7,
    } for i in range(2)]
    print(f"[smoke] generating {len(items)} images -> {outdir}", flush=True)
    results = gen.gen_batch(items)
    for i, r in enumerate(results):
        print(f"[smoke] gen img{i}: ok={r.get('ok')} seconds={r.get('seconds')} "
              f"attempts={r.get('attempts')} size={r.get('size')} "
              f"file={_size(r['out_path'])} err={r.get('error')}", flush=True)

    ok_paths = [r["out_path"] for r in results if r.get("ok")]
    ctr_scores = []
    if ok_paths:
        ctr_scores, ctr = run_ctr(case, ok_paths, args.device_ctr, "gen")
        if len(ok_paths) > 1:
            t0 = time.time()
            joint = ctr.score(case, ok_paths)
            print(f"[smoke] ctr {len(ok_paths)}-image carousel: score={joint} "
                  f"seconds={round(time.time() - t0, 2)} err={ctr.last_error}", flush=True)
        print("[smoke] ctr timing:", json.dumps(ctr.timing_stats(), ensure_ascii=False))
        print("[smoke] ctr cache:", json.dumps(ctr.cache_stats(), ensure_ascii=False))
        print("[smoke] ctr verify:", json.dumps(ctr.verify_result, ensure_ascii=False))

    print("[smoke] gen stats:", json.dumps(gen.stats(), ensure_ascii=False, indent=2))
    gen.close()

    if not ok_paths:
        print("[smoke] no image was generated", flush=True)
        return 3
    if any(s is None for s in ctr_scores):
        print("[smoke] some CTR scores failed", flush=True)
        return 1
    print("[smoke] OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())