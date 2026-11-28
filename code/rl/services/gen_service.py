#!/usr/bin/env python3
"""GenService —— GRPO rollout 用的 FLUX 出图服务（进程内）。

只 import、不改 `code/agent/generate.py`；所有失败都转成
``{"ok": False, "error": ...}``，绝不把异常抛回训练循环。

    from gen_service import GenService
    svc = GenService(device="cuda:1")          # 构造即尝试加载，失败记录在 load_error
    svc.gen_one(prompt, ref_paths, out_path, seed)
    svc.gen_batch([{...}, {...}])
    svc.stats()
    svc.bench(prompt, ref_paths)               # 每张秒数 + 峰值显存

批处理：**不支持真 batch**。
  - `generate.ImageGenerator.generate()` 一次只接一个 prompt / 一组 refs；
  - 底层 `Flux2KleinPipeline` 虽然接受 ``prompt: str | list[str]``，但参考图
    latent 是整批共享的（`image_latents.repeat(batch_size, 1, 1)`），而 rollout
    里每张图 planner 选的 refs 可能不同，走真 batch 会静默串图。
  因此 gen_batch 按顺序逐条跑，并在每条结果里标 ``mode="sequential"``。
  唯一的批量加速是 `ImageGenerator.prepare()`（仅 flux-2-dev 单卡模式预先批量
  编码所有 prompt 的文本 embed），gen_batch 会自动调用。

设备：`generate.py` 把模型/Generator 硬编码在 ``cuda`` 上，所以本模块用
``CUDA_VISIBLE_DEVICES`` 做设备映射。必须在**进程第一次初始化 CUDA 之前**构造
GenService（通常也就是在 worker 进程最前面）；如果 CUDA 已经初始化，就只能用
可见卡里的 cuda:0。

解释器注意：flux-3-klein 需要 transformers>=5 的 overlay（`generate.py` 会自己
插 `KLEIN_PYLIBS`）。如果本进程已经 import 了 4.x 的 transformers（比如 Qwen
policy），overlay 不会生效 —— 这时请把 GenService 放到独立子进程里跑
（参考 `code/rl/flux_worker.py` 的做法）。
"""
from __future__ import annotations

import os
import re
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
_AGENT_DIR = REPO_ROOT / "code" / "agent"
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))

import generate as gen_mod  # noqa: E402

DEFAULT_MODEL = os.environ.get("FLUX_MODEL", "flux-3-klein")
DEFAULT_DEVICE = os.environ.get("GEN_DEVICE", "cuda:1")
DEFAULT_BENCH_DIR = "/tmp/grpo_rollout/bench"


def _cuda_index(device: str) -> Optional[int]:
    if not device.startswith("cuda"):
        return None
    if ":" not in device:
        return 0
    try:
        return int(device.split(":", 1)[1])
    except ValueError:
        return 0


def _norm_error(err: Any) -> str:
    """把报错归并成可统计的桶（去掉地址/路径里的随机部分）。"""
    s = str(err).strip().replace("\n", " ") or "unknown error"
    s = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", s)
    s = re.sub(r"\s+", " ", s)
    return s[:160]


def _percentile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 3)


class GenService:
    """一个进程内只加载一次的 FLUX 服务。构造不抛异常。"""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = DEFAULT_DEVICE,
                 steps: Optional[int] = None, load: bool = True,
                 pylibs: Optional[str] = None):
        self.model = model
        self.requested_device = device
        self.device = device
        self.steps = steps
        self.load_error: Optional[str] = None
        self.load_seconds: Optional[float] = None
        self._gen = None
        self._prompt_index: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._times: List[float] = []
        self._n_ok = 0
        self._n_fail = 0
        self._n_retried_ok = 0
        self._fail_reasons: Counter = Counter()
        self._created = time.strftime("%Y-%m-%d %H:%M:%S")
        if pylibs and os.path.isdir(pylibs):
            if pylibs not in sys.path:
                sys.path.insert(0, pylibs)
            os.environ.setdefault("KLEIN_PYLIBS", pylibs)
        if load:
            self.load()

    # -- loading -----------------------------------------------------------
    def load(self, force: bool = False) -> bool:
        """加载一次模型；失败只写 load_error，返回 False。

        失败的加载不会在每次 gen_one 时重试（FLUX 加载很贵），要重试需 force=True。
        """
        if self._gen is not None:
            return True
        if self.load_error and not force:
            return False
        t0 = time.time()
        try:
            self._resolve_device()
            self._gen = gen_mod.create_generator(self.model, steps=self.steps)
            self.load_seconds = round(time.time() - t0, 1)
            print(f"[gen_svc] {self.model} ready on {self.device} "
                  f"in {self.load_seconds}s", flush=True)
            return True
        except Exception as e:  # noqa: BLE001
            self.load_error = _norm_error(f"{type(e).__name__}: {e}")
            self._gen = None
            self.load_seconds = round(time.time() - t0, 1)
            print(f"[gen_svc] FATAL load: {self.load_error}", flush=True)
            return False

    def _resolve_device(self) -> None:
        """把 device 映射成 CUDA_VISIBLE_DEVICES（generate.py 硬编码 cuda）。"""
        if not self.device.startswith("cuda"):
            raise RuntimeError(
                f"device={self.device!r} unsupported: code/agent/generate.py only runs "
                "FLUX on CUDA (hardcoded .to('cuda')); use a cuda:N device")
        try:
            import torch
        except ModuleNotFoundError as e:
            raise RuntimeError(f"torch not importable: {e}") from e
        if not torch.cuda.is_available():
            raise RuntimeError(
                "no CUDA device available (torch.cuda.is_available() == False); "
                "GenService needs a GPU node — set GEN_DEVICE=cuda:1 there")

        idx = _cuda_index(self.device) or 0
        if torch.cuda.is_initialized():
            # 进程已经初始化过 CUDA，改环境变量无效。只接受可见卡上的 0。
            if idx != 0:
                raise RuntimeError(
                    f"CUDA already initialized in this process; cannot select {self.device}. "
                    "Construct GenService before any other CUDA use, or set "
                    "CUDA_VISIBLE_DEVICES=<card> and pass device='cuda:0'")
            return
        if idx > 0 and not os.environ.get("CUDA_VISIBLE_DEVICES"):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
            print(f"[gen_svc] device {self.device} -> CUDA_VISIBLE_DEVICES={idx} "
                  "(generate.py hardcodes cuda:0)", flush=True)
            self.device = "cuda:0"
        elif idx > 0:
            raise RuntimeError(
                f"device={self.device} conflicts with existing CUDA_VISIBLE_DEVICES="
                f"{os.environ['CUDA_VISIBLE_DEVICES']}; pass the visible index instead")

    # -- generation --------------------------------------------------------
    def _failed(self, error: str, **extra: Any) -> Dict[str, Any]:
        rec = {"ok": False, "error": error, "seconds": 0.0, "total_seconds": 0.0,
               "attempts": 0, "mode": "sequential", "error_bucket": _norm_error(error)}
        rec.update(extra)
        return rec

    def gen_one(self, prompt: str, ref_paths: Optional[List[str]],
                out_path: str, seed: int,
                prompt_index: Optional[int] = None) -> Dict[str, Any]:
        """出 1 张图，失败重试 1 次；永不抛异常。"""
        if self._gen is None and not self.load():
            rec = self._failed(self.load_error or "generator not loaded",
                               out_path=out_path, seed=seed)
            self._record(rec)
            return rec

        prompt = str(prompt or "").strip()
        if not prompt:
            rec = self._failed("empty prompt", out_path=out_path, seed=seed)
            self._record(rec)
            return rec
        refs = [str(p) for p in (ref_paths or []) if p]

        if prompt_index is None:
            prompt_index = self._prompt_index.get(prompt)

        total_t0 = time.time()
        last: Dict[str, Any] = {}
        for attempt in (1, 2):
            t0 = time.time()
            try:
                out = self._gen.generate(prompt, refs, out_path, int(seed),
                                         prompt_index=prompt_index)
                if not isinstance(out, dict):
                    out = {"ok": False, "error": f"bad generator return: {type(out).__name__}"}
            except Exception as e:  # noqa: BLE001
                out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            out = dict(out)
            out["seconds"] = out.get("seconds") or round(time.time() - t0, 2)
            out["attempts"] = attempt
            out["mode"] = "sequential"
            out["out_path"] = out_path
            out["seed"] = int(seed)
            last = out
            if out.get("ok"):
                if attempt > 1:
                    with self._lock:
                        self._n_retried_ok += 1
                break

        last["total_seconds"] = round(time.time() - total_t0, 2)
        if not last.get("ok"):
            last["error"] = last.get("error") or "unknown failure"
            last["error_bucket"] = _norm_error(last["error"])
        self._record(last)
        return last

    def gen_batch(self, items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """顺序逐条出图（无真 batch，见模块 docstring）。

        item = {prompt, ref_paths, out_path, seed}
        """
        items = list(items)
        if not items:
            return []
        prompts = [str(it.get("prompt")) for it in items
                   if it.get("prompt") and it.get("out_path")]
        self._maybe_prepare(prompts)
        results: List[Dict[str, Any]] = []
        for i, it in enumerate(items):
            if not it.get("prompt") or not it.get("out_path"):
                rec = self._failed(f"items[{i}] missing prompt/out_path", seq=i)
                self._record(rec)
                results.append(rec)
                continue
            seed = it.get("seed")
            seed = 20261121 + i if seed is None else int(seed)
            results.append(self.gen_one(
                it["prompt"], it.get("ref_paths"), it["out_path"], seed,
                prompt_index=self._prompt_index.get(str(it["prompt"]))))
        return results

    def _maybe_prepare(self, prompts: List[str]) -> None:
        """flux-2-dev 单卡模式：批量预编码文本 embed（唯一真实的批量路径）。"""
        if self._gen is None or self.model != "flux-2-dev":
            return
        if getattr(self._gen, "_flux2_device_map", None):
            return
        try:
            self._gen.prepare(prompts)
            self._prompt_index = {p: i for i, p in enumerate(prompts)}
        except Exception as e:  # noqa: BLE001
            print(f"[gen_svc] prepare() failed (falls back to per-call prompt): "
                  f"{_norm_error(e)}", flush=True)
            self._prompt_index = {}

    def _record(self, rec: Dict[str, Any]) -> None:
        with self._lock:
            self._times.append(float(rec.get("seconds") or 0.0))
            if self._times and len(self._times) > 2000:
                del self._times[: len(self._times) - 2000]
            if rec.get("ok"):
                self._n_ok += 1
            else:
                self._n_fail += 1
                self._fail_reasons[_norm_error(rec.get("error"))] += 1

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            times = list(self._times)
            fails = self._fail_reasons.most_common(3)
            n_ok, n_fail, n_retry = self._n_ok, self._n_fail, self._n_retried_ok
        return {
            "model": self.model,
            "device": self.device,
            "loaded": self._gen is not None,
            "load_error": self.load_error,
            "load_seconds": self.load_seconds,
            "total": n_ok + n_fail,
            "ok": n_ok,
            "failed": n_fail,
            "retried_ok": n_retry,
            "avg_seconds": round(statistics.fmean(times), 2) if times else None,
            "p50_seconds": _percentile(times, 0.5),
            "p90_seconds": _percentile(times, 0.9),
            "fail_top3": [{"error": e, "count": c} for e, c in fails],
            "batch_mode": "sequential (single-item generate(); no true batch)",
            "created": self._created,
        }

    # -- benchmark ---------------------------------------------------------
    def bench(self, prompt: str, ref_paths: Optional[List[str]],
              batch_sizes: Iterable[int] = (1, 2, 4), repeats: int = 2,
              outdir: str = DEFAULT_BENCH_DIR, seed0: int = 20261121,
              prompt_variants: Optional[List[str]] = None) -> Dict[str, Any]:
        """batch 1/2/4 的每张秒数与峰值显存。

        因为底层是顺序出图，``batch`` 只表示“一次调用提交多少条请求”，
        每张耗时不会因 batch 变大而下降 —— 表格里 ``batch_mode`` 会明确标注。
        """
        if self._gen is None and not self.load():
            return {"ok": False, "error": self.load_error, "rows": []}

        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            torch, has_cuda = None, False

        Path(outdir).mkdir(parents=True, exist_ok=True)
        variants = prompt_variants or [prompt]
        rows: List[Dict[str, Any]] = []
        for batch in batch_sizes:
            batch = int(batch)
            if batch <= 0:
                continue
            wall = 0.0
            n_ok = 0
            errors: List[str] = []
            n_img = 0
            if torch is not None and has_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            for rep in range(max(1, repeats)):
                items = []
                for k in range(batch):
                    items.append({
                        "prompt": variants[k % len(variants)],
                        "ref_paths": ref_paths or [],
                        "out_path": os.path.join(
                            outdir, f"b{batch}_r{rep}_{k}.png"),
                        "seed": seed0 + rep * 1000 + k,
                    })
                t0 = time.time()
                res = self.gen_batch(items)
                wall += time.time() - t0
                n_img += len(res)
                n_ok += sum(1 for r in res if r.get("ok"))
                errors.extend(r["error"] for r in res if not r.get("ok"))
            peak_mb = None
            if torch is not None and has_cuda:
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            rows.append({
                "batch": batch,
                "images": n_img,
                "ok": n_ok,
                "wall_seconds": round(wall, 2),
                "per_image_seconds": round(wall / n_img, 2) if n_img else None,
                "peak_mem_mb": peak_mb,
                "errors": [_norm_error(e) for e in errors[:3]],
            })
            print(f"[gen_svc][bench] batch={batch} mode=sequential "
                  f"per_image={rows[-1]['per_image_seconds']}s "
                  f"peak={peak_mb}MB ok={n_ok}/{n_img}", flush=True)
        return {"ok": True, "model": self.model, "device": self.device,
                "batch_mode": "sequential", "rows": rows}

    def close(self) -> None:
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:  # noqa: BLE001
                pass
            self._gen = None


def _main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="GenService 自检 / 基准")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--prompt", default="9:16 vertical ad image, product hero shot, clean studio light")
    ap.add_argument("--refs", default="", help="逗号分隔的参考图路径")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--batch-sizes", default="1,2,4")
    ap.add_argument("--outdir", default=DEFAULT_BENCH_DIR)
    args = ap.parse_args()

    svc = GenService(model=args.model, device=args.device,
                     steps=args.steps or None)
    if svc.load_error:
        print(f"[gen_svc] load failed: {svc.load_error}", flush=True)
        print("[gen_svc] stats:", json.dumps(svc.stats(), ensure_ascii=False), flush=True)
        return 2
    refs = [p for p in args.refs.split(",") if p]
    if args.bench:
        sizes = [int(x) for x in args.batch_sizes.split(",") if x]
        out = svc.bench(args.prompt, refs, batch_sizes=sizes, outdir=args.outdir)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        rec = svc.gen_one(args.prompt, refs, os.path.join(args.outdir, "one.png"), 20261121)
        print(json.dumps(rec, ensure_ascii=False, indent=2))
    print("[gen_svc] stats:", json.dumps(svc.stats(), ensure_ascii=False))
    svc.close()
    return 0 if (svc.stats()["failed"] == 0) else 1


if __name__ == "__main__":
    sys.exit(_main())