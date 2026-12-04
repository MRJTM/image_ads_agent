#!/usr/bin/env python3
"""CTRService —— GRPO rollout 用的 within-ad CTR reward 服务（懒加载 + 特征缓存）。

只 import、不改 `code/reward/score_carousel.py`。打分数学与 `score_ctr()`
完全一致（同一个 ckpt、同一个 CLIP、同一个 struct 向量），额外做了两件事：

  1. 缓存 CLIP 文本特征（key=title/query）和图像特征（key=路径+mtime_ns+size），
     避免同一广告的多条 rollout 反复编码；
  2. 记录每条打分耗时，输出 p50 / p90。

    from ctr_service import CTRService
    svc = CTRService(device="cpu")          # 懒加载，首次 score 才建模型
    svc.score(case, image_paths)            # float | None，失败原因看 last_error
    svc.score_batch([(case, paths), ...])
    svc.timing_stats()                      # {"n", "p50", "p90", "mean"}

注意：
  - 分数是**同广告内相对分**，不能跨广告比较（和 score_ctr 一致）。
  - 默认 device=cpu（和 SCORE_CLIP_DEVICE 约定一致）；GPU 上用 `device="cuda:0"`。
  - CPU 线程数默认 min(8, cpu_count)，因为 CLIP-L/14 图像编码在 16 线程时反而
    变慢（本机 8 核配额实测 0.61s@8线程 vs 1.00s@16线程）。可用 CTR_NUM_THREADS
    覆盖；这是**进程级** torch 设置。
  - verify_first=True 时，每个进程第一次打分后会再调一次官方 `score_ctr()` 做
    一致性核对（多花约一次图像编码），结果放在 `verify_result`。
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
_REWARD_DIR = REPO_ROOT / "code" / "reward"
if str(_REWARD_DIR) not in sys.path:
    sys.path.insert(0, str(_REWARD_DIR))

import score_carousel as sc  # noqa: E402

DEFAULT_DEVICE = os.environ.get("SCORE_CLIP_DEVICE", "cpu")


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return round(ordered[lo] * (1 - (pos - lo)) + ordered[hi] * (pos - lo), 3)


class CTRService:
    """懒加载的 CTR 打分器；线程内可复用，内部加锁。"""

    def __init__(self, device: Optional[str] = None,
                 ckpt: Optional[str] = None,
                 clip_name: Optional[str] = None,
                 cache_size: int = 4096,
                 verify_first: bool = True):
        self.device = device or DEFAULT_DEVICE
        self.ckpt = Path(ckpt) if ckpt else sc._env_path("SCORE_CTR_CKPT", sc.DEFAULT_CTR_CKPT)
        self.clip_name = clip_name or os.environ.get("SCORE_CLIP_MODEL", sc.DEFAULT_CTR_CLIP)
        self.cache_size = max(16, int(cache_size))
        self.verify_first = bool(verify_first)

        self._state: Optional[dict] = None
        self._init_lock = threading.Lock()
        self._score_lock = threading.Lock()
        self.load_error: Optional[str] = None
        self.load_seconds: Optional[float] = None
        self.last_error: Optional[str] = None
        self.verify_result: Optional[Dict[str, Any]] = None
        self._verified = False

        self._img_cache: "OrderedDict[tuple, Any]" = OrderedDict()
        self._txt_cache: "OrderedDict[tuple, Any]" = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._times: deque = deque(maxlen=1000)
        self._n_ok = 0
        self._n_fail = 0
        self._n_warmup = 0

    # -- loading -----------------------------------------------------------
    def load(self) -> dict:
        """建模型 + CLIP（一次）。失败抛 RuntimeError，由 score() 兜住。"""
        if self._state is not None:
            return self._state
        with self._init_lock:
            if self._state is not None:
                return self._state
            if not self.ckpt.is_file():
                raise RuntimeError(f"ctr ckpt not found: {self.ckpt}")
            t0 = time.time()
            try:
                sc._import_ctr()  # 让 ctr/model.py 可 import（_load_ctr_state 依赖）
                st = sc._load_ctr_state(self.ckpt, self.device, self.clip_name)
                self._tune_cpu_threads()
                self.load_seconds = round(time.time() - t0, 2)
                self._state = st
                print(f"[ctr_svc] ready on {self.device} in {self.load_seconds}s "
                      f"(ckpt={self.ckpt.name}, clip={self.clip_name})", flush=True)
                return st
            except Exception as e:  # noqa: BLE001
                self.load_error = f"{type(e).__name__}: {e}"
                print(f"[ctr_svc] FATAL load: {self.load_error}", flush=True)
                raise

    def _tune_cpu_threads(self) -> None:
        if self.device != "cpu":
            return
        n = os.environ.get("CTR_NUM_THREADS")
        try:
            n = int(n) if n else min(8, os.cpu_count() or 1)
            n = max(1, n)
        except ValueError:
            return
        try:
            import torch
            if torch.get_num_threads() != n:
                torch.set_num_threads(n)
                print(f"[ctr_svc] torch threads -> {n}", flush=True)
        except Exception:  # noqa: BLE001
            pass

    # -- caches ------------------------------------------------------------
    def _cache_get(self, cache: "OrderedDict", key: tuple):
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val

    def _cache_put(self, cache: "OrderedDict", key: tuple, val: Any) -> None:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > self.cache_size:
            cache.popitem(last=False)

    @staticmethod
    def _img_key(path: str) -> tuple:
        st = os.stat(path)
        return (path, st.st_mtime_ns, st.st_size)

    def _image_features(self, st: dict, paths: List[str]):
        """按 mtime 校验的缓存；miss 的图一次 batch 编码。"""
        import numpy as np

        feats: List[Optional[Any]] = []
        miss: List[Tuple[int, str]] = []
        for i, p in enumerate(paths):
            try:
                key = self._img_key(p)
            except OSError:
                feats.append(None)
                continue
            hit = self._cache_get(self._img_cache, key)
            if hit is None:
                feats.append(None)
                miss.append((i, p))
                self._cache_misses += 1
            else:
                feats.append(hit)
                self._cache_hits += 1
        if miss:
            with sc._CLIP_INFER_LOCK, st["lock"]:
                enc = sc._clip_image_features(
                    st["clip"], st["processor"], self.device, [p for _, p in miss])
            for (i, p), vec in zip(miss, enc):
                feats[i] = vec
                self._cache_put(self._img_cache, self._img_key(p), vec)
        return np.stack(feats, axis=0)

    def _text_features(self, st: dict, title: str, query: str):
        key = (title, query, self.device)
        hit = self._cache_get(self._txt_cache, key)
        if hit is not None:
            self._cache_hits += 1
            return hit
        self._cache_misses += 1
        with sc._CLIP_INFER_LOCK, st["lock"]:
            txt = sc._clip_text_features(st["clip"], st["processor"], self.device, [title, query])
        self._cache_put(self._txt_cache, key, txt)
        return txt

    # -- scoring -----------------------------------------------------------
    def score(self, case: dict, image_paths: Iterable[str]) -> Optional[float]:
        """单条打分；失败返回 None，原因见 last_error。永不抛异常。"""
        paths = list(image_paths or [])  # 只迭代一次，verify 还要用
        warmup = self._state is None  # 首次调用包含懒加载，不计入 p50/p90
        t0 = time.time()
        self.last_error = None
        try:
            with self._score_lock:  # 特征缓存的 LRU 不是线程安全的
                val = self._score_impl(case, paths)
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{type(e).__name__}: {e}"
            val = None
        elapsed = time.time() - t0
        if val is None:
            self._n_fail += 1
            if self.last_error is None:
                self.last_error = "unknown failure"
        else:
            self._n_ok += 1
            if warmup:
                self._n_warmup += 1
            else:
                self._times.append(elapsed)
            if self.verify_first and not self._verified:
                self._verify(case, paths, val)
        return val

    def _score_impl(self, case: dict, image_paths: Iterable[str]) -> Optional[float]:
        import numpy as np
        import torch

        st = self.load()
        paths = [str(sc._resolve_path(p)) for p in image_paths][: sc.MAX_IMAGES]
        if not paths:
            self.last_error = "no candidate images"
            return None
        bad = [p for p in paths if not sc._valid_image(p)]
        if bad:
            self.last_error = f"invalid image(s): {bad}"
            return None

        img_feats = self._image_features(st, paths)
        product = case.get("product") or {}
        title = str(case.get("title") or product.get("name") or "").strip()
        query = str(case.get("query") or "").strip()
        txt_feats = self._text_features(
            st, title or sc.FEED_QUERY_TOKEN, query or sc.FEED_QUERY_TOKEN)
        attrs = sc._ctr_attrs(case, len(paths))
        struct = sc._import_ctr()._struct_vec(st["vocab"], attrs)

        n = img_feats.shape[0]
        vis = np.zeros((sc.MAX_IMAGES, img_feats.shape[1]), dtype=np.float32)
        vis[:n] = img_feats
        mask = np.zeros(sc.MAX_IMAGES, dtype=bool)
        mask[:n] = True
        device = self.device
        with torch.no_grad(), st["lock"]:
            s = st["model"].score(
                torch.from_numpy(vis[None]).to(device),
                torch.from_numpy(mask[None]).to(device),
                torch.from_numpy(txt_feats[0][None]).to(device),
                torch.from_numpy(txt_feats[1][None]).to(device),
                torch.from_numpy(struct[None]).to(device),
            )
        return round(float(s[0]), 4)

    def _verify(self, case: dict, image_paths: Iterable[str], ours: float) -> None:
        """首次打分后与官方 score_ctr 对一次账（不参与计时/统计）。"""
        self._verified = True
        try:
            ref = sc.score_ctr(case, list(image_paths), ckpt=self.ckpt,
                               device=self.device, clip_name=self.clip_name)
            ref_score = ref.get("score")
            diff = None if ref_score is None else round(abs(float(ref_score) - float(ours)), 6)
            self.verify_result = {
                "service": ours,
                "score_ctr": ref_score,
                "abs_diff": diff,
                "match": diff is not None and diff <= 1e-3,
                "score_ctr_error": ref.get("error"),
            }
            print(f"[ctr_svc] verify vs score_ctr: ours={ours} ref={ref_score} "
                  f"diff={diff}", flush=True)
        except Exception as e:  # noqa: BLE001
            self.verify_result = {"service": ours, "error": f"{type(e).__name__}: {e}"}

    def score_batch(self, items: Iterable[Tuple[dict, Iterable[str]]]) -> List[Optional[float]]:
        """逐条独立打分；单条失败不影响其他条。"""
        return [self.score(case, paths) for case, paths in items]

    # -- stats -------------------------------------------------------------
    def timing_stats(self) -> Dict[str, Any]:
        times = list(self._times)
        return {
            "n": len(times),
            "ok": self._n_ok,
            "failed": self._n_fail,
            "warmup_excluded": self._n_warmup,
            "p50": _percentile(times, 0.5),
            "p90": _percentile(times, 0.9),
            "mean": round(sum(times) / len(times), 3) if times else None,
            "min": round(min(times), 3) if times else None,
            "max": round(max(times), 3) if times else None,
            "under_1s": (sum(1 for t in times if t < 1.0) / len(times)) if times else None,
        }

    def cache_stats(self) -> Dict[str, Any]:
        return {"image_entries": len(self._img_cache),
                "text_entries": len(self._txt_cache),
                "hits": self._cache_hits, "misses": self._cache_misses}

    def print_timing(self, prefix: str = "[ctr_svc]") -> None:
        t = self.timing_stats()
        unit = "ms" if self.device == "cpu" else "s"
        if self.device == "cpu":
            fmt = lambda x: None if x is None else round(x * 1000, 1)  # noqa: E731
        else:
            fmt = lambda x: x  # noqa: E731
        print(f"{prefix} score timing ({unit}): n={t['n']} p50={fmt(t['p50'])} "
              f"p90={fmt(t['p90'])} mean={fmt(t['mean'])} under_1s={t['under_1s']}",
              flush=True)


def _main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="CTRService 自检")
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--cases", default=str(
        REPO_ROOT / "tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline/cases.json"))
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()

    with open(args.cases, encoding="utf-8") as f:
        data = json.load(f)
    case = next(iter(data.values())) if isinstance(data, dict) else data[0]
    paths = [case.get("carousel_first_local_path")]

    svc = CTRService(device=args.device)
    for i in range(args.repeat):
        t0 = time.time()
        s = svc.score(case, paths)
        print(f"[ctr_svc] #{i} score={s} elapsed={round(time.time() - t0, 3)}s "
              f"err={svc.last_error}", flush=True)
    print("[ctr_svc] timing:", json.dumps(svc.timing_stats(), ensure_ascii=False))
    print("[ctr_svc] cache:", json.dumps(svc.cache_stats(), ensure_ascii=False))
    print("[ctr_svc] verify:", json.dumps(svc.verify_result, ensure_ascii=False))
    return 0 if svc.timing_stats()["ok"] else 1


if __name__ == "__main__":
    sys.exit(_main())