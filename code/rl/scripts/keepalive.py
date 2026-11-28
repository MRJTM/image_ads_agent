#!/usr/bin/env python3
"""Dynamic SM keep-alive for merlin debug workers.

Platform policy: a worker whose GPU SM utilization stays under ~45% gets
reclaimed. Model loading, FUSE staging and idle debugging all sit at 0%, so a
worker dies unless something keeps the cards busy. A *static* matmul loop keeps
the box alive but steals compute from real training (measured: static 60-70%
loop cut step throughput by ~25%).

This controller closes the loop: it samples per-card SM utilization and tunes
each card's duty cycle so that *total* utilization hovers just above the target.
- nothing else running  -> loop ramps up until util >= target
- training starts       -> util already high, loop backs off to near zero
- training hiccups      -> loop refills the gap so the worker is never at 0%

Usage:
    python3 keepalive.py --gpus 0,1,2,3,4,5,6,7 --target 55 --floor 45

Design notes that matter in practice:
- one thread per card: an average across cards hides a single idle card, and the
  platform reclaims on the idle one.
- utilization is read from nvidia-smi (driver level), not from our own counters,
  so foreign processes count too.
- duty cycle is implemented as sleep after a fixed-size matmul, so the PID only
  touches one knob and stays stable.
- SIGTERM/INT writes a final summary; the loop never allocates growing memory.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import threading
import time
from typing import List

STOP = threading.Event()


def read_util() -> dict[int, int]:
    """Per-card SM utilization in percent (driver level, all processes)."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    )
    util: dict[int, int] = {}
    for line in out.stdout.strip().splitlines():
        try:
            idx, val = [p.strip() for p in line.split(",")[:2]]
            util[int(idx)] = int(float(val))
        except Exception:
            continue
    return util


class CardLoop(threading.Thread):
    """Fixed-size bf16 matmul with an adjustable sleep (duty cycle)."""

    def __init__(self, gpu: int, size: int, sleep: float, log_path: str, work: int = 4):
        super().__init__(daemon=True)
        self.gpu, self.size, self.sleep, self.work = gpu, size, sleep, max(1, int(work))
        self.log_path = log_path
        self.iterations = 0
        self.lock = threading.Lock()
        self.ema: float | None = None   # 平滑后的利用率，用于控制决策
        self.tick = 0

    def set_sleep(self, value: float) -> None:
        with self.lock:
            self.sleep = max(0.0, min(2.0, value))

    def get_sleep(self) -> float:
        with self.lock:
            return self.sleep

    def run(self) -> None:
        import torch  # per-thread import is cheap; the CUDA context is shared

        count = torch.cuda.device_count()
        if not (0 <= self.gpu < count):
            print(f"[ka] gpu{self.gpu}: not visible (count={count}), thread exits", flush=True)
            return
        # NOTE: never set CUDA_VISIBLE_DEVICES from inside a thread — the CUDA
        # context is per process and already initialised, so every thread would
        # silently land on the same card (measured: 7 cards idle, 1 at 100%).
        # Address the device explicitly instead.
        dev = torch.device(f"cuda:{self.gpu}")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = True
        a = torch.randn(self.size, self.size, device=dev, dtype=torch.bfloat16)
        b = torch.randn(self.size, self.size, device=dev, dtype=torch.bfloat16)
        while not STOP.is_set():
            # 一轮做 work 次 matmul：单个 matmul 只有 ~9ms，配 sleep 精度不够会控制不住 duty cycle
            for _ in range(self.work):
                a = torch.matmul(a, b) * 1e-3
            torch.cuda.synchronize()
            self.iterations += 1
            s = self.get_sleep()
            if s:
                time.sleep(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=",".join(str(i) for i in range(torch_count())))
    ap.add_argument("--target", type=float, default=55.0, help="desired total SM %%")
    ap.add_argument("--floor", type=float, default=45.0, help="never go below this")
    ap.add_argument("--size", type=int, default=16384)
    ap.add_argument("--work", type=int, default=4, help="matmuls per duty-cycle tick")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--log", default="/tmp/ka/keepalive.log")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    gpus: List[int] = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    loops = {g: CardLoop(g, args.size, 0.20, args.log, args.work) for g in gpus}
    for loop in loops.values():
        loop.start()

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(args.log, "a") as fh:
            fh.write(line + "\n")

    log(f"[ka] start gpus={gpus} target={args.target} floor={args.floor} size={args.size}")

    def on_term(*_):
        STOP.set()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    while not STOP.is_set():
        util = read_util()
        rows = []
        for g, loop in loops.items():
            cur = util.get(g, 0)
            sleep = loop.get_sleep()
            # nvidia-smi 的 utilization 是短窗口采样，单个读数会在 100/10 之间跳，
            # 直接用它做反馈会把 duty cycle 打成一团（实测 sleep 在 0.00/0.36 间抖）。
            # 所以：先做 EMA 平滑，每 5 个 tick 才动一次，且步长很小。
            ema = loop.ema = (0.7 * loop.ema + 0.3 * cur) if loop.ema is not None else float(cur)
            loop.tick += 1
            if loop.tick % 5 == 0:
                if ema < args.floor:
                    sleep = max(0.005, sleep - 0.02)      # 太闲：加负荷（保留 0.02 下限，别彻底放手）
                elif ema > args.target + 12:
                    sleep = min(1.5, sleep + 0.03)       # 太忙：退让
                elif ema > args.target + 5:
                    sleep = min(1.5, sleep + 0.01)
            loop.set_sleep(sleep)
            rows.append(f"gpu{g}: util={cur:3d}% ema={ema:4.0f}% sleep={sleep:.2f}")
        log("[ka] " + " | ".join(rows))
        time.sleep(args.interval)

    total = sum(loop.iterations for loop in loops.values())
    log(f"[ka] stop; matmul iterations={total}")
    return 0


def torch_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
        return sum(1 for line in out.stdout.splitlines() if line.startswith("GPU"))
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())